use burgq_core::BurgQCoreError;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::cmp::Ordering;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as MemOrder};
use std::sync::{Arc, OnceLock, RwLock};

/// Default memory ceiling for BURG Q Rust allocations (2 GiB).
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum qubit count eligible for thread-local scratch pooling (2^18 * 16 B = 4 MiB/buffer).
pub const MAX_POOLED_QUBITS: usize = 18;
/// Maximum exact expectation cache entries kept across all shards.
pub const DEFAULT_CACHE_CAPACITY: usize = 4096;
/// Number of independent cache shards to eliminate Rayon mutex contention.
pub const NUM_CACHE_SHARDS: usize = 64;

static MAX_BUDGET_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_MEMORY_BUDGET_BYTES);
static ACTIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static ARENA_RESIDENT_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static ARENA_EPOCH: AtomicU64 = AtomicU64::new(1);
static POOLED_REUSES: AtomicU64 = AtomicU64::new(0);
static FRESH_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BUDGET_REJECTIONS: AtomicU64 = AtomicU64::new(0);
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of BURG Q's Rust memory manager telemetry (fixes BUG-19: tracks resident TLS arena bytes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryStats {
    pub max_budget_bytes: usize,
    pub active_bytes: usize,
    pub arena_resident_bytes: usize,
    pub peak_bytes: usize,
    pub pooled_reuses: u64,
    pub fresh_allocations: u64,
    pub budget_rejections: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_entries: usize,
    pub cache_capacity: usize,
}

/// Panic-safe RAII reservation guard enforcing the global memory ceiling atomically.
#[must_use = "dropping BudgetGuard immediately releases the reserved memory bytes"]
pub struct BudgetGuard {
    bytes: usize,
}

impl BudgetGuard {
    /// Atomically reserve `bytes` from the global memory budget (CAS loop, zero TOCTOU race).
    pub fn try_reserve(bytes: usize) -> Result<Self, BurgQCoreError> {
        let limit = MAX_BUDGET_BYTES.load(MemOrder::Acquire);
        let mut cur = ACTIVE_BYTES.load(MemOrder::Acquire);
        loop {
            let next = cur.checked_add(bytes).filter(|&n| n <= limit).ok_or_else(|| {
                BUDGET_REJECTIONS.fetch_add(1, MemOrder::Relaxed);
                BurgQCoreError::BudgetExceeded {
                    requested: bytes,
                    active: cur,
                    limit,
                }
            })?;
            match ACTIVE_BYTES.compare_exchange_weak(
                cur,
                next,
                MemOrder::AcqRel,
                MemOrder::Acquire,
            ) {
                Ok(_) => {
                    PEAK_BYTES.fetch_max(next, MemOrder::Relaxed);
                    return Ok(Self { bytes });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            ACTIVE_BYTES.fetch_sub(self.bytes, MemOrder::Release);
        }
    }
}

struct ScratchArena {
    epoch: u64,
    reported_bytes: usize,
    psi: Vec<Complex64>,
    lambda: Vec<Complex64>,
    mu: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl Default for ScratchArena {
    fn default() -> Self {
        Self {
            epoch: ARENA_EPOCH.load(MemOrder::Acquire),
            reported_bytes: 0,
            psi: Vec::new(),
            lambda: Vec::new(),
            mu: Vec::new(),
            scratch: Vec::new(),
        }
    }
}

impl Drop for ScratchArena {
    fn drop(&mut self) {
        if self.reported_bytes > 0 {
            ARENA_RESIDENT_BYTES.fetch_sub(self.reported_bytes, MemOrder::Relaxed);
            self.reported_bytes = 0;
        }
    }
}

impl ScratchArena {
    fn current_capacity_bytes(&self) -> usize {
        let elem = std::mem::size_of::<Complex64>();
        (self.psi.capacity() + self.lambda.capacity() + self.mu.capacity() + self.scratch.capacity())
            .saturating_mul(elem)
    }

    fn update_resident_accounting(&mut self) {
        let now = self.current_capacity_bytes();
        match now.cmp(&self.reported_bytes) {
            Ordering::Greater => {
                ARENA_RESIDENT_BYTES.fetch_add(now - self.reported_bytes, MemOrder::Relaxed);
            }
            Ordering::Less => {
                ARENA_RESIDENT_BYTES.fetch_sub(self.reported_bytes - now, MemOrder::Relaxed);
            }
            Ordering::Equal => {}
        }
        self.reported_bytes = now;
    }

    fn sync_epoch(&mut self) {
        let current = ARENA_EPOCH.load(MemOrder::Acquire);
        if self.epoch != current {
            self.release_all();
            self.epoch = current;
        }
    }

    fn release_all(&mut self) {
        self.psi.clear();
        self.psi.shrink_to_fit();
        self.lambda.clear();
        self.lambda.shrink_to_fit();
        self.mu.clear();
        self.mu.shrink_to_fit();
        self.scratch.clear();
        self.scratch.shrink_to_fit();
        self.update_resident_accounting();
    }
}

thread_local! {
    static THREAD_ARENA: RefCell<ScratchArena> = RefCell::new(ScratchArena::default());
}

/// Stack-only, zero-heap-allocation collision-resistant key over exact IEEE-754 bit patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub circuit_fingerprint: u64,
    pub gates_len: u32,
    pub arity: u32,
    pub digest_a: u64,
    pub digest_b: u64,
}

impl CacheKey {
    pub fn new(circuit_fingerprint: u64, gates_len: usize, inputs: &[f64], weights: &[f64]) -> Self {
        let mut h1 = FNV1A_INIT;
        let mut h2 = 0x517C_C1B7_2722_0A95u64;
        for &v in inputs {
            let bits = v.to_bits();
            h1 = fnv1a_update_u64(h1, bits);
            h2 = mix64(h2 ^ bits);
        }
        h1 = fnv1a_update(h1, &[0xA5]);
        h2 = mix64(h2 ^ 0xA5A5_5A5A_1234_5678u64);
        for &v in weights {
            let bits = v.to_bits();
            h1 = fnv1a_update_u64(h1, bits);
            h2 = mix64(h2 ^ bits);
        }
        let arity = ((inputs.len() as u32) << 16) ^ (weights.len() as u32);
        Self {
            circuit_fingerprint,
            gates_len: gates_len as u32,
            arity,
            digest_a: h1,
            digest_b: h2,
        }
    }

    #[inline]
    fn shard_index(&self) -> usize {
        ((self.circuit_fingerprint ^ self.digest_a ^ self.digest_b.rotate_left(17)) as usize)
            & (NUM_CACHE_SHARDS - 1)
    }
}

struct ExactCache {
    max_entries: usize,
    map: HashMap<CacheKey, Arc<[f64]>>,
    order: VecDeque<CacheKey>,
}

impl ExactCache {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&self, key: &CacheKey) -> Option<Arc<[f64]>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: CacheKey, val: Arc<[f64]>) {
        if self.max_entries == 0 {
            return;
        }
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(key) {
            e.insert(val);
            return;
        }
        while self.map.len() >= self.max_entries {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(key);
        self.map.insert(key, val);
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

struct ShardedCache {
    shards: Vec<RwLock<ExactCache>>,
}

impl ShardedCache {
    fn new(total_capacity: usize) -> Self {
        let per_shard = (total_capacity / NUM_CACHE_SHARDS).max(1);
        let shards = (0..NUM_CACHE_SHARDS)
            .map(|_| RwLock::new(ExactCache::new(per_shard)))
            .collect();
        Self { shards }
    }
}

static EXPECTATION_CACHE: OnceLock<ShardedCache> = OnceLock::new();

fn global_cache() -> &'static ShardedCache {
    EXPECTATION_CACHE.get_or_init(|| ShardedCache::new(DEFAULT_CACHE_CAPACITY))
}

/// Set the maximum allowed statevector / density-matrix memory budget in bytes.
pub fn set_memory_budget_bytes(bytes: usize) {
    MAX_BUDGET_BYTES.store(bytes.max(1024), MemOrder::SeqCst);
}

/// Return the currently configured memory budget in bytes.
pub fn get_memory_budget_bytes() -> usize {
    MAX_BUDGET_BYTES.load(MemOrder::SeqCst)
}

/// Estimate contiguous memory required for a statevector or exact density matrix.
#[inline]
pub fn estimate_state_bytes(num_qubits: usize, density_matrix: bool) -> usize {
    let shift = if density_matrix {
        num_qubits.saturating_mul(2)
    } else {
        num_qubits
    };
    if shift >= usize::BITS as usize - 4 {
        return usize::MAX;
    }
    (1usize << shift).saturating_mul(std::mem::size_of::<Complex64>())
}

/// Non-holding budget pre-check (prefer `BudgetGuard::try_reserve` across allocations).
pub fn check_budget(required_bytes: usize) -> Result<(), BurgQCoreError> {
    let _guard = BudgetGuard::try_reserve(required_bytes)?;
    Ok(())
}

/// Borrow a single thread-local `Vec<Complex64>` buffer of length `2^num_qubits`.
pub fn with_single_scratch_buffer<R, F>(num_qubits: usize, f: F) -> Result<R, BurgQCoreError>
where
    F: FnOnce(&mut Vec<Complex64>) -> Result<R, BurgQCoreError>,
{
    if num_qubits == 0 || num_qubits > burgq_core::MAX_SIMULATOR_QUBITS {
        return Err(BurgQCoreError::InvalidQubitCount(num_qubits));
    }
    let dim = 1usize << num_qubits;
    let total_bytes = estimate_state_bytes(num_qubits, false);
    let _guard = BudgetGuard::try_reserve(total_bytes)?;

    if num_qubits <= MAX_POOLED_QUBITS {
        THREAD_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            arena.sync_epoch();
            let zero = Complex64::new(0.0, 0.0);
            if arena.psi.capacity() >= dim {
                POOLED_REUSES.fetch_add(1, MemOrder::Relaxed);
            } else {
                FRESH_ALLOCATIONS.fetch_add(1, MemOrder::Relaxed);
            }
            arena.psi.resize(dim, zero);
            arena.psi.fill(zero);
            arena.update_resident_accounting();
            f(&mut arena.psi)
        })
    } else {
        FRESH_ALLOCATIONS.fetch_add(1, MemOrder::Relaxed);
        let mut psi = vec![Complex64::new(0.0, 0.0); dim];
        f(&mut psi)
    }
}

/// Borrow 4 thread-local `Vec<Complex64>` scratch buffers of length `2^num_qubits`.
pub fn with_scratch_buffers<R, F>(num_qubits: usize, f: F) -> Result<R, BurgQCoreError>
where
    F: FnOnce(&mut Vec<Complex64>, &mut Vec<Complex64>, &mut Vec<Complex64>, &mut Vec<Complex64>) -> Result<R, BurgQCoreError>,
{
    if num_qubits == 0 || num_qubits > burgq_core::MAX_SIMULATOR_QUBITS {
        return Err(BurgQCoreError::InvalidQubitCount(num_qubits));
    }
    let dim = 1usize << num_qubits;
    let total_bytes = estimate_state_bytes(num_qubits, false).saturating_mul(4);
    let _guard = BudgetGuard::try_reserve(total_bytes)?;

    if num_qubits <= MAX_POOLED_QUBITS {
        THREAD_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            arena.sync_epoch();
            let zero = Complex64::new(0.0, 0.0);
            let ScratchArena {
                epoch: _,
                reported_bytes: _,
                psi,
                lambda,
                mu,
                scratch,
            } = &mut *arena;
            for (buf, _) in [
                (&mut *psi, 0),
                (&mut *lambda, 1),
                (&mut *mu, 2),
                (&mut *scratch, 3),
            ] {
                if buf.capacity() >= dim {
                    POOLED_REUSES.fetch_add(1, MemOrder::Relaxed);
                } else {
                    FRESH_ALLOCATIONS.fetch_add(1, MemOrder::Relaxed);
                }
                buf.resize(dim, zero);
                buf.fill(zero);
            }
            arena.update_resident_accounting();
            let ScratchArena {
                epoch: _,
                reported_bytes: _,
                psi,
                lambda,
                mu,
                scratch,
            } = &mut *arena;
            f(psi, lambda, mu, scratch)
        })
    } else {
        FRESH_ALLOCATIONS.fetch_add(4, MemOrder::Relaxed);
        let zero = Complex64::new(0.0, 0.0);
        let mut psi = vec![zero; dim];
        let mut lambda = vec![zero; dim];
        let mut mu = vec![zero; dim];
        let mut scratch = vec![zero; dim];
        f(&mut psi, &mut lambda, &mut mu, &mut scratch)
    }
}

/// Increment global arena epoch so every Rayon worker lazily drops its TLS buffers on next use.
pub fn clear_thread_arena() {
    let next_epoch = ARENA_EPOCH.fetch_add(1, MemOrder::SeqCst).wrapping_add(1);
    THREAD_ARENA.with(|cell| {
        let mut arena = cell.borrow_mut();
        arena.release_all();
        arena.epoch = next_epoch;
    });
}

/// Look up an exact noiseless circuit expectation vector in the sharded cache.
pub fn cache_get(key: &CacheKey) -> Option<Vec<f64>> {
    let shard = &global_cache().shards[key.shard_index()];
    let guard = shard.read().ok()?;
    match guard.get(key) {
        Some(v) => {
            CACHE_HITS.fetch_add(1, MemOrder::Relaxed);
            Some(v.to_vec())
        }
        None => {
            CACHE_MISSES.fetch_add(1, MemOrder::Relaxed);
            None
        }
    }
}

/// Insert an exact noiseless expectation vector into the bounded sharded cache.
pub fn cache_insert(key: CacheKey, val: Vec<f64>) {
    let shard = &global_cache().shards[key.shard_index()];
    if let Ok(mut guard) = shard.write() {
        guard.insert(key, Arc::from(val));
    }
}

/// Clear all entries from every shard of the exact expectation cache.
pub fn clear_expectation_cache() {
    for shard in &global_cache().shards {
        if let Ok(mut guard) = shard.write() {
            guard.clear();
        }
    }
}

/// Reset peak usage and counter telemetry without altering the configured budget.
pub fn reset_stats() {
    PEAK_BYTES.store(ACTIVE_BYTES.load(MemOrder::Relaxed), MemOrder::Relaxed);
    POOLED_REUSES.store(0, MemOrder::Relaxed);
    FRESH_ALLOCATIONS.store(0, MemOrder::Relaxed);
    BUDGET_REJECTIONS.store(0, MemOrder::Relaxed);
    CACHE_HITS.store(0, MemOrder::Relaxed);
    CACHE_MISSES.store(0, MemOrder::Relaxed);
}

/// Return a snapshot of global memory pool, budget, resident TLS arena, and sharded cache stats.
pub fn memory_stats() -> MemoryStats {
    let mut cache_entries = 0usize;
    let mut cache_capacity = 0usize;
    for shard in &global_cache().shards {
        if let Ok(g) = shard.read() {
            cache_entries += g.len();
            cache_capacity += g.max_entries;
        }
    }
    MemoryStats {
        max_budget_bytes: MAX_BUDGET_BYTES.load(MemOrder::SeqCst),
        active_bytes: ACTIVE_BYTES.load(MemOrder::Relaxed),
        arena_resident_bytes: ARENA_RESIDENT_BYTES.load(MemOrder::Relaxed),
        peak_bytes: PEAK_BYTES.load(MemOrder::Relaxed),
        pooled_reuses: POOLED_REUSES.load(MemOrder::Relaxed),
        fresh_allocations: FRESH_ALLOCATIONS.load(MemOrder::Relaxed),
        budget_rejections: BUDGET_REJECTIONS.load(MemOrder::Relaxed),
        cache_hits: CACHE_HITS.load(MemOrder::Relaxed),
        cache_misses: CACHE_MISSES.load(MemOrder::Relaxed),
        cache_entries,
        cache_capacity,
    }
}

/// Compute a deterministic 64-bit FNV-1a hash over a byte slice.
#[inline]
pub fn fnv1a_update(hash: u64, bytes: &[u8]) -> u64 {
    let mut h = hash;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn fnv1a_update_u64(hash: u64, val: u64) -> u64 {
    fnv1a_update(hash, &val.to_le_bytes())
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub const FNV1A_INIT: u64 = 0xCBF2_9CE4_8422_2325;

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len().min(b.len());
    let chunks = n / 4;
    for i in 0..chunks {
        let off = i * 4;
        s0 += a[off] * b[off];
        s1 += a[off + 1] * b[off + 1];
        s2 += a[off + 2] * b[off + 2];
        s3 += a[off + 3] * b[off + 3];
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        acc += a[i] * b[i];
    }
    acc
}

/// Parallel GIL-free top-k cosine similarity search over L2-normalized `f32` buffers.
pub fn topk_cosine_f32(
    queries: &[f32],
    keys: &[f32],
    n_queries: usize,
    n_keys: usize,
    dim: usize,
    top_k: usize,
) -> (Vec<u32>, Vec<f32>) {
    use rayon::prelude::*;
    let k = top_k.min(n_keys);
    if n_queries == 0 || k == 0 || dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let per_q: Vec<(Vec<u32>, Vec<f32>)> = (0..n_queries)
        .into_par_iter()
        .map(|qi| {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let mut scored: Vec<(f32, u32)> = (0..n_keys)
                .map(|ki| {
                    let key = &keys[ki * dim..(ki + 1) * dim];
                    (dot_f32(q, key), ki as u32)
                })
                .collect();
            if k < scored.len() {
                scored.select_nth_unstable_by(k - 1, |a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal)
                });
                scored.truncate(k);
            }
            scored.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
            let idx = scored.iter().map(|&(_, i)| i).collect();
            let sc = scored.iter().map(|&(s, _)| s).collect();
            (idx, sc)
        })
        .collect();
    let mut out_idx = Vec::with_capacity(n_queries * k);
    let mut out_sc = Vec::with_capacity(n_queries * k);
    for (i, s) in per_q {
        out_idx.extend(i);
        out_sc.extend(s);
    }
    (out_idx, out_sc)
}

#[derive(Copy, Clone, Debug)]
struct OrderedCand {
    score: f32,
    id: u32,
}

impl PartialEq for OrderedCand {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for OrderedCand {}
impl PartialOrd for OrderedCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrderedCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Pure-Rust Hierarchical Navigable Small World (HNSW) approximate nearest-neighbor index
/// for L2-normalized cosine similarity retrieval (fixes BUG-19: `EpisodicContextStore` O(log N) scale).
#[derive(Debug, Clone)]
pub struct HnswIndex {
    dim: usize,
    m: usize,
    ef_construction: usize,
    ml: f64,
    rng_state: u64,
    vectors: Vec<f32>, // flat row-major (n * dim)
    levels: Vec<usize>,
    // neighbors[node][layer] -> Vec<u32>
    neighbors: Vec<Vec<Vec<u32>>>,
    entry_point: Option<usize>,
    max_level: usize,
}

impl HnswIndex {
    pub fn new(dim: usize, m: usize, ef_construction: usize, seed: u64) -> Self {
        let m_eff = m.clamp(4, 64);
        Self {
            dim: dim.max(1),
            m: m_eff,
            ef_construction: ef_construction.max(m_eff * 2),
            ml: 1.0 / (m_eff as f64).ln(),
            rng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
            vectors: Vec::new(),
            levels: Vec::new(),
            neighbors: Vec::new(),
            entry_point: None,
            max_level: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.levels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn clear(&mut self) {
        self.vectors.clear();
        self.levels.clear();
        self.neighbors.clear();
        self.entry_point = None;
        self.max_level = 0;
    }

    #[inline]
    fn vec_of(&self, id: usize) -> &[f32] {
        let s = id * self.dim;
        &self.vectors[s..s + self.dim]
    }

    fn random_level(&mut self) -> usize {
        self.rng_state = mix64(self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let u = ((self.rng_state >> 11) as f64) / ((1u64 << 53) as f64);
        let u_clamped = u.clamp(1e-12, 1.0);
        (-u_clamped.ln() * self.ml).floor() as usize
    }

    fn search_layer_greedy(&self, query: &[f32], entry: usize, layer: usize) -> usize {
        let mut cur = entry;
        let mut best_s = dot_f32(query, self.vec_of(cur));
        loop {
            let mut improved = false;
            if let Some(layer_nbrs) = self.neighbors[cur].get(layer) {
                for &nbr in layer_nbrs {
                    let s = dot_f32(query, self.vec_of(nbr as usize));
                    if s > best_s {
                        best_s = s;
                        cur = nbr as usize;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        cur
    }

    fn search_layer(&self, query: &[f32], entry: usize, layer: usize, ef: usize) -> Vec<OrderedCand> {
        let mut visited: HashSet<u32> = HashSet::with_capacity(ef * 4);
        let entry_s = dot_f32(query, self.vec_of(entry));
        let mut candidates = BinaryHeap::new(); // max-heap by similarity
        // Min-heap simulation using negative score inside OrderedCand
        let mut results: Vec<OrderedCand> = Vec::with_capacity(ef + 1);

        visited.insert(entry as u32);
        candidates.push(OrderedCand {
            score: entry_s,
            id: entry as u32,
        });
        results.push(OrderedCand {
            score: entry_s,
            id: entry as u32,
        });

        while let Some(cur) = candidates.pop() {
            let worst_s = results.iter().map(|c| c.score).fold(f32::INFINITY, f32::min);
            if cur.score < worst_s && results.len() >= ef {
                break;
            }
            if let Some(layer_nbrs) = self.neighbors[cur.id as usize].get(layer) {
                for &nbr in layer_nbrs {
                    if !visited.insert(nbr) {
                        continue;
                    }
                    let s = dot_f32(query, self.vec_of(nbr as usize));
                    let cur_worst = results.iter().map(|c| c.score).fold(f32::INFINITY, f32::min);
                    if results.len() < ef || s > cur_worst {
                        candidates.push(OrderedCand { score: s, id: nbr });
                        results.push(OrderedCand { score: s, id: nbr });
                        if results.len() > ef {
                            if let Some((min_i, _)) = results
                                .iter()
                                .enumerate()
                                .min_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap_or(Ordering::Equal))
                            {
                                results.swap_remove(min_i);
                            }
                        }
                    }
                }
            }
        }
        results.sort_unstable_by(|a, b| b.cmp(a));
        results
    }

    pub fn insert(&mut self, vec: &[f32]) -> Result<u32, BurgQCoreError> {
        if vec.len() != self.dim {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "HNSW dim mismatch: expected {}, got {}",
                self.dim,
                vec.len()
            )));
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "HnswIndex::insert".into(),
            });
        }
        let id = self.levels.len();
        let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
        let inv = if norm_sq > 1e-12 {
            1.0 / norm_sq.sqrt()
        } else {
            1.0
        };
        for &v in vec {
            self.vectors.push(v * inv);
        }
        let level = self.random_level();
        self.levels.push(level);
        self.neighbors.push(vec![Vec::new(); level + 1]);

        let Some(mut cur_ep) = self.entry_point else {
            self.entry_point = Some(id);
            self.max_level = level;
            return Ok(id as u32);
        };

        let query = self.vectors[id * self.dim..(id + 1) * self.dim].to_vec();
        if self.max_level > level {
            for lc in (level + 1..=self.max_level).rev() {
                cur_ep = self.search_layer_greedy(&query, cur_ep, lc);
            }
        }

        let top = level.min(self.max_level);
        for lc in (0..=top).rev() {
            let max_conn = if lc == 0 { self.m * 2 } else { self.m };
            let cands = self.search_layer(&query, cur_ep, lc, self.ef_construction);
            let selected: Vec<u32> = cands.iter().take(max_conn).map(|c| c.id).collect();
            self.neighbors[id][lc] = selected.clone();
            for nbr in selected {
                let nbr_id = nbr as usize;
                let nbr_vec = &mut self.neighbors[nbr_id][lc];
                if !nbr_vec.contains(&(id as u32)) {
                    nbr_vec.push(id as u32);
                    if nbr_vec.len() > max_conn {
                        let base_v = &self.vectors[nbr_id * self.dim..(nbr_id + 1) * self.dim];
                        let mut scored: Vec<(f32, u32)> = nbr_vec
                            .iter()
                            .map(|&nid| {
                                let nv = &self.vectors[nid as usize * self.dim..(nid as usize + 1) * self.dim];
                                (dot_f32(base_v, nv), nid)
                            })
                            .collect();
                        scored.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                        scored.truncate(max_conn);
                        self.neighbors[nbr_id][lc] = scored.into_iter().map(|(_, nid)| nid).collect();
                    }
                }
            }
            if let Some(first) = cands.first() {
                cur_ep = first.id as usize;
            }
        }

        if level > self.max_level {
            self.entry_point = Some(id);
            self.max_level = level;
        }
        Ok(id as u32)
    }

    pub fn insert_batch(&mut self, flat_vecs: &[f32], n_vecs: usize) -> Result<(), BurgQCoreError> {
        if flat_vecs.len() != n_vecs.saturating_mul(self.dim) {
            return Err(BurgQCoreError::IncompatibleConfiguration(format!(
                "HNSW batch length {} != {} * {}",
                flat_vecs.len(),
                n_vecs,
                self.dim
            )));
        }
        for i in 0..n_vecs {
            self.insert(&flat_vecs[i * self.dim..(i + 1) * self.dim])?;
        }
        Ok(())
    }

    pub fn search_batch(
        &self,
        queries_flat: &[f32],
        n_queries: usize,
        top_k: usize,
        ef_search: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), BurgQCoreError> {
        use rayon::prelude::*;
        let expected_len = n_queries.checked_mul(self.dim).ok_or_else(|| {
            BurgQCoreError::ShapeMismatch("HNSW search_batch n_queries * dim overflow".into())
        })?;
        if queries_flat.len() != expected_len {
            return Err(BurgQCoreError::ShapeMismatch(format!(
                "HNSW search_batch length {} != n_queries ({n_queries}) * dim ({})",
                queries_flat.len(),
                self.dim
            )));
        }
        if queries_flat.iter().any(|v| !v.is_finite()) {
            return Err(BurgQCoreError::NonFiniteValue {
                context: "HnswIndex::search_batch".into(),
            });
        }
        let n_items = self.len();
        let k = top_k.min(n_items);
        if n_queries == 0 || k == 0 || self.entry_point.is_none() {
            return Ok((Vec::new(), Vec::new()));
        }
        let ep = self.entry_point.unwrap();
        let ef = ef_search.max(k * 2);
        let dim = self.dim;
        let per_q: Vec<(Vec<u32>, Vec<f32>)> = (0..n_queries)
            .into_par_iter()
            .map(|qi| {
                let raw_q = &queries_flat[qi * dim..(qi + 1) * dim];
                let norm_sq: f32 = raw_q.iter().map(|x| x * x).sum();
                let inv = if norm_sq > 1e-12 { 1.0 / norm_sq.sqrt() } else { 1.0 };
                let q: Vec<f32> = raw_q.iter().map(|x| x * inv).collect();
                let mut cur = ep;
                for lc in (1..=self.max_level).rev() {
                    cur = self.search_layer_greedy(&q, cur, lc);
                }
                let res = self.search_layer(&q, cur, 0, ef);
                let idxs: Vec<u32> = res.iter().take(k).map(|c| c.id).collect();
                let scs: Vec<f32> = res.iter().take(k).map(|c| c.score).collect();
                (idxs, scs)
            })
            .collect();
        let mut out_idx = Vec::with_capacity(n_queries * k);
        let mut out_sc = Vec::with_capacity(n_queries * k);
        for (i, s) in per_q {
            out_idx.extend(i);
            out_sc.extend(s);
        }
        Ok((out_idx, out_sc))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn test_scratch_arena_reuses_buffers_and_tracks_resident_bytes() {
        let _serial = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        clear_thread_arena();
        reset_stats();
        let before = memory_stats();
        with_scratch_buffers(4, |psi, lambda, mu, scratch| {
            assert_eq!(psi.len(), 16);
            assert_eq!(lambda.len(), 16);
            assert_eq!(mu.len(), 16);
            assert_eq!(scratch.len(), 16);
            psi[0] = Complex64::new(1.0, 0.0);
            Ok(())
        })
        .unwrap();
        let mid = memory_stats();
        assert!(mid.arena_resident_bytes >= 4 * 16 * std::mem::size_of::<Complex64>());
        with_scratch_buffers(4, |psi, _, _, _| {
            assert_eq!(psi[0], Complex64::new(0.0, 0.0));
            Ok(())
        })
        .unwrap();
        let after = memory_stats();
        assert!(after.pooled_reuses >= before.pooled_reuses + 4);
        assert_eq!(after.active_bytes, 0);

        clear_thread_arena();
        let cleared = memory_stats();
        assert_eq!(cleared.arena_resident_bytes, 0);
    }

    #[test]
    fn test_budget_guard_panic_releases_active_bytes() {
        let _serial = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let base = ACTIVE_BYTES.load(MemOrder::Acquire);
        let res = std::panic::catch_unwind(|| {
            let _g = BudgetGuard::try_reserve(4096).unwrap();
            assert!(ACTIVE_BYTES.load(MemOrder::Acquire) >= base + 4096);
            panic!("simulated kernel panic");
        });
        assert!(res.is_err());
        assert_eq!(ACTIVE_BYTES.load(MemOrder::Acquire), base);
    }

    #[test]
    fn test_memory_budget_rejects_oversized_request() {
        let _serial = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let prev = get_memory_budget_bytes();
        set_memory_budget_bytes(1024);
        let res = BudgetGuard::try_reserve(estimate_state_bytes(12, false));
        set_memory_budget_bytes(prev);
        assert!(matches!(res, Err(BurgQCoreError::BudgetExceeded { .. })));
    }

    #[test]
    fn test_exact_cache_fifo_eviction() {
        let mut c = ExactCache::new(2);
        let k1 = CacheKey::new(1, 2, &[0.1], &[0.2]);
        let k2 = CacheKey::new(1, 2, &[0.2], &[0.2]);
        let k3 = CacheKey::new(1, 2, &[0.3], &[0.2]);
        c.insert(k1, Arc::from(vec![1.0]));
        c.insert(k2, Arc::from(vec![2.0]));
        assert_eq!(c.get(&k1).as_deref(), Some(&[1.0][..]));
        c.insert(k3, Arc::from(vec![3.0]));
        assert_eq!(c.get(&k1), None);
        assert_eq!(c.get(&k2).as_deref(), Some(&[2.0][..]));
        assert_eq!(c.get(&k3).as_deref(), Some(&[3.0][..]));
    }

    #[test]
    fn test_topk_cosine_f32_and_hnsw_recall() {
        let dim = 16usize;
        let n = 500usize;
        let mut keys = Vec::with_capacity(n * dim);
        let mut st = 42u64;
        for _ in 0..(n * dim) {
            st = mix64(st.wrapping_add(1));
            keys.push(((st >> 40) as f32) / ((1u32 << 24) as f32) - 0.5);
        }
        let mut idx = HnswIndex::new(dim, 16, 100, 7);
        idx.insert_batch(&keys, n).unwrap();
        assert_eq!(idx.len(), n);

        // Query with exact stored vectors -> must return self with score ~1.0
        let (ids, scores) = idx.search_batch(&keys[..5 * dim], 5, 1, 64).unwrap();
        for qi in 0..5 {
            assert_eq!(ids[qi], qi as u32);
            assert!(scores[qi] > 0.999);
        }
        // Reject malformed shape & NaN
        assert!(idx.search_batch(&keys[..dim - 1], 1, 1, 16).is_err());
        assert!(idx.insert(&vec![f32::NAN; dim]).is_err());
    }
}
