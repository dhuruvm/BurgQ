use burgq_core::BurgQCoreError;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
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
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static ARENA_EPOCH: AtomicU64 = AtomicU64::new(1);
static POOLED_REUSES: AtomicU64 = AtomicU64::new(0);
static FRESH_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static BUDGET_REJECTIONS: AtomicU64 = AtomicU64::new(0);
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of BURG Q's Rust memory manager telemetry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryStats {
    pub max_budget_bytes: usize,
    pub active_bytes: usize,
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
        let limit = MAX_BUDGET_BYTES.load(Ordering::Acquire);
        let mut cur = ACTIVE_BYTES.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes).filter(|&n| n <= limit).ok_or_else(|| {
                BUDGET_REJECTIONS.fetch_add(1, Ordering::Relaxed);
                BurgQCoreError::BudgetExceeded {
                    requested: bytes,
                    active: cur,
                    limit,
                }
            })?;
            match ACTIVE_BYTES.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    PEAK_BYTES.fetch_max(next, Ordering::Relaxed);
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
            ACTIVE_BYTES.fetch_sub(self.bytes, Ordering::Release);
        }
    }
}

struct ScratchArena {
    epoch: u64,
    psi: Vec<Complex64>,
    lambda: Vec<Complex64>,
    mu: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl Default for ScratchArena {
    fn default() -> Self {
        Self {
            epoch: ARENA_EPOCH.load(Ordering::Acquire),
            psi: Vec::new(),
            lambda: Vec::new(),
            mu: Vec::new(),
            scratch: Vec::new(),
        }
    }
}

impl ScratchArena {
    fn sync_epoch(&mut self) {
        let current = ARENA_EPOCH.load(Ordering::Acquire);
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
    MAX_BUDGET_BYTES.store(bytes.max(1024), Ordering::SeqCst);
}

/// Return the currently configured memory budget in bytes.
pub fn get_memory_budget_bytes() -> usize {
    MAX_BUDGET_BYTES.load(Ordering::SeqCst)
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

/// Borrow a single thread-local `Vec<Complex64>` buffer of length `2^num_qubits`
/// (used by forward statevector simulation to avoid per-sample heap allocation).
pub fn with_single_scratch_buffer<R, F>(num_qubits: usize, f: F) -> Result<R, BurgQCoreError>
where
    F: FnOnce(&mut Vec<Complex64>) -> Result<R, BurgQCoreError>,
{
    let dim = 1usize << num_qubits;
    let total_bytes = estimate_state_bytes(num_qubits, false);
    let _guard = BudgetGuard::try_reserve(total_bytes)?;

    if num_qubits <= MAX_POOLED_QUBITS {
        THREAD_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            arena.sync_epoch();
            let zero = Complex64::new(0.0, 0.0);
            if arena.psi.capacity() >= dim {
                POOLED_REUSES.fetch_add(1, Ordering::Relaxed);
            } else {
                FRESH_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            }
            arena.psi.resize(dim, zero);
            arena.psi.fill(zero);
            f(&mut arena.psi)
        })
    } else {
        FRESH_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        let mut psi = vec![Complex64::new(0.0, 0.0); dim];
        f(&mut psi)
    }
}

/// Borrow 4 thread-local `Vec<Complex64>` scratch buffers of length `2^num_qubits`,
/// reusing capacity across calls to eliminate inner-loop heap allocations.
pub fn with_scratch_buffers<R, F>(num_qubits: usize, f: F) -> Result<R, BurgQCoreError>
where
    F: FnOnce(&mut Vec<Complex64>, &mut Vec<Complex64>, &mut Vec<Complex64>, &mut Vec<Complex64>) -> Result<R, BurgQCoreError>,
{
    let dim = 1usize << num_qubits;
    let total_bytes = estimate_state_bytes(num_qubits, false).saturating_mul(4);
    let _guard = BudgetGuard::try_reserve(total_bytes)?;

    if num_qubits <= MAX_POOLED_QUBITS {
        THREAD_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            arena.sync_epoch();
            let ScratchArena {
                epoch: _,
                psi,
                lambda,
                mu,
                scratch,
            } = &mut *arena;
            let zero = Complex64::new(0.0, 0.0);
            for buf in [&mut *psi, &mut *lambda, &mut *mu, &mut *scratch] {
                if buf.capacity() >= dim {
                    POOLED_REUSES.fetch_add(1, Ordering::Relaxed);
                } else {
                    FRESH_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
                }
                buf.resize(dim, zero);
                buf.fill(zero);
            }
            f(psi, lambda, mu, scratch)
        })
    } else {
        FRESH_ALLOCATIONS.fetch_add(4, Ordering::Relaxed);
        let zero = Complex64::new(0.0, 0.0);
        let mut psi = vec![zero; dim];
        let mut lambda = vec![zero; dim];
        let mut mu = vec![zero; dim];
        let mut scratch = vec![zero; dim];
        f(&mut psi, &mut lambda, &mut mu, &mut scratch)
    }
}

/// Increment global arena epoch so every Rayon worker lazily drops its TLS buffers on next use,
/// and release the current thread's arena immediately.
pub fn clear_thread_arena() {
    let next_epoch = ARENA_EPOCH.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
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
            CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            Some(v.to_vec())
        }
        None => {
            CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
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
    PEAK_BYTES.store(ACTIVE_BYTES.load(Ordering::Relaxed), Ordering::Relaxed);
    POOLED_REUSES.store(0, Ordering::Relaxed);
    FRESH_ALLOCATIONS.store(0, Ordering::Relaxed);
    BUDGET_REJECTIONS.store(0, Ordering::Relaxed);
    CACHE_HITS.store(0, Ordering::Relaxed);
    CACHE_MISSES.store(0, Ordering::Relaxed);
}

/// Return a snapshot of global memory pool, budget, and sharded cache statistics.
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
        max_budget_bytes: MAX_BUDGET_BYTES.load(Ordering::SeqCst),
        active_bytes: ACTIVE_BYTES.load(Ordering::Relaxed),
        peak_bytes: PEAK_BYTES.load(Ordering::Relaxed),
        pooled_reuses: POOLED_REUSES.load(Ordering::Relaxed),
        fresh_allocations: FRESH_ALLOCATIONS.load(Ordering::Relaxed),
        budget_rejections: BUDGET_REJECTIONS.load(Ordering::Relaxed),
        cache_hits: CACHE_HITS.load(Ordering::Relaxed),
        cache_misses: CACHE_MISSES.load(Ordering::Relaxed),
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

/// Parallel GIL-free top-k cosine similarity search over L2-normalized `f32` buffers.
///
/// `queries`: `(n_queries, dim)` row-major, `keys`: `(n_keys, dim)` row-major.
/// Returns `(indices, scores)` each of length `n_queries * min(top_k, n_keys)`.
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
                    let mut dot = 0.0f32;
                    for d in 0..dim {
                        dot += q[d] * key[d];
                    }
                    (dot, ki as u32)
                })
                .collect();
            if k < scored.len() {
                scored.select_nth_unstable_by(k - 1, |a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                scored.truncate(k);
            }
            scored.sort_unstable_by(|a, b| {
                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
            });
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn test_scratch_arena_reuses_buffers_and_epoch_resets() {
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
        with_scratch_buffers(4, |psi, _, _, _| {
            assert_eq!(psi[0], Complex64::new(0.0, 0.0));
            Ok(())
        })
        .unwrap();
        let after = memory_stats();
        assert!(after.pooled_reuses >= before.pooled_reuses + 4);
        assert_eq!(after.active_bytes, 0);

        clear_thread_arena();
        let epoch_after = ARENA_EPOCH.load(Ordering::Acquire);
        assert!(epoch_after >= 2);
    }

    #[test]
    fn test_budget_guard_panic_releases_active_bytes() {
        let _serial = TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let base = ACTIVE_BYTES.load(Ordering::Acquire);
        let res = std::panic::catch_unwind(|| {
            let _g = BudgetGuard::try_reserve(4096).unwrap();
            assert!(ACTIVE_BYTES.load(Ordering::Acquire) >= base + 4096);
            panic!("simulated kernel panic");
        });
        assert!(res.is_err());
        assert_eq!(ACTIVE_BYTES.load(Ordering::Acquire), base);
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
    fn test_topk_cosine_f32_exact() {
        let keys = vec![
            1.0f32, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.70710677, 0.70710677, 0.0,
        ];
        let q = vec![1.0f32, 0.1, 0.0];
        let (idx, sc) = topk_cosine_f32(&q, &keys, 1, 4, 3, 2);
        assert_eq!(idx, vec![0, 3]);
        assert!((sc[0] - 1.0).abs() < 1e-6);
        assert!((sc[1] - 0.777817).abs() < 1e-4);
    }
}
