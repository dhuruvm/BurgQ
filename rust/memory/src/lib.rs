use burgq_core::BurgQCoreError;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// Default memory ceiling for BURG Q Rust allocations (2 GiB).
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum qubit count eligible for thread-local scratch pooling (2^18 * 16 B = 4 MiB/buffer).
pub const MAX_POOLED_QUBITS: usize = 18;
/// Maximum exact expectation cache entries kept in FIFO ring order.
pub const DEFAULT_CACHE_CAPACITY: usize = 4096;

static MAX_BUDGET_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_MEMORY_BUDGET_BYTES);
static ACTIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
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

#[derive(Default)]
struct ScratchArena {
    psi: Vec<Complex64>,
    lambda: Vec<Complex64>,
    mu: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

thread_local! {
    static THREAD_ARENA: RefCell<ScratchArena> = RefCell::new(ScratchArena::default());
}

/// Collision-free key using full `u64` IEEE-754 bit patterns of inputs and weights.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub circuit_fingerprint: u64,
    pub gates_len: usize,
    pub inputs_bits: Vec<u64>,
    pub weights_bits: Vec<u64>,
}

impl CacheKey {
    pub fn new(circuit_fingerprint: u64, gates_len: usize, inputs: &[f64], weights: &[f64]) -> Self {
        Self {
            circuit_fingerprint,
            gates_len,
            inputs_bits: inputs.iter().map(|v| v.to_bits()).collect(),
            weights_bits: weights.iter().map(|v| v.to_bits()).collect(),
        }
    }
}

struct ExactCache {
    max_entries: usize,
    map: HashMap<CacheKey, Vec<f64>>,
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

    fn get(&self, key: &CacheKey) -> Option<Vec<f64>> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: CacheKey, val: Vec<f64>) {
        if self.max_entries == 0 {
            return;
        }
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(key.clone()) {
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
        self.order.push_back(key.clone());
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

static EXPECTATION_CACHE: OnceLock<Mutex<ExactCache>> = OnceLock::new();

fn global_cache() -> &'static Mutex<ExactCache> {
    EXPECTATION_CACHE.get_or_init(|| Mutex::new(ExactCache::new(DEFAULT_CACHE_CAPACITY)))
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

/// Enforce the configured memory ceiling before allocating quantum state buffers.
pub fn check_budget(required_bytes: usize) -> Result<(), BurgQCoreError> {
    let limit = MAX_BUDGET_BYTES.load(Ordering::SeqCst);
    let current = ACTIVE_BYTES.load(Ordering::Relaxed);
    if required_bytes > limit || current.saturating_add(required_bytes) > limit {
        BUDGET_REJECTIONS.fetch_add(1, Ordering::Relaxed);
        return Err(BurgQCoreError::IncompatibleConfiguration(format!(
            "Allocation of {required_bytes} bytes (active={current} bytes) exceeds configured BURG Q memory budget of {limit} bytes"
        )));
    }
    Ok(())
}

/// Track peak active memory usage across concurrent Rayon worker threads.
fn record_active_add(bytes: usize) {
    let next = ACTIVE_BYTES.fetch_add(bytes, Ordering::Relaxed).saturating_add(bytes);
    PEAK_BYTES.fetch_max(next, Ordering::Relaxed);
}

fn record_active_sub(bytes: usize) {
    let _ = ACTIVE_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(bytes))
    });
}

/// Borrow 4 thread-local `Vec<Complex64>` scratch buffers of length `2^num_qubits`,
/// reusing capacity across calls to eliminate inner-loop heap allocations.
pub fn with_scratch_buffers<R, F>(num_qubits: usize, f: F) -> Result<R, BurgQCoreError>
where
    F: FnOnce(&mut Vec<Complex64>, &mut Vec<Complex64>, &mut Vec<Complex64>, &mut Vec<Complex64>) -> Result<R, BurgQCoreError>,
{
    let dim = 1usize << num_qubits;
    let total_bytes = estimate_state_bytes(num_qubits, false).saturating_mul(4);
    check_budget(total_bytes)?;
    record_active_add(total_bytes);

    let result = if num_qubits <= MAX_POOLED_QUBITS {
        THREAD_ARENA.with(|cell| {
            let mut arena = cell.borrow_mut();
            let ScratchArena {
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
    };

    record_active_sub(total_bytes);
    result
}

/// Release the current thread's pooled scratch buffers.
pub fn clear_thread_arena() {
    THREAD_ARENA.with(|cell| {
        let mut arena = cell.borrow_mut();
        arena.psi.clear();
        arena.psi.shrink_to_fit();
        arena.lambda.clear();
        arena.lambda.shrink_to_fit();
        arena.mu.clear();
        arena.mu.shrink_to_fit();
        arena.scratch.clear();
        arena.scratch.shrink_to_fit();
    });
}

/// Look up an exact noiseless circuit expectation vector in the global cache.
pub fn cache_get(key: &CacheKey) -> Option<Vec<f64>> {
    let guard = global_cache().lock().ok()?;
    match guard.get(key) {
        Some(v) => {
            CACHE_HITS.fetch_add(1, Ordering::Relaxed);
            Some(v)
        }
        None => {
            CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// Insert an exact noiseless expectation vector into the bounded global cache.
pub fn cache_insert(key: CacheKey, val: Vec<f64>) {
    if let Ok(mut guard) = global_cache().lock() {
        guard.insert(key, val);
    }
}

/// Clear all entries from the exact expectation cache.
pub fn clear_expectation_cache() {
    if let Ok(mut guard) = global_cache().lock() {
        guard.clear();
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

/// Return a snapshot of global memory pool, budget, and cache statistics.
pub fn memory_stats() -> MemoryStats {
    let (cache_entries, cache_capacity) = global_cache()
        .lock()
        .map(|g| (g.len(), g.max_entries))
        .unwrap_or((0, DEFAULT_CACHE_CAPACITY));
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

pub const FNV1A_INIT: u64 = 0xCBF2_9CE4_8422_2325;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scratch_arena_reuses_buffers() {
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
    }

    #[test]
    fn test_memory_budget_rejects_oversized_request() {
        let prev = get_memory_budget_bytes();
        set_memory_budget_bytes(1024);
        let res = check_budget(estimate_state_bytes(12, false));
        set_memory_budget_bytes(prev);
        assert!(res.is_err());
    }

    #[test]
    fn test_exact_cache_fifo_eviction() {
        let mut c = ExactCache::new(2);
        let k1 = CacheKey::new(1, 2, &[0.1], &[0.2]);
        let k2 = CacheKey::new(1, 2, &[0.2], &[0.2]);
        let k3 = CacheKey::new(1, 2, &[0.3], &[0.2]);
        c.insert(k1.clone(), vec![1.0]);
        c.insert(k2.clone(), vec![2.0]);
        assert_eq!(c.get(&k1), Some(vec![1.0]));
        c.insert(k3.clone(), vec![3.0]);
        assert_eq!(c.get(&k1), None);
        assert_eq!(c.get(&k2), Some(vec![2.0]));
        assert_eq!(c.get(&k3), Some(vec![3.0]));
    }
}
