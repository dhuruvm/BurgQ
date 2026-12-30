use burgq_core::BurgQCoreError;
use rayon::prelude::*;

/// Execute a slice of indexed jobs in parallel using Rayon's global thread pool,
/// preserving deterministic result ordering matching input indices.
pub fn map_parallel<T, R, F>(items: &[T], func: F) -> Result<Vec<R>, BurgQCoreError>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> Result<R, BurgQCoreError> + Sync + Send,
{
    items
        .par_iter()
        .enumerate()
        .map(|(idx, item)| func(idx, item))
        .collect()
}

/// Execute `count` indexed tasks in parallel, collecting ordered results.
pub fn map_range_parallel<R, F>(count: usize, func: F) -> Result<Vec<R>, BurgQCoreError>
where
    R: Send,
    F: Fn(usize) -> Result<R, BurgQCoreError> + Sync + Send,
{
    (0..count).into_par_iter().map(func).collect()
}

/// Return current Rayon worker thread count.
pub fn worker_count() -> usize {
    rayon::current_num_threads()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parallel_order_preserved() {
        let items: Vec<usize> = (0..64).collect();
        let res = map_parallel(&items, |i, &v| Ok(i * 10 + v)).unwrap();
        for (i, &val) in res.iter().enumerate() {
            assert_eq!(val, i * 11);
        }
    }
}
