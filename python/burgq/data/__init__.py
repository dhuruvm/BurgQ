"""Deterministic benchmark and long-context datasets for BURG Q (with pure-NumPy fallbacks)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from sklearn.datasets import load_iris as _sk_load_iris
    from sklearn.datasets import make_moons as _sk_make_moons
    from sklearn.model_selection import train_test_split as _sk_split
    from sklearn.preprocessing import StandardScaler as _sk_scaler

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


def _stratified_split(
    X: np.ndarray, y: np.ndarray, test_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not (0.0 < float(test_size) < 1.0):
        raise ValueError(f"test_size must be strictly in (0, 1), got {test_size}")
    if len(X) < 2:
        raise ValueError(f"Cannot split dataset with fewer than 2 samples (got {len(X)})")
    if _HAS_SKLEARN:
        return _sk_split(X, y, test_size=test_size, random_state=seed, stratify=y)
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        n_test = min(max(0, len(idx) - 1), max(1, int(round(len(idx) * test_size))))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _standardize(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if _HAS_SKLEARN:
        sc = _sk_scaler()
        return sc.fit_transform(X_train), sc.transform(X_test)
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std


def make_quantum_moons(
    n_samples: int = 300,
    noise: float = 0.15,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Generate two-moons binary classification features scaled cleanly into [-pi, pi]."""
    if n_samples < 4:
        raise ValueError(f"n_samples must be >= 4, got {n_samples}")
    if _HAS_SKLEARN:
        X, y = _sk_make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    else:
        rng = np.random.default_rng(seed)
        n0 = n_samples // 2
        n1 = n_samples - n0
        t0 = np.linspace(0, math.pi, n0)
        t1 = np.linspace(0, math.pi, n1)
        X0 = np.column_stack([np.cos(t0), np.sin(t0)])
        X1 = np.column_stack([1.0 - np.cos(t1), 1.0 - np.sin(t1) - 0.5])
        X = np.vstack([X0, X1]) + rng.normal(0.0, noise, size=(n_samples, 2))
        y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])

    X_train, X_test, y_train, y_test = _stratified_split(X, y, test_size=test_size, seed=seed)
    X_train, X_test = _standardize(X_train, X_test)
    X_train = np.clip(X_train * (math.pi / 2.5), -math.pi, math.pi).astype(np.float32)
    X_test = np.clip(X_test * (math.pi / 2.5), -math.pi, math.pi).astype(np.float32)
    return (X_train, y_train.astype(np.int64)), (X_test, y_test.astype(np.int64))


def make_parity_dataset(
    n_bits: int = 4,
    n_samples: int = 256,
    noise: float = 0.08,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Generate continuous noisy n-bit XOR parity dataset where entanglement is advantageous."""
    if n_bits < 1:
        raise ValueError(f"n_bits must be >= 1, got {n_bits}")
    if n_samples < 4:
        raise ValueError(f"n_samples must be >= 4, got {n_samples}")
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(n_samples, n_bits))
    y = (np.sum(bits, axis=1) % 2).astype(np.int64)
    X = ((bits * 2.0 - 1.0) * (math.pi / 2.0) + rng.normal(0.0, noise * math.pi, size=bits.shape)).astype(np.float32)
    X_train, X_test, y_train, y_test = _stratified_split(X, y, test_size=test_size, seed=seed)
    return (X_train, y_train), (X_test, y_test)


def load_iris_dataset(
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load standardized 4-feature, 3-class Iris dataset scaled into angle range [-pi, pi]."""
    if not _HAS_SKLEARN:
        raise ImportError(
            "load_iris_dataset requires scikit-learn. Install with: pip install 'burgq[ml]'"
        )
    data = _sk_load_iris()
    X_train, X_test, y_train, y_test = _stratified_split(
        data.data, data.target, test_size=test_size, seed=seed
    )
    X_train, X_test = _standardize(X_train, X_test)
    X_train = np.clip(X_train * (math.pi / 2.5), -math.pi, math.pi).astype(np.float32)
    X_test = np.clip(X_test * (math.pi / 2.5), -math.pi, math.pi).astype(np.float32)
    return (X_train, y_train.astype(np.int64)), (X_test, y_test.astype(np.int64))


def make_symbolic_sequence_dataset(
    n_samples: int = 480,
    seq_len: int = 8,
    vocab_size: int = 12,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Generate a structured order-sensitive sequence classification task for Transformer ablations."""
    if n_samples < 4:
        raise ValueError(f"n_samples must be >= 4, got {n_samples}")
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
    rng = np.random.default_rng(seed)
    X = rng.integers(0, vocab_size, size=(n_samples, seq_len), dtype=np.int64)
    half = seq_len // 2
    high_first = np.sum(X[:, :half] >= vocab_size // 2, axis=1)
    high_second = np.sum(X[:, half:] >= vocab_size // 2, axis=1)
    order_signal = (high_first > high_second).astype(np.int64)
    edge_parity = ((X[:, 0] + X[:, -1]) % 2 == 0).astype(np.int64)
    y = (order_signal ^ edge_parity).astype(np.int64)
    X_train, X_test, y_train, y_test = _stratified_split(X, y, test_size=test_size, seed=seed)
    return (X_train, y_train), (X_test, y_test)


def make_long_context_recall_dataset(
    n_samples: int = 320,
    seq_len: int = 128,
    vocab_size: int = 16,
    signal_tokens: int = 4,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Long-horizon needle-in-haystack classification dataset testing cross-segment memory.

    The label depends ONLY on the earliest `signal_tokens` positions (0..signal_tokens),
    followed by random distractor tokens and a final query marker at `seq_len - 1`.
    Any model whose receptive field covers only the last window W < seq_len - signal_tokens
    gets ~50% random chance; a model with working long-term memory recovers the signal cleanly.
    """
    if n_samples < 4:
        raise ValueError(f"n_samples must be >= 4, got {n_samples}")
    if vocab_size < 3:
        raise ValueError(f"vocab_size must be >= 3 (2 cue symbols + query marker), got {vocab_size}")
    if signal_tokens < 1:
        raise ValueError(f"signal_tokens must be >= 1, got {signal_tokens}")
    if seq_len <= signal_tokens + 1:
        raise ValueError(f"seq_len ({seq_len}) must exceed signal_tokens + 1 ({signal_tokens + 1})")
    rng = np.random.default_rng(seed)
    filler_vocab = max(2, vocab_size - 1)
    X = rng.integers(0, filler_vocab, size=(n_samples, seq_len), dtype=np.int64)
    # Encode clean binary label in early trigger tokens using a robust high/low majority cue
    half = filler_vocab // 2
    y = rng.integers(0, 2, size=(n_samples,), dtype=np.int64)
    for i in range(n_samples):
        if y[i] == 1:
            X[i, :signal_tokens] = rng.integers(half, filler_vocab, size=signal_tokens)
        else:
            X[i, :signal_tokens] = rng.integers(0, half, size=signal_tokens)
    X[:, -1] = vocab_size - 1  # Query marker token
    X_train, X_test, y_train, y_test = _stratified_split(X, y, test_size=test_size, seed=seed)
    return (X_train, y_train), (X_test, y_test)


def to_dataloader(
    data: DataLoader | tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor],
    batch_size: int = 32,
    shuffle: bool = True,
    seed: int = 42,
) -> DataLoader:
    """Wrap numpy/tensor `(X, y)` pairs into a deterministically shuffled PyTorch DataLoader."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if isinstance(data, DataLoader):
        return data
    X, y = data
    X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(X)
    y_t = y if isinstance(y, torch.Tensor) else torch.as_tensor(y)
    ds = TensorDataset(X_t, y_t)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


def make_associative_recall_dataset(
    n_samples: int = 320,
    seq_len: int = 512,
    vocab_size: int = 32,
    num_pairs: int = 4,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """True multi-key associative recall dataset across long contexts (default T=512).

    Each sample stores `num_pairs` distinct `(key, value)` bindings at early positions,
    followed by random distractor tokens and a final query key token at `seq_len - 1`.
    The label is the `value` associated with the queried `key`, which CANNOT be solved
    by a scalar salience average or a local window.
    """
    min_len = num_pairs * 2 + 2
    if seq_len < min_len:
        raise ValueError(f"seq_len ({seq_len}) must be >= {min_len}")
    if vocab_size < num_pairs * 2 + 4:
        raise ValueError(f"vocab_size ({vocab_size}) too small for {num_pairs} distinct key/value pairs")

    rng = np.random.default_rng(seed)
    n_keys = vocab_size // 2
    n_vals = 4  # balanced 4-class value targets (clearly above 0.25 random chance)
    val_offset = n_keys
    distractor_lo = n_keys + n_vals
    distractor_hi = max(distractor_lo + 1, vocab_size)

    X = rng.integers(distractor_lo, distractor_hi, size=(n_samples, seq_len), dtype=np.int64)
    y = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        keys = rng.choice(n_keys, size=num_pairs, replace=False)
        vals = rng.integers(0, n_vals, size=num_pairs)
        for p in range(num_pairs):
            X[i, p * 2] = int(keys[p])
            X[i, p * 2 + 1] = int(val_offset + vals[p])
        q_idx = int(rng.integers(0, num_pairs))
        X[i, -1] = int(keys[q_idx])
        y[i] = int(vals[q_idx])

    X_train, X_test, y_train, y_test = _stratified_split(X, y, test_size=test_size, seed=seed)
    return (X_train, y_train), (X_test, y_test)


__all__ = [
    "load_iris_dataset",
    "make_associative_recall_dataset",
    "make_long_context_recall_dataset",
    "make_parity_dataset",
    "make_quantum_moons",
    "make_symbolic_sequence_dataset",
    "to_dataloader",
]
