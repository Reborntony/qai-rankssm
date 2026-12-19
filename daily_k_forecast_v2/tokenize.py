"""Training-only quantile binning for continuous candle features."""
import numpy as np

COARSE_SIZE = 8
FINE_SIZE = 32


def fit_edges(values: np.ndarray) -> np.ndarray:
    return np.nanquantile(values, np.arange(1, FINE_SIZE) / FINE_SIZE, axis=0).T.astype(np.float32)


def encode_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    result = np.empty(values.shape, dtype=np.uint8)
    for index, boundaries in enumerate(edges):
        field = values[..., index]
        result[..., index] = np.where(np.isfinite(field), np.searchsorted(boundaries, field), FINE_SIZE)
    return result
