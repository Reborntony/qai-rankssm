"""Evaluate close direction, close error, OHLC error and marginal target intervals."""
import numpy as np


def ohlc_components(values: np.ndarray) -> np.ndarray:
    """Log OHLC relative to the forecast origin close. Last axis is target."""
    opened, upper, lower, closed = (values[..., j] for j in range(4))
    return np.stack((opened, np.maximum(opened, closed) + upper,
                     np.minimum(opened, closed) - lower, closed), axis=-1)


def evaluate(y: np.ndarray, median: np.ndarray, prob: np.ndarray,
             quantile: np.ndarray | None = None) -> list[dict]:
    rows = []
    actual_close = np.expm1(y[..., 3]) * 100
    predicted_close = np.expm1(median[..., 3]) * 100
    ohlc_error = np.abs(np.expm1(ohlc_components(y)) - np.expm1(ohlc_components(median))) * 100
    for h in range(y.shape[1]):
        up = actual_close[:, h] > 0
        down = actual_close[:, h] < 0
        nonflat = up | down
        up_hat = prob[:, h] >= 0.5
        error = predicted_close[:, h] - actual_close[:, h]
        report = {
            "horizon": h + 1, "n": len(y), "nonflat_n": int(nonflat.sum()),
            "up_rate_nonflat": float(up[nonflat].mean()),
            "direction_accuracy": float((up_hat[nonflat] == up[nonflat]).mean()),
            "balanced_accuracy": float((up_hat[up].mean() + (~up_hat[down]).mean()) / 2),
            "brier": float(np.mean((prob[nonflat, h] - up[nonflat]) ** 2)),
            "close_mae_pp": float(np.abs(error).mean()),
            "close_rmse_pp": float(np.sqrt(np.mean(error ** 2))),
            "ohlc_mae_pp": float(ohlc_error[:, h].mean()),
        }
        if quantile is not None:
            q10, q90 = quantile[:, h, 3, 0], quantile[:, h, 3, 2]
            report["close_interval_80_coverage"] = float(((y[:, h, 3] >= q10) & (y[:, h, 3] <= q90)).mean())
            report["close_interval_80_width_pp"] = float((np.expm1(q90) - np.expm1(q10)).mean() * 100)
        rows.append(report)
    return rows


def paired_daily_blocks(dates: np.ndarray, loss_delta: np.ndarray, seed: int = 7, block: int = 5) -> list[float]:
    days = np.unique(dates)
    means = np.asarray([loss_delta[dates == day].mean() for day in days])
    rng = np.random.default_rng(seed)
    block = min(block, len(days))
    starts = rng.integers(0, len(days) - block + 1, size=(2000, int(np.ceil(len(days) / block))))
    draws = (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :len(days)]
    return np.quantile(means[draws].mean(1), [0.025, 0.975]).tolist()
