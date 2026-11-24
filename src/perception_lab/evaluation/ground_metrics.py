"""Binary ground metrics on aligned SemanticKITTI point rows."""

import numpy as np


IGNORE_IDS = (0, 1)
GROUND_IDS = {"strict": (40, 44, 60), "expanded": (40, 44, 48, 49, 60, 72)}


def ground_counts(predicted: np.ndarray, semantic_ids: np.ndarray, definition: str) -> dict[str, int]:
    """Count TP, FP, FN and TN after removing ignored rows from both truth and prediction."""
    mask = np.asarray(predicted)
    ids = np.asarray(semantic_ids)
    if mask.dtype != np.bool_ or mask.ndim != 1 or ids.shape != mask.shape:
        raise ValueError("Expected a boolean prediction and aligned 1D semantic IDs.")
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids > 65535):
        raise ValueError("Expected integer semantic IDs decoded from the low 16 bits.")
    if definition not in GROUND_IDS:
        raise ValueError(f"Unknown ground definition {definition!r}")
    valid = ~np.isin(ids, IGNORE_IDS)
    truth = np.isin(ids, GROUND_IDS[definition])
    return dict(tp=int(np.count_nonzero(mask & truth)),
                fp=int(np.count_nonzero(mask & ~truth & valid)),
                fn=int(np.count_nonzero(~mask & truth)),
                tn=int(np.count_nonzero(~mask & ~truth & valid)),
                ignored=int(np.count_nonzero(~valid)))


def ground_scores(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    """Form P/R/IoU from one frame or pooled counts. An empty denominator yields None."""
    return {metric: tp / denominator if denominator else None
            for metric, denominator in (("precision", tp + fp), ("recall", tp + fn),
                                        ("iou", tp + fp + fn))}


def distribution(values) -> dict[str, int | float | None]:
    """Frame-weighted statistics over defined observations, using linear percentiles."""
    valid = [v for v in values if v is not None]
    if not valid:
        return dict(n=0, mean=None, median=None, p95=None)
    if not np.all(np.isfinite(valid)):
        raise ValueError("Undefined metrics must be represented as None.")
    return dict(n=len(valid), mean=float(np.mean(valid)), median=float(np.median(valid)),
                p95=float(np.percentile(valid, 95, method="linear")))
