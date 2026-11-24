"""Stage 0 对照实验：仅在 SVD 降分时，固定其法向再优化平面偏移。"""

import numpy as np

from perception_lab.pointcloud import plane as model


def _coordinates(xyz):
    points = np.asarray(xyz)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or points.dtype.kind not in "fiu":
        raise ValueError("xyz must be a nonempty real array with shape (N, 3).")
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.ascontiguousarray(points, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("xyz must contain finite float64 coordinates.")
    return points


def _threshold(value):
    value = np.asarray(value)
    if value.ndim or value.dtype.kind not in "fiu" or not np.isfinite(value) or value <= 0:
        raise ValueError("distance_threshold must be a positive finite scalar.")
    return float(value)


def _merge_moments(a, sd_a, b, sd_b, weight_b):
    """合并两个点集的均值与总体标准差，避免相近的大平方和相减。"""
    weight_a = 1.0 - weight_b
    factor = np.sqrt(weight_a * weight_b)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = b - a
        finite = np.isfinite(delta)
        mean = np.where(finite, a + weight_b * delta, weight_a * a + weight_b * b)
        between = np.where(finite, factor * delta, factor * b - factor * a)
        sd = np.hypot(np.hypot(np.sqrt(weight_a) * sd_a, np.sqrt(weight_b) * sd_b), between)
    return mean, sd


def _window_moments(values, starts, ends):
    """每个窗口分解为互不重叠的二叉树节点，仅合并该窗口自身的统计量。"""
    left, right = starts.copy(), ends.copy()
    count = np.zeros(left.size, dtype=np.intp)
    mean, sd = np.zeros(left.size), np.zeros(left.size)
    node_mean, node_sd, width = values, np.zeros(len(values)), 1
    while True:
        use_left = (left < right) & (left % 2 == 1)
        use_right = (left + use_left < right) & (right % 2 == 1)
        for chosen, index in ((use_left, left), (use_right, right - 1)):
            if np.any(chosen):
                count[chosen] += width
                mean[chosen], sd[chosen] = _merge_moments(
                    mean[chosen], sd[chosen], node_mean[index[chosen]], node_sd[index[chosen]],
                    width / count[chosen],
                )
        left, right = (left + use_left) // 2, (right - use_right) // 2
        if np.array_equal(left, right):
            return mean, sd
        even = len(node_mean) // 2 * 2
        node_mean, node_sd = _merge_moments(node_mean[:even:2], node_sd[:even:2],
                                           node_mean[1:even:2], node_sd[1:even:2], 0.5)
        width *= 2


def _direct_center(window, low, high):
    """在实际窗口内以中位点为原点计算均值，然后按实际残差复核 RMSE。"""
    anchor = window[len(window) // 2]
    with np.errstate(over="ignore"):
        local = window - anchor
    if not np.isfinite(local).all():
        local, anchor = window, 0.0
    scale = np.max(np.abs(local))
    mean = anchor + (np.mean(local / scale) * scale if scale else 0.0)
    center = np.clip(mean, low, high)
    distance = np.abs(window - center)
    peak = distance.max()
    rmse = peak * np.sqrt(np.mean((distance / peak) ** 2)) if peak else 0.0
    return center, rmse


_SIGN_BIT = np.uint64(1 << 63)


def _float_keys(values):
    """将 float64 映射到与数值大小同序的 uint64，以便二分相邻可表示数。"""
    bits = values.view(np.uint64)
    return np.where(bits & _SIGN_BIT, ~bits, bits ^ _SIGN_BIT)


def _from_keys(keys):
    return np.where(keys & _SIGN_BIT, keys ^ _SIGN_BIT, ~keys).view(np.float64)


def _upper_centers(projections, threshold):
    """逐点求满足 float64(c-s) <= threshold 的最大有限中心 c。"""
    with np.errstate(over="ignore", under="ignore"):
        high = np.minimum(projections + threshold, np.finfo(np.float64).max)
        outside = high - projections > threshold
        high[outside] = np.nextafter(high[outside], -np.inf)
        neighbor = np.nextafter(high, np.inf)
        ambiguous = neighbor - projections <= threshold
        if np.any(ambiguous):
            # 残差舍入到阈值时，可行区间可能跨越许多中心 ULP，尤其在 s≈-τ。
            # s + nextafter(τ,+∞) 的外侧必定不可行；邻居已实际回代确认为可行。
            s = projections[ambiguous]
            lo = _float_keys(neighbor[ambiguous])
            hi = _float_keys(np.nextafter(s + np.nextafter(threshold, np.inf), np.inf))
            while np.any(hi - lo > 1):
                mid = lo + (hi - lo) // 2
                accepts = _from_keys(mid) - s <= threshold
                lo, hi = np.where(accepts, mid, lo), np.where(accepts, hi, mid)
            high[ambiguous] = _from_keys(lo)
    return high


def best_offset_plane(xyz, normal, distance_threshold):
    """返回固定法向下最大闭区间支持的 [a,b,c,d]，同数时选最小内点 RMSE。

    xyz 为非空 (N,3)，normal 为非零 (3,)，输出为单位法向的 float64 (4,)。
    s = xyz @ n。一点支持中心 c = -d 当且仅当 |s-c| <= threshold。
    排序后完整候选窗口可由左端点枚举；每个等长窗口只需拟合一个受限均值。
    时间 O(N log N)，辅助空间 O(N)。
    """
    points = _coordinates(xyz)
    threshold = _threshold(distance_threshold)
    direction = np.asarray(normal)
    if direction.shape != (3,) or direction.dtype.kind not in "fiu" or not np.isfinite(direction).all():
        raise ValueError("normal must be a finite, nonzero real vector of shape (3,).")
    direction = np.ascontiguousarray(direction, dtype=np.float64)
    largest = np.max(np.abs(direction))
    if largest == 0:
        raise ValueError("normal must be nonzero.")
    # SVD 已经返回单位向量，保留它的实际系数，确保正式评分与搜索共用法向。
    scaled = direction / largest
    scaled_length = np.linalg.norm(scaled)
    if largest > 1.01 or abs(largest * scaled_length - 1.0) > 4 * np.finfo(float).eps:
        direction = scaled / scaled_length
    with np.errstate(over="ignore", invalid="ignore"):
        sorted_s = np.sort(points @ direction)
    if not np.isfinite(sorted_s).all():
        raise FloatingPointError("The signed projections exceed finite float64 range.")

    # 低端由符号对称性得到。搜索和正式评分都使用 float64 的闭区间残差。
    low = -_upper_centers(-sorted_s, threshold)
    high = _upper_centers(sorted_s, threshold)
    stops = np.searchsorted(low, high, side="right")
    counts = stops - np.arange(len(sorted_s))
    k = counts.max()
    starts = np.flatnonzero(counts == k)
    ends = stops[starts]
    if k == 1:
        return np.append(direction, -sorted_s[0])
    if len(starts) <= len(sorted_s).bit_length():
        candidates = (_direct_center(sorted_s[i:j], low[j - 1], high[i])
                      for i, j in zip(starts, ends, strict=True))
        center, _ = min(candidates, key=lambda candidate: candidate[1])
    else:
        means, sd = _window_moments(sorted_s, starts, ends)
        centers = np.clip(means, low[ends - 1], high[starts])
        rmse = np.hypot(sd, means - centers)
        center = centers[np.argmin(rmse)]
    return np.append(direction, -center)


def fit_plane_offset_experiment(xyz, *, distance_threshold, max_iterations=100, seed=0):
    """返回平面、原行布尔掩码和事件计数；抽样和评分与正式 RANSAC 一致。"""
    points = _coordinates(xyz)
    threshold = _threshold(distance_threshold)
    if len(points) < 3:
        raise ValueError("At least three points are required.")
    for name, value, minimum in (("max_iterations", max_iterations, 1), ("seed", seed, 0)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    stats = dict(raw_records=0, svd_attempts=0, svd_accepted=0, svd_rejected=0,
                 svd_equal=0, svd_unavailable=0, offset_attempts=0, offset_accepted=0,
                 offset_rejected=0, offset_unavailable=0)
    rng = np.random.default_rng(seed)
    raw_best = best_score = (0, -np.inf)
    best_plane = best_mask = None
    for _ in range(max_iterations):
        plane = model._sample_plane(points[rng.choice(len(points), size=3, replace=False)])
        if plane is None:
            continue
        score, mask = model._consensus(points, plane, threshold, minimum_count=raw_best[0])
        if score[0] < 3 or score <= raw_best:
            continue
        raw_best = score
        stats["raw_records"] += 1
        for _ in range(model._MAX_LOCAL_ROUNDS):
            stats["svd_attempts"] += 1
            refined = model._least_squares_plane(points[mask])
            if refined is None:
                stats["svd_unavailable"] += 1
                break
            proposed, next_mask = model._consensus(points, refined, threshold, minimum_count=score[0])
            if proposed > score:
                stats["svd_accepted"] += 1
            else:
                stats["svd_rejected"] += 1
                if proposed == score:
                    stats["svd_equal"] += 1
                    break
                stats["offset_attempts"] += 1
                try:
                    refined = best_offset_plane(points, refined[:3], threshold)
                except FloatingPointError:
                    stats["offset_unavailable"] += 1
                    break
                proposed, next_mask = model._consensus(points, refined, threshold, minimum_count=score[0])
                if proposed <= score:
                    stats["offset_rejected"] += 1
                    break
                stats["offset_accepted"] += 1
            unchanged = np.array_equal(mask, next_mask)
            plane, mask, score = refined, next_mask, proposed
            if unchanged:
                break
        if score > best_score:
            best_score, best_plane, best_mask = score, plane, mask
    if best_plane is None:
        raise ValueError("No stable plane found within the sampling budget.")
    if best_plane[np.argmax(np.abs(best_plane[:3]))] < 0:
        best_plane = -best_plane
    return best_plane, best_mask, stats
