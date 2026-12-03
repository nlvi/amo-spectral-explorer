from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import floor, isfinite, log, pi
from typing import Iterable, Sequence

import numpy as np

try:
    from scipy.linalg import eigvalsh as scipy_eigvalsh
except Exception:  # pragma: no cover - scipy is optional at import time.
    scipy_eigvalsh = None


PQ = tuple[int, int]
Interval = tuple[float, float]


@dataclass(frozen=True)
class ContainmentResult:
    contained: bool
    num_escapes: int
    max_escape_distance: float
    worst_energy: float | None
    escaping_points: np.ndarray
    sample0: np.ndarray
    sample1: np.ndarray
    sample2: np.ndarray
    intervals: list[Interval]
    merge_gap: float
    pad: float
    grids: dict[str, int]
    backend: str = "brute force"


@dataclass(frozen=True)
class IntervalContainmentResult:
    contained: bool
    num_escape_intervals: int
    max_escape_width: float
    worst_escape_interval: Interval | None
    spectrum0: list[Interval]
    spectrum1: list[Interval]
    spectrum2: list[Interval]
    cover_intervals: list[Interval]
    union12_intervals: list[Interval]
    escape_intervals: list[Interval]
    pad: float
    grids: dict[str, int]
    backend: str = "Chambers intervals"


def continued_fraction_convergents_from_real(alpha: float, n_terms: int) -> list[PQ]:
    """Return convergents p/q for alpha."""
    if n_terms <= 0:
        return []
    if not isfinite(alpha):
        raise ValueError("alpha must be finite")

    x = float(alpha)
    terms: list[int] = []
    for _ in range(n_terms):
        a = floor(x)
        terms.append(int(a))
        frac = x - a
        if abs(frac) < 1e-15:
            break
        x = 1.0 / frac
    return continued_fraction_convergents_from_list(terms)


def continued_fraction_convergents_from_fraction(alpha: Fraction, n_terms: int) -> list[PQ]:
    """Return convergents p/q for an exact rational alpha."""
    if n_terms <= 0:
        return []

    x = Fraction(alpha)
    terms: list[int] = []
    for _ in range(n_terms):
        a = x.numerator // x.denominator
        terms.append(int(a))
        frac = x - a
        if frac == 0:
            break
        x = 1 / frac
    return continued_fraction_convergents_from_list(terms)


def continued_fraction_convergents_from_list(cf_list: Sequence[int]) -> list[PQ]:
    """Return convergents for a finite continued fraction [a0; a1, ...]."""
    if not cf_list:
        return []

    p_minus2, p_minus1 = 0, 1
    q_minus2, q_minus1 = 1, 0
    convergents: list[PQ] = []

    for i, a in enumerate(cf_list):
        if i > 0 and a <= 0:
            raise ValueError("continued-fraction terms after a0 must be positive")
        p = int(a) * p_minus1 + p_minus2
        q = int(a) * q_minus1 + q_minus2
        convergents.append((p, q))
        p_minus2, p_minus1 = p_minus1, p
        q_minus2, q_minus1 = q_minus1, q

    return convergents


def amo_floquet_matrix(p: int, q: int, theta: float, k: float, lam: float) -> np.ndarray:
    """Build the q by q almost Mathieu Floquet matrix for rational p/q."""
    if q <= 0:
        raise ValueError("q must be positive")

    n = np.arange(q, dtype=float)
    diag = 2.0 * lam * np.cos(2.0 * pi * (n * p / q + theta))
    h = np.diag(diag.astype(complex))

    if q == 1:
        h[0, 0] += np.exp(1j * k) + np.exp(-1j * k)
        return h

    idx = np.arange(q - 1)
    h[idx, idx + 1] = 1.0
    h[idx + 1, idx] = 1.0
    # At q=2 the wraparound hops and the interior hops share matrix entries.
    h[q - 1, 0] += np.exp(1j * k)
    h[0, q - 1] += np.exp(-1j * k)
    return h


def sampled_phase_union_spectrum(
    p: int,
    q: int,
    lam: float,
    n_theta: int,
    n_k: int,
) -> np.ndarray:
    """Sample the phase-union rational spectrum by diagonalizing Floquet matrices."""
    if n_theta <= 0 or n_k <= 0:
        raise ValueError("n_theta and n_k must be positive")
    if q <= 0:
        raise ValueError("q must be positive")

    eig = scipy_eigvalsh if scipy_eigvalsh is not None else np.linalg.eigvalsh
    theta_grid = np.linspace(0.0, 1.0, n_theta, endpoint=False)
    k_grid = np.linspace(0.0, 2.0 * pi, n_k, endpoint=False)
    values = np.empty(n_theta * n_k * q, dtype=float)
    offset = 0

    for theta in theta_grid:
        for k in k_grid:
            vals = eig(amo_floquet_matrix(p, q, float(theta), float(k), lam))
            values[offset : offset + q] = np.real(vals)
            offset += q

    values.sort()
    return values


def chambers_discriminant_values(
    p: int,
    q: int,
    lam: float,
    energies: Sequence[float],
) -> np.ndarray:
    """Evaluate the theta-independent Chambers polynomial on an energy grid.

    The transfer discriminant satisfies
        Delta_theta(E) = P_{p/q}(E) - 2 lam^q cos(2 pi q theta).
    Thus, with theta=0, P_{p/q}(E) = Delta_0(E) + 2 lam^q.
    """
    if q <= 0:
        raise ValueError("q must be positive")
    if lam < 0:
        raise ValueError("lambda must be nonnegative")

    e = np.asarray(energies, dtype=float)
    a = np.ones_like(e)
    b = np.zeros_like(e)
    c = np.zeros_like(e)
    d = np.ones_like(e)
    n = np.arange(q, dtype=float)
    potential = 2.0 * lam * np.cos(2.0 * pi * (n * (p % q) / q))

    for v in potential:
        x = e - v
        old_a = a
        old_b = b
        a = x * a - c
        b = x * b - d
        c = old_a
        d = old_b

    return a + d + 2.0 * lambda_power(lam, q)


def chambers_signed_values_clipped(
    p: int,
    q: int,
    lam: float,
    energies: Sequence[float],
    clip: float = 1e12,
) -> np.ndarray:
    """Evaluate P_{p/q}(E), clipping huge values but preserving sign."""
    e = np.asarray(energies, dtype=float)
    a = np.ones_like(e)
    b = np.zeros_like(e)
    c = np.zeros_like(e)
    d = np.ones_like(e)
    log_scale = np.zeros_like(e)
    n = np.arange(q, dtype=float)
    potential = 2.0 * lam * np.cos(2.0 * pi * (n * (p % q) / q))

    for v in potential:
        x = e - v
        old_a = a
        old_b = b
        a = x * a - c
        b = x * b - d
        c = old_a
        d = old_b

        scale = np.maximum.reduce([np.abs(a), np.abs(b), np.abs(c), np.abs(d)])
        mask = scale > 1e80
        if np.any(mask):
            factor = scale[mask]
            a[mask] /= factor
            b[mask] /= factor
            c[mask] /= factor
            d[mask] /= factor
            log_scale[mask] += np.log(factor)

    trace_scaled = a + d
    correction = 2.0 * lambda_power(lam, q)
    abs_trace_scaled = np.abs(trace_scaled)
    log_abs_trace = np.full_like(e, -np.inf)
    nonzero = abs_trace_scaled > 0
    log_abs_trace[nonzero] = np.log(abs_trace_scaled[nonzero]) + log_scale[nonzero]
    huge = log_abs_trace > log(clip)

    values = np.empty_like(e)
    values[huge] = np.sign(trace_scaled[huge]) * clip
    normal = ~huge
    if np.any(normal):
        values[normal] = trace_scaled[normal] * np.exp(log_scale[normal]) + correction
    return values


def lambda_power(lam: float, q: int) -> float:
    if lam == 0:
        return 0.0
    exponent = q * log(lam)
    if exponent > log(1e250):
        raise OverflowError("lambda^q is too large for stable Chambers evaluation")
    return float(np.exp(exponent))


def chambers_phase_union_intervals(
    p: int,
    q: int,
    lam: float,
    n_energy: int,
    refine_steps: int = 48,
) -> list[Interval]:
    """Approximate the phase-union spectrum using Chambers formula.

    Phase union is approximated as
        {E : |P_{p/q}(E)| <= 2(1 + lam^q)}.
    """
    if n_energy < 2:
        raise ValueError("n_energy must be at least 2")

    lam_q = lambda_power(lam, q)
    bound = 2.0 * (1.0 + lam_q)
    radius = 2.0 + 2.0 * lam + 1e-9
    grid = np.linspace(-radius, radius, int(n_energy))
    values = chambers_excess_values(p, q, lam, grid, bound)
    inside = values <= 0.0

    intervals: list[Interval] = []
    start: float | None = float(grid[0]) if inside[0] else None

    for i in range(len(grid) - 1):
        left_inside = inside[i]
        right_inside = inside[i + 1]
        if left_inside == right_inside:
            continue

        root = _bisect_chambers_boundary(p, q, lam, float(grid[i]), float(grid[i + 1]), bound, refine_steps)
        if not left_inside and right_inside:
            start = root
        elif left_inside and not right_inside and start is not None:
            intervals.append((start, root))
            start = None

    if start is not None:
        intervals.append((start, float(grid[-1])))

    return merge_intervals(intervals)


def _bisect_chambers_boundary(
    p: int,
    q: int,
    lam: float,
    left: float,
    right: float,
    bound: float,
    refine_steps: int,
) -> float:
    def value(x: float) -> float:
        return float(chambers_excess_values(p, q, lam, [x], bound)[0])

    f_left = value(left)
    for _ in range(refine_steps):
        mid = 0.5 * (left + right)
        f_mid = value(mid)
        if (f_left <= 0.0) == (f_mid <= 0.0):
            left = mid
            f_left = f_mid
        else:
            right = mid
    return 0.5 * (left + right)


def chambers_excess_values(
    p: int,
    q: int,
    lam: float,
    energies: Sequence[float],
    bound: float,
) -> np.ndarray:
    """Return a stable sign proxy for |P_{p/q}(E)| - bound.

    Large q transfer products overflow quickly away from the spectrum. This
    routine rescales each energy independently and returns a positive value as
    soon as the magnitude is certainly far above the Chambers threshold.
    """
    e = np.asarray(energies, dtype=float)
    a = np.ones_like(e)
    b = np.zeros_like(e)
    c = np.zeros_like(e)
    d = np.ones_like(e)
    log_scale = np.zeros_like(e)
    n = np.arange(q, dtype=float)
    potential = 2.0 * lam * np.cos(2.0 * pi * (n * (p % q) / q))

    for v in potential:
        x = e - v
        old_a = a
        old_b = b
        a = x * a - c
        b = x * b - d
        c = old_a
        d = old_b

        scale = np.maximum.reduce([np.abs(a), np.abs(b), np.abs(c), np.abs(d)])
        mask = scale > 1e80
        if np.any(mask):
            factor = scale[mask]
            a[mask] /= factor
            b[mask] /= factor
            c[mask] /= factor
            d[mask] /= factor
            log_scale[mask] += np.log(factor)

    trace_scaled = a + d
    correction = 2.0 * lambda_power(lam, q)
    log_bound = log(max(bound, 1e-300))
    abs_trace_scaled = np.abs(trace_scaled)

    excess = np.empty_like(e)
    zero_trace = abs_trace_scaled == 0.0
    log_abs_trace = np.full_like(e, -np.inf)
    log_abs_trace[~zero_trace] = np.log(abs_trace_scaled[~zero_trace]) + log_scale[~zero_trace]
    huge = log_abs_trace > log_bound + 8.0
    excess[huge] = 1.0

    normal = ~huge
    if np.any(normal):
        actual_trace = trace_scaled[normal] * np.exp(log_scale[normal])
        excess[normal] = np.abs(actual_trace + correction) - bound

    return excess


def intervals_to_sample(intervals: Sequence[Interval], target_points: int) -> np.ndarray:
    if not intervals:
        return np.array([], dtype=float)

    widths = np.array([max(0.0, end - start) for start, end in intervals], dtype=float)
    total_width = float(widths.sum())
    points: list[np.ndarray] = []
    remaining = max(len(intervals) * 2, int(target_points))

    for idx, (start, end) in enumerate(intervals):
        if total_width > 0:
            count = max(2, int(round(remaining * widths[idx] / total_width)))
        else:
            count = 2
        points.append(np.linspace(start, end, count))

    return np.unique(np.concatenate(points))


def sampled_phase_union_spectrum_chambers(
    p: int,
    q: int,
    lam: float,
    n_energy: int,
    target_points: int | None = None,
) -> np.ndarray:
    lam_q = lambda_power(lam, q)
    bound = 2.0 * (1.0 + lam_q)
    radius = 2.0 + 2.0 * lam + 1e-9
    grid_size = max(int(n_energy), min(12 * q + 1, 30000), 401)
    grid = np.linspace(-radius, radius, grid_size)
    desired = target_points or n_energy
    levels = max(5, min(31, int(desired) // max(q, 1) + 1))
    t_values = np.linspace(-bound, bound, levels)
    roots: list[float] = []

    for t in t_values:
        values = chambers_signed_values_clipped(p, q, lam, grid, clip=max(1e8, 100.0 * bound)) - t
        for i in range(grid.size - 1):
            left = float(values[i])
            right = float(values[i + 1])
            if left == 0.0:
                roots.append(float(grid[i]))
                continue
            if left * right > 0.0:
                continue
            denom = left - right
            if denom == 0.0:
                roots.append(float(0.5 * (grid[i] + grid[i + 1])))
            else:
                weight = left / denom
                roots.append(float(grid[i] + weight * (grid[i + 1] - grid[i])))

    if not roots:
        return np.array([], dtype=float)
    return np.unique(np.asarray(roots, dtype=float))


def _bisect_chambers_level(
    p: int,
    q: int,
    lam: float,
    left: float,
    right: float,
    target: float,
    refine_steps: int = 42,
) -> float:
    def value(x: float) -> float:
        return float(chambers_signed_values_clipped(p, q, lam, [x], clip=max(1e8, abs(target) * 100.0))[0] - target)

    f_left = value(left)
    for _ in range(refine_steps):
        mid = 0.5 * (left + right)
        f_mid = value(mid)
        if f_mid == 0.0:
            return mid
        if (f_left <= 0.0) == (f_mid <= 0.0):
            left = mid
            f_left = f_mid
        else:
            right = mid
    return 0.5 * (left + right)


def auto_merge_gap(sample: Sequence[float]) -> float:
    arr = np.sort(np.asarray(sample, dtype=float))
    if arr.size < 2:
        return 0.0
    gaps = np.diff(arr)
    positive = gaps[gaps > 1e-13]
    if positive.size == 0:
        return 1e-8
    return float(max(np.quantile(positive, 0.90) * 2.0, np.median(positive) * 6.0, 1e-8))


def auto_pad(sample: Sequence[float], merge_gap: float) -> float:
    arr = np.sort(np.asarray(sample, dtype=float))
    if arr.size < 2:
        return max(merge_gap * 0.1, 1e-8)
    gaps = np.diff(arr)
    positive = gaps[gaps > 1e-13]
    if positive.size == 0:
        return max(merge_gap * 0.1, 1e-8)
    return float(max(np.quantile(positive, 0.75), merge_gap * 0.05, 1e-8))


def sample_to_intervals(sample: Sequence[float], merge_gap: float) -> list[Interval]:
    arr = np.sort(np.asarray(sample, dtype=float))
    if arr.size == 0:
        return []

    intervals: list[Interval] = []
    start = prev = float(arr[0])
    for value in arr[1:]:
        x = float(value)
        if x - prev <= merge_gap:
            prev = x
        else:
            intervals.append((start, prev))
            start = prev = x
    intervals.append((start, prev))
    return intervals


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    sorted_intervals = sorted((float(a), float(b)) for a, b in intervals)
    if not sorted_intervals:
        return []

    merged = [sorted_intervals[0]]
    for start, end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def pad_intervals(intervals: Iterable[Interval], pad: float) -> list[Interval]:
    amount = max(0.0, float(pad))
    return merge_intervals((start - amount, end + amount) for start, end in intervals)


def subtract_intervals(intervals: Iterable[Interval], cover: Iterable[Interval]) -> list[Interval]:
    remaining = merge_intervals(intervals)
    covering = merge_intervals(cover)
    if not remaining or not covering:
        return remaining

    escapes: list[Interval] = []
    cover_idx = 0
    for start, end in remaining:
        cursor = start
        while cover_idx < len(covering) and covering[cover_idx][1] < cursor:
            cover_idx += 1

        scan_idx = cover_idx
        while scan_idx < len(covering) and covering[scan_idx][0] <= end:
            cover_start, cover_end = covering[scan_idx]
            if cover_start > cursor:
                escapes.append((cursor, min(end, cover_start)))
            cursor = max(cursor, cover_end)
            if cursor >= end:
                break
            scan_idx += 1

        if cursor < end:
            escapes.append((cursor, end))

    return [(start, end) for start, end in escapes if end > start]


def point_in_intervals(x: float, intervals: Sequence[Interval], pad: float) -> bool:
    return distance_to_intervals(x, intervals) <= pad


def distance_to_intervals(x: float, intervals: Sequence[Interval]) -> float:
    if not intervals:
        return float("inf")

    lo, hi = 0, len(intervals) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        start, end = intervals[mid]
        if start <= x <= end:
            return 0.0
        if x < start:
            hi = mid - 1
        else:
            lo = mid + 1

    candidates: list[float] = []
    if lo < len(intervals):
        candidates.append(abs(intervals[lo][0] - x))
    if hi >= 0:
        candidates.append(abs(x - intervals[hi][1]))
    return float(min(candidates)) if candidates else float("inf")


def test_containment(
    pq0: PQ,
    pq1: PQ,
    pq2: PQ,
    lam: float,
    n_theta: int,
    n_k: int,
    merge_gap: float | None,
    pad: float | None,
) -> ContainmentResult:
    sample0 = sampled_phase_union_spectrum(*pq0, lam, n_theta, n_k)
    sample1 = sampled_phase_union_spectrum(*pq1, lam, n_theta, n_k)
    sample2 = sampled_phase_union_spectrum(*pq2, lam, n_theta, n_k)
    return test_containment_from_samples(
        pq0,
        pq1,
        pq2,
        sample0,
        sample1,
        sample2,
        merge_gap,
        pad,
        {"n_theta": int(n_theta), "n_k": int(n_k)},
    )


def test_containment_from_samples(
    pq0: PQ,
    pq1: PQ,
    pq2: PQ,
    sample0: Sequence[float],
    sample1: Sequence[float],
    sample2: Sequence[float],
    merge_gap: float | None,
    pad: float | None,
    grids: dict[str, int],
    backend: str = "brute force",
) -> ContainmentResult:
    sample0 = np.sort(np.asarray(sample0, dtype=float))
    sample1 = np.sort(np.asarray(sample1, dtype=float))
    sample2 = np.sort(np.asarray(sample2, dtype=float))
    union_sample = np.sort(np.concatenate([sample0, sample1]))

    gap_used = auto_merge_gap(union_sample) if merge_gap is None else float(merge_gap)
    pad_used = auto_pad(union_sample, gap_used) if pad is None else float(pad)

    intervals = merge_intervals(sample_to_intervals(union_sample, gap_used))
    distances = np.array([distance_to_intervals(float(x), intervals) for x in sample2])
    escape_mask = distances > pad_used
    escaping_points = sample2[escape_mask]

    if escaping_points.size:
        escape_distances = distances[escape_mask] - pad_used
        worst_index = int(np.argmax(escape_distances))
        max_escape_distance = float(escape_distances[worst_index])
        worst_energy = float(escaping_points[worst_index])
    else:
        max_escape_distance = 0.0
        worst_energy = None

    return ContainmentResult(
        contained=not bool(escaping_points.size),
        num_escapes=int(escaping_points.size),
        max_escape_distance=max_escape_distance,
        worst_energy=worst_energy,
        escaping_points=escaping_points,
        sample0=sample0,
        sample1=sample1,
        sample2=sample2,
        intervals=intervals,
        merge_gap=gap_used,
        pad=pad_used,
        grids={"n_theta": int(grids["n_theta"]), "n_k": int(grids["n_k"])},
        backend=backend,
    )


def test_containment_chambers(
    pq0: PQ,
    pq1: PQ,
    pq2: PQ,
    lam: float,
    n_energy: int,
    target_points: int,
    pad: float | None,
) -> ContainmentResult:
    sample0 = sampled_phase_union_spectrum_chambers(*pq0, lam, n_energy, target_points)
    sample1 = sampled_phase_union_spectrum_chambers(*pq1, lam, n_energy, target_points)
    sample2 = sampled_phase_union_spectrum_chambers(*pq2, lam, n_energy, target_points)
    union_sample = np.sort(np.concatenate([sample0, sample1]))
    gap_used = auto_merge_gap(union_sample) if union_sample.size else 0.0
    cover = merge_intervals(sample_to_intervals(union_sample, gap_used))

    pad_used = auto_pad(union_sample, gap_used) if pad is None and union_sample.size else float(pad or 0.0)
    distances = np.array([distance_to_intervals(float(x), cover) for x in sample2])
    escape_mask = distances > pad_used
    escaping_points = sample2[escape_mask]

    if escaping_points.size:
        escape_distances = distances[escape_mask] - pad_used
        worst_index = int(np.argmax(escape_distances))
        max_escape_distance = float(escape_distances[worst_index])
        worst_energy = float(escaping_points[worst_index])
    else:
        max_escape_distance = 0.0
        worst_energy = None

    return ContainmentResult(
        contained=not bool(escaping_points.size),
        num_escapes=int(escaping_points.size),
        max_escape_distance=max_escape_distance,
        worst_energy=worst_energy,
        escaping_points=escaping_points,
        sample0=sample0,
        sample1=sample1,
        sample2=sample2,
        intervals=cover,
        merge_gap=gap_used,
        pad=pad_used,
        grids={"n_theta": int(n_energy), "n_k": 1},
        backend="Chambers",
    )


def test_containment_chambers_intervals(
    pq0: PQ,
    pq1: PQ,
    pq2: PQ,
    lam: float,
    n_energy: int,
    pad: float,
) -> IntervalContainmentResult:
    spectrum0 = chambers_phase_union_intervals(*pq0, lam, n_energy)
    spectrum1 = chambers_phase_union_intervals(*pq1, lam, n_energy)
    spectrum2 = chambers_phase_union_intervals(*pq2, lam, n_energy)
    cover = pad_intervals(merge_intervals([*spectrum0, *spectrum1]), pad)
    union12 = merge_intervals([*spectrum1, *spectrum2])
    escapes = subtract_intervals(spectrum2, cover)

    if escapes:
        worst = max(escapes, key=lambda item: item[1] - item[0])
        max_width = float(worst[1] - worst[0])
    else:
        worst = None
        max_width = 0.0

    return IntervalContainmentResult(
        contained=not bool(escapes),
        num_escape_intervals=len(escapes),
        max_escape_width=max_width,
        worst_escape_interval=worst,
        spectrum0=spectrum0,
        spectrum1=spectrum1,
        spectrum2=spectrum2,
        cover_intervals=cover,
        union12_intervals=union12,
        escape_intervals=escapes,
        pad=float(pad),
        grids={"n_theta": int(n_energy), "n_k": 1},
    )


def adaptive_test_containment(
    pq0: PQ,
    pq1: PQ,
    pq2: PQ,
    lam: float,
    n_theta: int,
    n_k: int,
    merge_gap: float | None,
    pad: float | None,
    max_refinement_level: int,
) -> ContainmentResult:
    """Repeat the containment test on doubled grids, keeping the final result."""
    result: ContainmentResult | None = None
    theta = int(n_theta)
    kvals = int(n_k)
    for _ in range(max(0, int(max_refinement_level)) + 1):
        result = test_containment(pq0, pq1, pq2, lam, theta, kvals, merge_gap, pad)
        theta *= 2
        kvals *= 2
    assert result is not None
    return result


def estimated_diagonalizations(num_rationals: int, n_theta: int, n_k: int) -> int:
    return int(num_rationals) * int(n_theta) * int(n_k)
