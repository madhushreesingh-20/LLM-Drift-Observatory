"""Statistical engine: PELT, permutation tests, bootstrap, Benjamini-Hochberg, CUSUM, kappa."""
import math
import numpy as np


def noise_sigma(x: np.ndarray) -> float:
    """Robust noise SD from first differences, so level shifts do not inflate it."""
    x = np.asarray(x, float)
    if len(x) < 3:
        return float(np.std(x)) or 1e-3
    d = np.diff(x, axis=0)
    mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0) * 1.4826 / np.sqrt(2)
    fallback = np.std(d, axis=0) / np.sqrt(2)
    sigma = np.where(mad > 1e-9, mad, fallback)
    return float(np.maximum(sigma, 1e-3).mean())


def _prefix(x: np.ndarray):
    z = np.zeros((1, x.shape[1]))
    return np.vstack([z, np.cumsum(x, 0)]), np.vstack([z, np.cumsum(x * x, 0)])


def _cost(s1, s2, a, b) -> float:
    """Sum of squared deviations from the segment mean over x[a:b], summed over dimensions."""
    total = s1[b] - s1[a]
    return float(np.sum(s2[b] - s2[a] - total * total / (b - a)))


def pelt_engine() -> str:
    """'ruptures' when the package is installed (and DRIFT_PELT_ENGINE is not 'builtin'), else 'builtin'."""
    import os
    choice = os.environ.get("DRIFT_PELT_ENGINE", "auto").lower()
    if choice == "builtin":
        return "builtin"
    try:
        import ruptures  # noqa: F401
        return "ruptures"
    except ImportError:
        if choice == "ruptures":
            raise RuntimeError("DRIFT_PELT_ENGINE=ruptures but the ruptures package is not installed (pip install ruptures)")
        return "builtin"


def pelt(x, penalty: float, min_size: int = 3) -> list[int]:
    """Exact penalised least-squares (L2) segmentation, PELT (Killick et al., 2012).

    Uses the ruptures library (Pelt, model 'l2', jump 1) when installed; otherwise the project's implementation below,
    which tests check against exhaustive search. Returns the start index of every new segment. x is 1-D or (n, dims).
    """
    x = np.asarray(x, float)
    if pelt_engine() == "ruptures" and len(x) >= 2 * min_size:
        import ruptures as rpt
        bkps = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(x).predict(pen=penalty)
        return [int(b) for b in bkps if b < len(x)]
    return pelt_builtin(x, penalty, min_size)


def pelt_detect(y, penalty: float = 3.0, min_size: int = 3) -> tuple[list[int], str]:
    """PELT with the project's penalty rule beta = c * sigma^2 * ln(n); returns (change indices, engine name)."""
    y = np.asarray(y, float)
    sigma = noise_sigma(y) or float(np.std(y)) or 1e-6
    return pelt(y, penalty * sigma ** 2 * np.log(len(y)), min_size), pelt_engine()


def pelt_builtin(x, penalty: float, min_size: int = 3) -> list[int]:
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    if n < 2 * min_size:
        return []
    s1, s2 = _prefix(x)
    best = np.full(n + 1, np.inf)
    best[0] = -penalty
    last = np.zeros(n + 1, int)
    live = [0]
    pruned_at: dict[int, int] = {}
    for t in range(min_size, n + 1):
        new = t - min_size
        if new >= min_size:
            live.append(new)
        # A start pruned at time u stays admissible until u + min_size.
        live = [s for s in live if not (s in pruned_at and t >= pruned_at[s] + min_size)]
        costs = {s: best[s] + _cost(s1, s2, s, t) for s in live}
        s_best = min(costs, key=costs.get)
        best[t] = costs[s_best] + penalty
        last[t] = s_best
        for s, value in costs.items():
            if value > best[t]:
                pruned_at.setdefault(s, t)
    cps, t = [], n
    while t > 0:
        t = int(last[t])
        if t > 0:
            cps.append(t)
    return sorted(cps)


def split_statistics(values: np.ndarray, min_size: int) -> np.ndarray:
    """values: (replicates, n). |mean difference| * sqrt(n1*n2/n) for every admissible split."""
    n = values.shape[1]
    k = np.arange(min_size, n - min_size + 1)
    cs = np.cumsum(values, axis=1)
    left = cs[:, k - 1]
    total = cs[:, -1:]
    return np.abs(left / k - (total - left) / (n - k)) * np.sqrt(k * (n - k) / n)


def max_split_pvalue(window, split: int, min_size: int, n_perm: int, rng) -> float:
    """Permutation p-value that accounts for the split having been searched for.

    Compares the statistic at `split` with the MAXIMUM over all splits of shuffled data.
    Assumes periods are exchangeable under no change (violated by trends/autocorrelation).
    """
    window = np.asarray(window, float)
    if len(window) < 2 * min_size or not (min_size <= split <= len(window) - min_size):
        return 1.0
    observed = split_statistics(window[None, :], min_size)[0][split - min_size]
    shuffled = rng.permuted(np.tile(window, (n_perm, 1)), axis=1)
    null = split_statistics(shuffled, min_size).max(axis=1)
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + n_perm))


def location_interval(window, split: int, min_size: int, n_boot: int, rng) -> tuple[int, int]:
    """90% residual-bootstrap interval for the change location inside a window."""
    window = np.asarray(window, float)
    left, right = window[:split], window[split:]
    fitted = np.r_[np.full(len(left), left.mean()), np.full(len(right), right.mean())]
    resid = window - fitted
    boot = fitted + rng.choice(resid, size=(n_boot, len(window)), replace=True)
    where = split_statistics(boot, min_size).argmax(axis=1) + min_size
    return int(np.quantile(where, 0.05, method="lower")), int(np.quantile(where, 0.95, method="higher"))


def bootstrap_mean_ci(values, n_boot: int, rng, level: float = 0.95) -> tuple[float, float]:
    values = np.asarray(values, float)
    if len(values) < 2:
        return float("nan"), float("nan")
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def benjamini_hochberg(p_values, m: int | None = None) -> list[float]:
    """Adjusted q-values. m may exceed len(p_values) to count tests that produced no candidate."""
    p = np.asarray(p_values, float)
    if p.size == 0:
        return []
    m = max(m or len(p), len(p))
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


def cusum(x, baseline: int = 10, k: float = 0.5, h: float = 5.0) -> int | None:
    """Two-sided online CUSUM. Returns the first alarm index, or None.

    A screening signal only: a short baseline gives a noisy SD and therefore early false alarms.
    """
    x = np.asarray(x, float)
    if len(x) <= baseline:
        return None
    mu, sigma = x[:baseline].mean(), max(float(x[:baseline].std(ddof=1)), 1e-3)
    hi = lo = 0.0
    for i in range(baseline, len(x)):
        z = (x[i] - mu) / sigma
        hi, lo = max(0.0, hi + z - k), max(0.0, lo - z - k)
        if hi > h or lo > h:
            return i
    return None


def cohens_kappa(a: list, b: list) -> tuple[float, float | None]:
    """(observed agreement, kappa). Kappa is None when chance agreement equals 1."""
    if len(a) != len(b) or not a:
        raise ValueError("two non-empty equal-length label lists are required")
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in labels)
    return po, None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


# ------------------------------------------------ family-level inference (items in one family are not independent)
INSUFFICIENT = "Insufficient evidence for reliable inference."


def family_means(rows: list[tuple]) -> dict:
    """rows: (family_id, score). Collapses variants of one family to one value, the unit of independence."""
    acc: dict = {}
    for fam, score in rows:
        if score is not None:
            acc.setdefault(fam, []).append(float(score))
    return {f: sum(v) / len(v) for f, v in acc.items()}


def family_bootstrap_ci(rows: list[tuple], n_boot: int = 2000, seed: int = 0, min_families: int = 30, level: float = 0.95) -> dict:
    """Cluster bootstrap: resample FAMILIES with replacement. Below min_families the interval is withheld."""
    fm = family_means(rows)
    if len(fm) < min_families:
        return {"families": len(fm), "estimate": None, "ci": None, "message": INSUFFICIENT}
    vals = np.array(list(fm.values()))
    rng = np.random.default_rng(seed)
    boots = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    a = (1 - level) / 2
    return {"families": len(vals), "estimate": float(vals.mean()),
            "ci": [float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))], "message": None}


def paired_family_difference(a_rows: list[tuple], b_rows: list[tuple], n_boot: int = 2000, seed: int = 0, min_families: int = 30) -> dict:
    """Paired comparison of two models/versions on the SAME families (mean of a - b), cluster bootstrap CI."""
    a, b = family_means(a_rows), family_means(b_rows)
    common = sorted(set(a) & set(b))
    if len(common) < min_families:
        return {"families": len(common), "difference": None, "ci": None, "message": INSUFFICIENT}
    d = np.array([a[f] - b[f] for f in common])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    sd = float(d.std(ddof=1))
    return {"families": len(common), "difference": float(d.mean()), "ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "paired_sd": sd, "effect_size_dz": float(d.mean() / sd) if sd > 0 else None, "message": None}


def correct_multiple(p_values: list[float], method: str = "bh") -> list[float]:
    """Multiple-comparison correction across subgroup/dimension tests: 'bh' (Benjamini-Hochberg) or 'holm'."""
    if method == "bh":
        return benjamini_hochberg(p_values)
    if method != "holm":
        raise ValueError("method must be bh or holm")
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    out, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        out[i] = running
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval for a proportion."""
    if n == 0:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))
