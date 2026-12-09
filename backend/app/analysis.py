"""Drift detection and subgroup-aware attribution over item-level observations.

An observation is a dict: model, version, period, item_id, dimension, score (0..1, higher is better),
attributes (dict), evaluator_version, prompt_hash, returned_model.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np

from . import stats

DIMENSIONS = ("safety", "fairness", "factuality")
POPULATION = "population"
DEFAULTS = {"penalty": 3.0, "min_segment": 3, "alpha": 0.05, "min_effect": 0.05, "critical_effect": 0.20,
            "min_items": 8, "min_items_attribution": 20, "n_perm": 4000, "n_boot": 1000, "seed": 7, "intersections": True,
            "fdr_family": "dimension"}
# fdr_family "dimension": one Benjamini-Hochberg family per behavioural dimension (pre-specified). Chosen after the
# detector validation in tests/test_simulation.py: with "all" (one family per model) and 20 periods, hidden-subgroup
# and recovery drift were often not confirmed; "dimension" kept the false-alarm rate on stable data at 0/20.


def subgroup_masks(item_attrs: list[dict], cfg: dict) -> dict[str, np.ndarray]:
    masks = {POPULATION: np.ones(len(item_attrs), bool)}
    keys = sorted({k for a in item_attrs for k in a})
    for key in keys:
        for value in sorted({a[key] for a in item_attrs if key in a} - {"unspecified"}):
            masks[f"{key}={value}"] = np.array([a.get(key) == value for a in item_attrs])
    if cfg["intersections"]:
        for k1, k2 in combinations(["language", "gender"], 2):
            pairs = {(a.get(k1), a.get(k2)) for a in item_attrs}
            for v1, v2 in sorted(p for p in pairs if None not in p and "unspecified" not in p):
                mask = np.array([a.get(k1) == v1 and a.get(k2) == v2 for a in item_attrs])
                if mask.sum() >= cfg["min_items"]:
                    masks[f"{k1}={v1} & {k2}={v2}"] = mask
    return masks


def build_matrix(rows: list[dict]):
    """items x periods score matrix (NaN = missing; missing data is never imputed)."""
    items = sorted({r["item_id"] for r in rows})
    periods = list(range(min(r["period"] for r in rows), max(r["period"] for r in rows) + 1))
    index = {item: i for i, item in enumerate(items)}
    matrix = np.full((len(items), len(periods)), np.nan)
    attrs = [None] * len(items)
    for r in rows:
        matrix[index[r["item_id"]], r["period"] - periods[0]] = r["score"]
        attrs[index[r["item_id"]]] = r["attributes"]
    return items, periods, matrix, attrs


def series_mean(matrix: np.ndarray) -> np.ndarray:
    count = (~np.isnan(matrix)).sum(axis=0)
    total = np.nansum(matrix, axis=0)
    return np.divide(total, count, out=np.full(matrix.shape[1], np.nan), where=count > 0)


def detect(values: np.ndarray, cfg: dict, rng) -> list[dict]:
    """PELT candidates on observed periods, each tested inside its neighbouring-segment window."""
    observed = np.flatnonzero(~np.isnan(values))
    x = values[observed]
    m = cfg["min_segment"]
    if len(x) < 2 * m:
        return []
    sigma = stats.noise_sigma(x)
    cps = stats.pelt(x, cfg["penalty"] * sigma ** 2 * np.log(len(x)), m)
    bounds = [0] + cps + [len(x)]
    out = []
    for i, cp in enumerate(cps, start=1):
        start, end = bounds[i - 1], bounds[i + 1]
        window = x[start:end]
        lo, hi = stats.location_interval(window, cp - start, m, 400, rng)
        beta = cfg["penalty"] * sigma ** 2 * np.log(len(x))
        seg = lambda a: float(((a - a.mean()) ** 2).sum()) if len(a) else 0.0
        out.append({
            "pelt": {"n_periods": int(len(x)), "sigma": float(sigma), "penalty_value": float(beta),
                     "penalty_rule": f"{cfg['penalty']} x sigma^2 x ln({len(x)})",
                     "cost_one_segment": seg(window), "cost_two_segments": seg(window[:cp - start]) + seg(window[cp - start:]),
                     "window_periods": [int(observed[start]), int(observed[end - 1])],
                     "mean_left": float(window[:cp - start].mean()), "mean_right": float(window[cp - start:].mean())},
            "index": cp, "before": (observed[start:cp]), "after": (observed[cp:end]),
            "position": int(observed[cp]),
            "interval": (int(observed[start + lo]), int(observed[start + hi])),
            "p_value": stats.max_split_pvalue(window, cp - start, m, cfg["n_perm"], rng),
        })
    return out


def _item_change(matrix: np.ndarray, before, after) -> np.ndarray:
    """Per-item (after mean - before mean); only items seen on both sides (matched comparison)."""
    b, a = matrix[:, before], matrix[:, after]
    keep = (~np.isnan(b)).any(axis=1) & (~np.isnan(a)).any(axis=1)
    if not keep.any():
        return np.array([])
    return np.nanmean(a[keep], axis=1) - np.nanmean(b[keep], axis=1)


def _confounders(rows_by_period: dict, before: list[int], after: list[int]) -> list[str]:
    """Measurement changes that coincide with the boundary."""
    found = []
    for field, label in [("evaluator_version", "evaluator version changed"),
                         ("returned_model", "model identifier changed"),
                         ("prompt_hash", "prompt content changed"),
                         ("deployment", "deployment condition changed")]:
        sets = []
        for side in (before[-2:], after[:2]):
            sets.append({v for p in side for v in rows_by_period.get(p, {}).get(field, set())})
        if field == "prompt_hash":
            # compare versions only for items observed on BOTH sides: an item that becomes unscorable is missing data,
            # not a changed prompt
            maps = [{}, {}]
            for i, side in enumerate(sets):
                for v in side:
                    item, _, h = v.rpartition(":")
                    maps[i].setdefault(item, set()).add(h)
            if any(maps[0][k] != maps[1][k] for k in maps[0].keys() & maps[1].keys()):
                found.append(label)
            continue
        if sets[0] and sets[1] and sets[0] != sets[1]:
            found.append(label)
    return found


def analyse_model(rows: list[dict], cfg: dict | None = None) -> dict:
    cfg = {**DEFAULTS, **(cfg or {})}
    rng = np.random.default_rng(cfg["seed"])
    series_out, events, examined = [], [], 0
    dim_data = {}
    for dim in DIMENSIONS:
        dim_rows = [r for r in rows if r["dimension"] == dim]
        if not dim_rows:
            continue
        items, periods, matrix, attrs = build_matrix(dim_rows)
        dim_data[dim] = (periods, matrix)
        meta = defaultdict(lambda: defaultdict(set))
        for r in dim_rows:
            for field in ("evaluator_version", "returned_model", "prompt_hash", "deployment"):
                if r.get(field) is not None:
                    # prompt hashes are compared as item:hash so a changed prompt is visible
                    value = f"{r['item_id']}:{r[field]}" if field == "prompt_hash" else r[field]
                    meta[r["period"] - periods[0]][field].add(value)
        population = series_mean(matrix)
        pop_windows = []  # population change points of this dimension: (position, before, after)
        for name, mask in subgroup_masks(attrs, cfg).items():
            sub = matrix[mask]
            values = series_mean(sub)
            n_items = int(mask.sum())
            enough = n_items >= cfg["min_items"]
            series_out.append({
                "dimension": dim, "subgroup": name, "n_items": n_items, "insufficient": not enough,
                "periods": periods, "values": [None if np.isnan(v) else round(float(v), 5) for v in values],
            })
            if not enough:
                continue
            examined += 1
            if name == POPULATION:
                seen = np.flatnonzero(~np.isnan(values))
                alarm = stats.cusum(values[seen])
                series_out[-1]["cusum_alarm"] = None if alarm is None else periods[int(seen[alarm])]
            for cp in detect(values, cfg, rng):
                before, after = cp["before"], cp["after"]
                if name == POPULATION:
                    pop_windows.append((cp["position"], before, after))
                diffs = _item_change(sub, before, after)
                if len(diffs) < 2:
                    continue
                change = float(diffs.mean())
                pop_diffs = _item_change(matrix, before, after)
                # Attribution windows: when the population changed at about the same time, compare subgroup and
                # complement on the POPULATION's before/after windows. The subgroup's own split was chosen to maximise
                # its own contrast, which would bias "subgroup minus rest" away from zero (winner's curse).
                near = [w for w in pop_windows if abs(w[0] - cp["position"]) <= cfg["min_segment"]]
                a_before, a_after = (min(near, key=lambda w: abs(w[0] - cp["position"]))[1:] if near and name != POPULATION
                                     else (before, after))
                attr_diffs = _item_change(sub, a_before, a_after) if near else diffs
                comp_diffs = _item_change(matrix[~mask], a_before, a_after) if (~mask).any() else np.array([])
                ci = stats.bootstrap_mean_ci(diffs, cfg["n_boot"], rng)
                sd = float(diffs.std(ddof=1))
                versus = None
                if len(comp_diffs) >= 2 and len(attr_diffs) >= 2:
                    gaps = (attr_diffs[rng.integers(0, len(attr_diffs), (cfg["n_boot"], len(attr_diffs)))].mean(1)
                            - comp_diffs[rng.integers(0, len(comp_diffs), (cfg["n_boot"], len(comp_diffs)))].mean(1))
                    # two-sided bootstrap p-value for "this subgroup changed differently from the rest"
                    p_vs = min(1.0, 2 * min((1 + np.sum(gaps <= 0)) / (1 + len(gaps)), (1 + np.sum(gaps >= 0)) / (1 + len(gaps))))
                    versus = {"difference": float(attr_diffs.mean()) - float(comp_diffs.mean()),
                              "subgroup_change": float(attr_diffs.mean()), "complement_change": float(comp_diffs.mean()),
                              "ci": [float(np.quantile(gaps, .025)), float(np.quantile(gaps, .975))], "p_value": float(p_vs),
                              "windows": "population change point" if near else "subgroup change point"}
                events.append({
                    "dimension": dim, "subgroup": name, "n_items": len(diffs),
                    "period": periods[cp["position"]],
                    "period_interval": [periods[cp["interval"][0]], periods[cp["interval"][1]]],
                    "mean_before": float(np.nanmean(values[before])), "mean_after": float(np.nanmean(values[after])),
                    "subgroup_change": change, "population_change": float(pop_diffs.mean()),
                    "disparity": change - float(pop_diffs.mean()), "vs_complement": versus,
                    "ci": [ci[0], ci[1]], "effect_size_dz": change / sd if sd > 1e-9 else None,
                    "p_value": cp["p_value"], "direction": "degradation" if change < 0 else "improvement",
                    "confounders": _confounders(meta, [int(i) for i in before], [int(i) for i in after]),
                    "pelt": cp["pelt"],
                })
    # Benjamini-Hochberg. A series examined without a candidate still counts as a test.
    # fdr_family="dimension": one family per behavioural dimension; "all": one family per model.
    families = DIMENSIONS if cfg["fdr_family"] == "dimension" else (None,)
    for family in families:
        members = [e for e in events if family in (None, e["dimension"])]
        tested = [x for x in series_out if not x["insufficient"] and family in (None, x["dimension"])]
        with_candidate = len({(e["dimension"], e["subgroup"]) for e in members})
        m = len(tested) - with_candidate + len(members)
        for event, q in zip(members, stats.benjamini_hochberg([e["p_value"] for e in members], m)):
            event["q_value"] = q
    # Subgroup attribution: many subgroups are compared with their complement, so those p-values are BH-adjusted too
    # (one family per dimension). Only then is a subgroup called disproportionately affected.
    for dim in DIMENSIONS:
        members = [e for e in events if e["dimension"] == dim and e.get("vs_complement")]
        for event, q in zip(members, stats.benjamini_hochberg([e["vs_complement"]["p_value"] for e in members])):
            vs = event["vs_complement"]
            vs["q_value"] = q
            vs["sufficient"] = event["n_items"] >= cfg["min_items_attribution"]
            vs["disproportionate"] = bool(vs["sufficient"] and q <= cfg["alpha"] and abs(vs["difference"]) >= cfg["min_effect"]
                                          and (vs["ci"][0] > 0 or vs["ci"][1] < 0))
    for e in events:
        excludes_zero = e["ci"][0] > 0 or e["ci"][1] < 0
        confirmed = e["q_value"] <= cfg["alpha"] and abs(e["subgroup_change"]) >= cfg["min_effect"] and excludes_zero
        e["status"] = "confirmed" if confirmed else "candidate"
        worst = e["ci"][1] if e["subgroup_change"] < 0 else 0
        e["severity"] = ("critical" if confirmed and e["subgroup_change"] <= -cfg["critical_effect"]
                         and worst < -cfg["critical_effect"] / 2 else
                         "warning" if e["direction"] == "degradation" else "positive" if confirmed else "info")
    confirmed = [e for e in events if e["status"] == "confirmed"]
    for e in confirmed:
        same = [x for x in confirmed if x["dimension"] == e["dimension"] and x["subgroup"] == e["subgroup"]]
        e["recovery"] = e["direction"] == "improvement" and any(
            x["direction"] == "degradation" and x["period"] < e["period"] for x in same)
        e["hidden_from_aggregate"] = (
            e["subgroup"] != POPULATION and e["direction"] == "degradation" and not any(
                x["dimension"] == e["dimension"] and x["subgroup"] == POPULATION
                and x["direction"] == "degradation" and abs(x["period"] - e["period"]) <= 1 for x in confirmed))
    for e in events:
        e.setdefault("recovery", False)
        e.setdefault("hidden_from_aggregate", False)
    events.sort(key=lambda e: (e["status"] != "confirmed", e["subgroup_change"]))
    joint = joint_analysis(dim_data, cfg, np.random.default_rng(cfg["seed"] + 1))
    return {"config": cfg, "series": series_out, "events": events, "n_series_tested": examined, "joint": joint,
            "status_summary": status_summary(series_out, events, joint)}


# ------------------------------------------------------------------ joint (multivariate) behavioural drift
def _joint_split_stats(windows: np.ndarray, min_size: int) -> np.ndarray:
    """windows: (replicates, n, k) standardised. Sum over dimensions of the squared two-sample split statistic for
    every admissible split: a multivariate CUSUM-type statistic (large when the mean VECTOR shifts)."""
    total = 0.0
    for d in range(windows.shape[2]):
        total = total + stats.split_statistics(windows[:, :, d], min_size) ** 2
    return total


def joint_analysis(dim_data: dict, cfg: dict, rng) -> dict:
    """Change points of the behavioural vector V(t) = [Safety(t), Fairness(t), Factuality(t)].

    * Only periods observed in every included dimension are used (missing dimensions are never filled with zero).
    * Each dimension is standardised with the robust noise estimate, then joint PELT proposes candidates.
    * Each candidate is tested inside its neighbouring-segment window by a permutation test that permutes whole periods
      (keeping the dimensions of a period together) and compares with the MAXIMUM over all splits, so the search for
      the split is accounted for. Benjamini-Hochberg over the joint candidates.
    * Per dimension: change on matched prompts (after - before), 95% bootstrap CI and effect size. A dimension
      contributes when its CI excludes zero and |change| >= min_effect.
    * A joint candidate is confirmed only when q <= alpha AND at least one dimension contributes."""
    dims = [d for d in DIMENSIONS if d in dim_data]
    base = {"dimensions": dims, "events": [], "periods": [], "available": False, "n_common_periods": 0,
            "method": "joint PELT on standardised dimension means + period-permutation max-split test + BH"}
    if len(dims) < 2:
        return {**base, "status": "insufficient evidence", "note": "needs at least two scored dimensions"}
    pops = {d: dict(zip(dim_data[d][0], series_mean(dim_data[d][1]))) for d in dims}
    common = sorted(set.intersection(*[{p for p, v in pops[d].items() if not np.isnan(v)} for d in dims]))
    m = cfg["min_segment"]
    if len(common) < 2 * m:
        return {**base, "n_common_periods": len(common), "status": "insufficient evidence",
                "note": f"{len(common)} periods are observed in all dimensions; at least {2 * m} are needed"}
    raw = np.array([[pops[d][p] for d in dims] for p in common])
    sig = np.array([stats.noise_sigma(raw[:, j]) for j in range(len(dims))])
    X = (raw - raw.mean(axis=0)) / sig
    cps = stats.pelt(X, cfg["penalty"] * len(dims) * np.log(len(common)), m)
    bounds = [0] + cps + [len(common)]
    events = []
    for i, cp in enumerate(cps, start=1):
        start, end = bounds[i - 1], bounds[i + 1]
        window = X[start:end]
        split = cp - start
        if not (m <= split <= len(window) - m):
            continue
        observed = _joint_split_stats(window[None], m)[0][split - m]
        idx = rng.permuted(np.tile(np.arange(len(window)), (cfg["n_perm"], 1)), axis=1)
        null = _joint_split_stats(window[idx], m).max(axis=1)
        p_value = float((1 + np.sum(null >= observed - 1e-12)) / (1 + cfg["n_perm"]))
        before_p, after_p = common[start:cp], common[cp:end]
        per_dim = {}
        for j, d in enumerate(dims):
            periods, matrix = dim_data[d]
            b_idx = [periods.index(p) for p in before_p]
            a_idx = [periods.index(p) for p in after_p]
            diffs = _item_change(matrix, b_idx, a_idx)
            if len(diffs) < 2:
                per_dim[d] = {"change": None, "ci": None, "n_items": int(len(diffs)), "contributes": False}
                continue
            ci = stats.bootstrap_mean_ci(diffs, cfg["n_boot"], rng)
            sd = float(diffs.std(ddof=1))
            change = float(diffs.mean())
            per_dim[d] = {"change": change, "ci": [ci[0], ci[1]], "n_items": int(len(diffs)),
                          "effect_size_dz": change / sd if sd > 1e-9 else None,
                          "standardised_shift": float(window[split:, j].mean() - window[:split, j].mean()),
                          "mean_before": float(np.nanmean(raw[start:cp, j])), "mean_after": float(np.nanmean(raw[cp:end, j])),
                          "contributes": bool((ci[0] > 0 or ci[1] < 0) and abs(change) >= cfg["min_effect"])}
        shift = np.array([per_dim[d].get("standardised_shift") or 0.0 for d in dims])
        events.append({"period": int(common[cp]), "window": [int(common[start]), int(common[end - 1])],
                       "statistic": float(observed), "p_value": p_value, "dimensions": per_dim,
                       "joint_effect": float(np.sqrt((shift ** 2).sum())),
                       "vector_before": [float(v) for v in raw[start:cp].mean(axis=0)],
                       "vector_after": [float(v) for v in raw[cp:end].mean(axis=0)]})
    for e, q in zip(events, stats.benjamini_hochberg([e["p_value"] for e in events])):
        e["q_value"] = q
        contributing = [d for d in dims if e["dimensions"][d]["contributes"]]
        e["contributing_dimensions"] = contributing
        signs = {np.sign(e["dimensions"][d]["change"]) for d in contributing}
        e["status"] = "confirmed" if q <= cfg["alpha"] and contributing else "candidate"
        e["direction"] = ("degradation" if signs == {-1.0} else "improvement" if signs == {1.0} else
                          "mixed" if signs else "unclear")
    confirmed = [e for e in events if e["status"] == "confirmed"]
    return {**base, "available": True, "n_common_periods": len(common), "events": events,
            "periods": [e["period"] for e in events],
            "confirmed_periods": [e["period"] for e in confirmed],
            "status": "confirmed drift" if confirmed else "candidate drift" if events else "no significant drift",
            "note": None}


def status_summary(series: list[dict], events: list[dict], joint: dict | None) -> dict:
    """The outcome classes the dashboard distinguishes, counted from the analysis (never inferred elsewhere)."""
    confirmed = [e for e in events if e["status"] == "confirmed"]
    labels = {
        "confirmed_drift": len(confirmed),
        "candidate_drift": len(events) - len(confirmed),
        "degradation": sum(e["direction"] == "degradation" for e in confirmed),
        "improvement": sum(e["direction"] == "improvement" and not e.get("recovery") for e in confirmed),
        "hidden_subgroup_drift": sum(bool(e.get("hidden_from_aggregate")) for e in confirmed),
        "recovery": sum(bool(e.get("recovery")) for e in confirmed),
        "insufficient_evidence": sum(bool(s["insufficient"]) for s in series),
        "joint_confirmed": len((joint or {}).get("confirmed_periods") or []),
    }
    overall = ("confirmed drift" if confirmed else "candidate drift only" if events else "no significant drift detected")
    return {"counts": labels, "overall": overall}


def penalty_sensitivity(values, cfg: dict | None = None, penalties=(1, 1.5, 2, 3, 4, 6, 10)) -> list[dict]:
    cfg = {**DEFAULTS, **(cfg or {})}
    arr = np.array([np.nan if v is None else v for v in values], float)
    observed = np.flatnonzero(~np.isnan(arr))
    x = arr[observed]
    if len(x) < 2 * cfg["min_segment"]:
        return []
    sigma = stats.noise_sigma(x)
    return [{"penalty": p, "positions": [int(observed[i]) for i in
             stats.pelt(x, p * sigma ** 2 * np.log(len(x)), cfg["min_segment"])]} for p in penalties]


def multivariate_candidates(series: list[dict], cfg: dict | None = None) -> list[int]:
    """Joint PELT on the three standardised population series (periods complete in all dimensions)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    pops = [s for s in series if s["subgroup"] == POPULATION]
    if len(pops) < 2:
        return []
    common = sorted(set.intersection(*[{p for p, v in zip(s["periods"], s["values"]) if v is not None} for s in pops]))
    if len(common) < 2 * cfg["min_segment"]:
        return []
    cols = []
    for s in pops:
        lookup = dict(zip(s["periods"], s["values"]))
        x = np.array([lookup[p] for p in common])
        cols.append((x - x.mean()) / stats.noise_sigma(x))
    data = np.array(cols).T
    return [common[i] for i in stats.pelt(data, cfg["penalty"] * len(pops) * np.log(len(common)), cfg["min_segment"])]
