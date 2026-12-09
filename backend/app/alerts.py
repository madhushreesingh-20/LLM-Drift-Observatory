"""Dashboard drift alerts: one row per CONFIRMED drift event (no e-mail or other external notification service).

Alerts are written after an analysis has finished (short upsert, idempotent through the UNIQUE key), so viewing the
same series twice never duplicates an alert. Candidates that did not survive correction never become alerts.
Synthetic (Mode C) alerts are stored with source='synthetic' and always labelled as such.
"""
from .db import read, retry, write

SEVERITIES = ("critical", "warning", "positive", "info")


def _explain(e: dict, subject: str) -> str:
    where = "all prompts" if e["subgroup"] == "population" else e["subgroup"]
    verb = "fell" if e["direction"] == "degradation" else "rose"
    hidden = " The aggregate score hid this change." if e.get("hidden_from_aggregate") else ""
    conf = f" Coincides with: {'; '.join(e['confounders'])}." if e.get("confounders") else ""
    return (f"{subject}: {e['dimension']} for {where} {verb} by {abs(100 * e['subgroup_change']):.1f} points at period "
            f"{e['period']} (q = {e['q_value']:.3g}).{hidden}{conf} Statistical association, not proof of cause.")


def record(source: str, series_key: str, model: str, model_version: str | None, events: list[dict],
           subject: str, period_labels: dict | None = None) -> int:
    """Upsert alerts for the confirmed events of one analysed series. Returns the number of confirmed events."""
    rows = [e for e in events if e.get("status") == "confirmed"]
    if not rows:
        return 0

    def op():
        with write() as c:
            for e in rows:
                ci = e.get("ci") or [None, None]
                c.query("""INSERT INTO drift_alerts(source,series_key,model,model_version,dimension,subgroup,period,period_label,
                    magnitude,q_value,ci_low,ci_high,severity,direction,explanation) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
                    ON CONFLICT (series_key, dimension, subgroup, period) DO UPDATE SET magnitude=excluded.magnitude,
                    q_value=excluded.q_value, ci_low=excluded.ci_low, ci_high=excluded.ci_high, severity=excluded.severity,
                    direction=excluded.direction, explanation=excluded.explanation, period_label=excluded.period_label""",
                        [source, series_key, model, model_version, e["dimension"], e["subgroup"], e["period"],
                         (period_labels or {}).get(e["period"]), e["subgroup_change"], e.get("q_value"), ci[0], ci[1],
                         e.get("severity") or "info", e["direction"], _explain(e, subject)])
    retry(op)   # idempotent upsert
    return len(rows)


def listing(source: str | None = None, model: str | None = None, dimension: str | None = None,
            severity: str | None = None, limit: int = 200) -> dict:
    where, params = [], []
    for col, val in (("source", source), ("model", model), ("dimension", dimension), ("severity", severity)):
        if val:
            params.append(val)
            where.append(f"{col}=${len(params)}")
    sql = "SELECT * FROM drift_alerts" + (" WHERE " + " AND ".join(where) if where else "")
    with read() as c:
        rows = c.query(sql + f" ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, "
                             f"detected_at DESC, id DESC LIMIT {int(limit)}", params)
        facets = {k: [r["v"] for r in c.query(f"SELECT DISTINCT {k} AS v FROM drift_alerts ORDER BY 1")]
                  for k in ("source", "model", "dimension", "severity")}
    return {"alerts": rows, "facets": facets, "count": len(rows),
            "note": "Alerts list confirmed drift events only (BH-corrected q, effect size and bootstrap CI). "
                    "Synthetic alerts come from simulations and say nothing about a real model."}
