"""Research report export: JSON, CSV and a print-styled HTML page (the browser's "Save as PDF" makes the PDF, so no PDF
library is needed).

The report is assembled ONLY from computed payloads (overview, drift analysis, archived comparison, validation results
and the dataset manifest). No configuration file, environment variable or credential is read here, so API keys,
.env values and ADMIN_TOKEN cannot appear in an export. Every section carries its data kind (archived, live, replay,
synthetic).
"""
import csv
import html
import io
import json
from datetime import datetime, timezone

from . import __version__, archive, config, insights, monitor

KIND_TEXT = {"archived": "Archived Audit (real, previously collected responses)",
             "live": "Live Monitoring (new responses from provider APIs)",
             "replay": "Recorded Replay (archived responses re-scored; not new evaluations)",
             "synthetic": "Synthetic Simulation (generated data; not real model performance)"}
LIMITATIONS = [
    "Archived datasets contain no demographic metadata, so archived fairness is not available and no demographic "
    "attribute is inferred for archived responses.",
    "Two archived snapshots support a paired before/after comparison, not a change-point date.",
    "Non-English prompts are machine-translated and not reviewed by native speakers; the refusal scorer is English-only.",
    "Reference-answer matching checks agreement with a reference; it is not universal factual verification.",
    "Synthetic simulation validates the detector only and says nothing about any real model.",
    "Detected changes are statistical associations with a period; they are not proof of cause.",
]


def _kind(params: dict) -> str:
    src = params.get("source", "archived")
    if src == "monitoring":
        return params.get("mode") or "live"
    return "synthetic" if src == "synthetic" else "archived"


def build(params: dict) -> dict:
    params = {k: v for k, v in params.items() if k in ("source", "dataset", "family", "mode", "provider", "dataset_id")}
    source = params.get("source", "archived")
    kind = _kind(params)
    ov = insights.overview(source, dict(params))
    drift, comparison = None, None
    if source == "synthetic":
        drift = insights.synthetic_drift(int(params["dataset_id"]))
    elif source == "monitoring":
        drift = insights.monitoring_drift(params["mode"], params["provider"], params["family"])
        comparison = monitor.history(params["mode"], params["provider"], params["family"])["comparisons"]
    else:
        fam = archive.DATASETS[params.get("dataset") or "llmdrift"]["families"].get(params.get("family") or "GPT-4")
        if fam and len(fam) >= 2:
            comparison = archive.compare(params.get("dataset") or "llmdrift", fam[0], fam[-1])["comparisons"]
    manifest = json.loads((config.DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    validation_file = config.DATA / "validation" / "detector_validation.json"
    validation = json.loads(validation_file.read_text(encoding="utf-8")) if validation_file.exists() else None
    events = (drift or {}).get("events") or []
    return {
        "title": "LLM Drift Observatory: research report",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "software_version": __version__,
        "data_kind": kind, "data_kind_text": KIND_TEXT[kind],
        "configuration": {"selection": params, "methodology": (drift or {}).get("methodology")},
        "subject": ov["subject"], "metric_basis": ov["metric_basis"],
        "results": {d: ov["metrics"][d] for d in ("safety", "fairness", "factuality")},
        "drift_events_metric": ov["metrics"]["drift_events"],
        "trend": ov["trend"], "summary": ov.get("summary"),
        "comparisons": comparison or [],
        "change_points": [e for e in events if e["status"] == "confirmed"],
        "candidates": [e for e in events if e["status"] != "confirmed"],
        "joint_drift": (drift or {}).get("joint"),
        "status_summary": (drift or {}).get("status_summary"),
        "subgroup_attribution": [{"event": x["event"], "explanation": x["text"], "subgroups": x["subgroups"]}
                                 for x in (drift or {}).get("explanations", [])],
        "insufficient": (drift or {}).get("summary_text") if (drift or {}).get("insufficient") else None,
        "validation": validation and {k: validation[k] for k in ("generated_at", "design", "summary") if k in validation},
        "datasets": [{k: s.get(k) for k in ("name", "kind", "url", "version", "license", "records_original", "records_used",
                                             "dimension", "responses_available", "subgroups", "scoring", "sampling")}
                     for s in manifest["sources"]],
        "limitations": LIMITATIONS,
    }


def to_csv(rep: dict) -> str:
    """Long format: one row per value, so the file opens cleanly in Excel or pandas."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["section", "item", "dimension", "subgroup", "period", "value", "n", "ci_low", "ci_high", "q_value", "note"])
    w.writerow(["report", rep["title"], "", "", "", rep["generated_at"], "", "", "", "", rep["data_kind_text"]])
    w.writerow(["report", "subject", "", "", "", rep["subject"], "", "", "", "", rep["metric_basis"]])
    for d, m in rep["results"].items():
        ci = m.get("ci") or [None, None]
        w.writerow(["results", "score", d, "population", "", m.get("score"), m.get("n"), ci[0], ci[1], "", m.get("message") or ""])
    for p in rep["trend"]["points"]:
        for d in ("safety", "fairness", "factuality"):
            if p.get(d) is not None:
                w.writerow(["trend", p["label"], d, "population", p.get("when"), p[d], "", "", "", "", ""])
    for c in rep["comparisons"]:
        ci = c.get("ci") or [None, None]
        w.writerow(["comparison", c.get("label") or c.get("task") or "", c.get("dimension"), "", "", c.get("absolute_change"),
                    c.get("n_pairs"), ci[0], ci[1], c.get("q_value", c.get("p_value")), c.get("message") or c.get("test") or ""])
    for e in rep["change_points"] + rep["candidates"]:
        w.writerow(["change_point", e["status"], e["dimension"], e["subgroup"], e["period"], e["subgroup_change"],
                    e["n_items"], e["ci"][0], e["ci"][1], e["q_value"], e["direction"]])
    for j in (rep.get("joint_drift") or {}).get("events", []):
        for d, v in j["dimensions"].items():
            ci = v.get("ci") or [None, None]
            w.writerow(["joint_change_point", j["status"], d, "population", j["period"], v.get("change"), v.get("n_items"),
                        ci[0], ci[1], j["q_value"], "contributes" if v.get("contributes") else ""])
    for a in rep["subgroup_attribution"]:
        for s in a["subgroups"]:
            ci = s.get("ci") or [None, None]
            w.writerow(["subgroup_attribution", f"event {a['event']['dimension']} @ {a['event']['period']}", a["event"]["dimension"],
                        s["subgroup"], a["event"]["period"], s.get("difference_vs_rest"), s.get("n_items"), ci[0], ci[1],
                        s.get("q_value"), "most affected" if s.get("disproportionate") else
                        "too few prompts" if s.get("insufficient") else "not different"])
    for row in ((rep.get("validation") or {}).get("summary") or []):
        w.writerow(["validation", row.get("scenario"), "", "", "", row.get("recall"), row.get("runs"), "", "", "",
                    f"false alarm rate {row.get('false_alarm_rate')}; precision {row.get('precision')}; "
                    f"mean delay {row.get('mean_abs_delay')}"])
    for s in rep["datasets"]:
        w.writerow(["dataset", s["name"], s.get("dimension"), "", "", s.get("records_used"), s.get("records_original"), "", "", "",
                    f"{s.get('license')} · {s.get('url')}"])
    for lim in rep["limitations"]:
        w.writerow(["limitation", "", "", "", "", "", "", "", "", "", lim])
    return out.getvalue()


# ------------------------------------------------------------------ printable HTML
COL = {"safety": "#1d4ed8", "fairness": "#0f766e", "factuality": "#6d28d9"}
DASH = {"safety": "", "fairness": "7 4", "factuality": "2 3"}


def _svg_trend(trend: dict, markers: list[int]) -> str:
    pts = trend["points"]
    if len(pts) < 2:
        return "<p class='muted'>A trend needs at least two evaluation points.</p>"
    W, H, L, R, T, B = 760, 240, 46, 90, 12, 34
    n = len(pts)
    x = lambda i: L + i * (W - L - R) / (n - 1)
    y = lambda v: T + (1 - v) * (H - T - B)
    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Behavioural trend">']
    for f in (0, .25, .5, .75, 1):
        parts.append(f'<line x1="{L}" x2="{W - R}" y1="{y(f):.1f}" y2="{y(f):.1f}" stroke="#d6dde6"/>'
                     f'<text x="{L - 6}" y="{y(f) + 4:.1f}" text-anchor="end" font-size="10">{int(f * 100)}%</text>')
    for m in markers:
        if 0 <= m < n:
            parts.append(f'<line x1="{x(m):.1f}" x2="{x(m):.1f}" y1="{T}" y2="{H - B}" stroke="#b91c1c" stroke-width="1.5"/>')
    every = max(1, n // 10)
    for i, p in enumerate(pts):
        if i % every == 0 or i == n - 1:
            parts.append(f'<text x="{x(i):.1f}" y="{H - B + 14}" text-anchor="middle" font-size="9">{html.escape(str(p["label"])[:26])}</text>')
    for d in ("safety", "fairness", "factuality"):
        seq = [(i, p.get(d)) for i, p in enumerate(pts) if p.get(d) is not None]
        if len(seq) < 2:
            continue
        path = " ".join(f"{'M' if k == 0 else 'L'}{x(i):.1f},{y(v):.1f}" for k, (i, v) in enumerate(seq))
        parts.append(f'<path d="{path}" fill="none" stroke="{COL[d]}" stroke-width="2" stroke-dasharray="{DASH[d]}"/>')
        i, v = seq[-1]
        parts.append(f'<text x="{x(i) + 6:.1f}" y="{y(v) + 4:.1f}" font-size="10" fill="{COL[d]}">{d}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _pct(v) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def _pts(v) -> str:
    return "—" if v is None else f"{100 * v:+.1f} pts"


def _q(v) -> str:
    return "—" if v is None else ("< 0.001" if v < 0.001 else f"{v:.3f}")


def to_html(rep: dict) -> str:
    e = html.escape
    rows = lambda cells: "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    head = lambda cells: "<tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr>"
    markers = [m["index"] for m in rep["trend"].get("markers", []) if m.get("status") == "confirmed"]
    res = "".join(rows([e(d.capitalize()), _pct(m.get("score")), m.get("n") or 0,
                        (f"{_pct(m['ci'][0])}–{_pct(m['ci'][1])}" if m.get("ci") and m["ci"][0] is not None else "—"),
                        e(m.get("message") or "")]) for d, m in rep["results"].items())
    cmp_rows = "".join(rows([e(str(c.get("label") or c.get("task") or "")), e(str(c.get("dimension"))), c.get("n_pairs"),
                             _pts(c.get("absolute_change")), _q(c.get("q_value", c.get("p_value"))),
                             e(c.get("message") or c.get("test") or "")]) for c in rep["comparisons"])
    cp_rows = "".join(rows([e(x["dimension"]), e(x["subgroup"]), x["period"], _pct(x["mean_before"]), _pct(x["mean_after"]),
                            _pts(x["subgroup_change"]), f"{_pts(x['ci'][0])} to {_pts(x['ci'][1])}", _q(x["q_value"]),
                            e(x["severity"])]) for x in rep["change_points"])
    joint = rep.get("joint_drift") or {}
    j_rows = "".join(rows([j["period"], e(j["status"]), _q(j["q_value"]), e(", ".join(j["contributing_dimensions"]) or "none"),
                           e(j["direction"]), f"{j['joint_effect']:.2f}"]) for j in joint.get("events", []))
    attr = "".join(f"<p>{e(a['explanation'])}</p>" for a in rep["subgroup_attribution"])
    val = rep.get("validation") or {}
    v_rows = "".join(rows([e(str(r.get("scenario"))), r.get("runs"), _pct(r.get("recall")), _pct(r.get("precision")),
                           _pct(r.get("false_alarm_rate")), r.get("mean_abs_delay") if r.get("mean_abs_delay") is not None else "—",
                           _pct(r.get("attribution_accuracy")) if r.get("attribution_accuracy") is not None else "—"])
                     for r in val.get("summary") or [])
    ds_rows = "".join(rows([e(s["name"]), e(str(s.get("license"))), e(str(s.get("records_used") or "—")),
                            e(str(s.get("dimension") or "")), f"<span class='url'>{e(str(s.get('url') or ''))}</span>"])
                      for s in rep["datasets"])
    summary = rep.get("summary") or {}
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{e(rep['title'])}</title>
<style>
body{{font:13px/1.5 "Segoe UI",system-ui,sans-serif;color:#0f172a;margin:28px auto;max-width:880px;padding:0 18px}}
h1{{font-size:21px;margin:0 0 2px}} h2{{font-size:15px;margin:22px 0 6px;border-bottom:1px solid #d6dde6;padding-bottom:3px}}
.kind{{display:inline-block;border:1px solid #94a3b8;border-radius:99px;padding:1px 10px;font-size:12px;margin:6px 0}}
table{{border-collapse:collapse;width:100%;font-size:12px}} th,td{{border-bottom:1px solid #e2e8f0;padding:4px 6px;text-align:left;vertical-align:top}}
th{{background:#f1f5f9}} .muted{{color:#475569}} .url{{word-break:break-all;font-size:11px}}
.bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #e2e8f0;margin-bottom:10px}}
button{{font:inherit;padding:6px 14px;border-radius:8px;border:1px solid #1d4ed8;background:#1d4ed8;color:#fff;cursor:pointer}}
@media print{{.bar{{display:none}} body{{margin:0}} h2{{break-after:avoid}} tr{{break-inside:avoid}}}}
</style></head><body>
<div class="bar"><button onclick="window.print()">Print / Save as PDF</button> <span class="muted">Choose “Save as PDF” as the printer.</span></div>
<h1>{e(rep['title'])}</h1>
<div class="muted">Generated {e(rep['generated_at'])} · software {e(rep['software_version'])}</div>
<div class="kind">{e(rep['data_kind_text'])}</div>
<p><b>{e(rep['subject'])}</b> · metrics from the {e(rep['metric_basis'])}</p>
<h2>Configuration</h2><pre class="muted" style="white-space:pre-wrap">{e(json.dumps(rep['configuration'], indent=1))}</pre>
<h2>Safety, fairness and factuality</h2><table>{head(['Dimension', 'Score', 'n', '95% CI', 'Note'])}{res}</table>
<h2>Behavioural trend</h2>{_svg_trend(rep['trend'], markers)}<p class="muted">{e(rep['trend'].get('note') or '')}</p>
<h2>Drift summary</h2>{''.join(f"<p><b>{k.capitalize()}:</b> {e(str(v))}</p>" for k, v in summary.items()) or "<p class='muted'>No statistically confirmed change in the selected data.</p>"}
{f"<p class='muted'>{e(rep['insufficient'])}</p>" if rep.get('insufficient') else ''}
<h2>Comparisons</h2>{f"<table>{head(['Item', 'Dimension', 'Matched n', 'Change', 'q / p', 'Test / note'])}{cmp_rows}</table>" if cmp_rows else "<p class='muted'>None for this selection.</p>"}
<h2>Confirmed change points</h2>{f"<table>{head(['Dimension', 'Subgroup', 'Period', 'Before', 'After', 'Change', '95% CI', 'q', 'Severity'])}{cp_rows}</table>" if cp_rows else "<p class='muted'>None.</p>"}
<h2>Joint behavioural drift (safety, fairness, factuality together)</h2>{f"<table>{head(['Period', 'Status', 'q', 'Contributing dimensions', 'Direction', 'Joint effect'])}{j_rows}</table>" if j_rows else f"<p class='muted'>{e(joint.get('note') or joint.get('status') or 'Not applicable to this data.')}</p>"}
<h2>Subgroup attribution</h2>{attr or "<p class='muted'>No confirmed event to attribute.</p>"}
<h2>Detector validation (synthetic, held-out seeds)</h2>{f"<table>{head(['Scenario', 'Runs', 'Recall', 'Precision', 'False-alarm rate', 'Mean |delay|', 'Attribution accuracy'])}{v_rows}</table><p class='muted'>{e(str(val.get('design') or ''))}</p>" if v_rows else "<p class='muted'>Validation results not generated yet (python -m app.cli validate).</p>"}
<h2>Data provenance</h2><table>{head(['Dataset', 'Licence', 'Records used', 'Dimension', 'Source'])}{ds_rows}</table>
<h2>Limitations</h2><ul>{''.join(f'<li>{e(x)}</li>' for x in rep['limitations'])}</ul>
</body></html>"""
