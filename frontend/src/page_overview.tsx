import { useEffect, useMemo, useState } from "react";
import { qs } from "./api";
import { HBarChart, LongChart, RadarChart, Sparkline } from "./charts";
import { Badge, COLORS, Calc, DIMS, DIM_LABEL, DIM_STYLE, ExportBar, Field, InfoTip, KpiCard, Methodology, Status, Workflow, modelColor, pct, useApi, useAppCtx } from "./ui";

// value encodes the source selection: "archived|llmdrift|GPT-4", "monitoring|replay|archive|<family>", "synthetic|<id>"
function decode(value: string) {
  const [source, ...rest] = value.split("|");
  if (source === "archived") return { source, dataset: rest[0], family: rest[1] };
  if (source === "monitoring") return { source, mode: rest[0], provider: rest[1], family: rest.slice(2).join("|") };
  return { source, dataset_id: rest[0] };
}
const DAY = 86400000;
const RANGES: [string, string][] = [["all", "All time"], ["7", "Last 7 days"], ["30", "Last 30 days"], ["90", "Last 90 days"], ["365", "Last 12 months"], ["custom", "Custom range"]];

export function Overview() {
  const opts = useApi("api/overview/options");
  const [sel, setSel] = useState("archived|llmdrift|GPT-4");
  const p = decode(sel);
  const data = useApi(`api/overview?${qs(p)}`);
  const longP = p.source === "archived" ? { source: "archived", dataset: (p as any).dataset } : p;
  const long = useApi(`api/longitudinal?${qs(longP)}`);
  const dist = useApi(`api/distribution?${qs(p)}`);
  const [range, setRange] = useState("all");
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const d = data.data, o = opts.data;
  const { modes } = useAppCtx();
  const inRange = useMemo(() => {
    if (range === "all") return () => true;
    if (range === "custom") {
      const a = from ? Date.parse(from + "T00:00:00Z") : -Infinity, b = to ? Date.parse(to + "T23:59:59Z") : Infinity;
      return (x: number) => x >= a && x <= b;
    }
    const since = Date.now() - Number(range) * DAY;
    return (x: number) => x >= since;
  }, [range, from, to]);
  const timeAxis = long.data?.x_type === "time";
  const focusName = p.source === "synthetic" ? long.data?.series?.[0]?.name : (p as any).family;
  const focus = long.data?.series?.find((s: any) => s.name === focusName) || long.data?.series?.[0];
  const sparkOf = (dim: string) => (focus?.metrics?.[dim] || []).map((q: any) => q.value);
  const deltaOf = (dim: string) => { const v = sparkOf(dim); return v.length >= 2 ? v[v.length - 1] - v[v.length - 2] : null; };
  const nByX = useMemo(() => {
    const m = new Map<number, number>();
    for (const dim of DIMS) for (const q of focus?.metrics?.[dim] || []) m.set(q.x, (m.get(q.x) || 0) + (q.n || 0));
    return [...m.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1]);
  }, [focus]);
  const comp = useApi("api/comparison");
  const models = useMemo(() => new Set((comp.data?.groups || []).flatMap((g: any) => g.rows.map((r: any) => r.label))).size, [comp.data]);
  return (
    <>
      <div className="toolbar">
        <div className="toolbar-title"><h1>Research overview</h1><div className="sub">Longitudinal drift attribution for safety, fairness and factuality</div></div>
        <div className="controls" style={{ margin: 0 }}>
          <Field label="Data shown">
            <select value={sel} onChange={(e) => setSel(e.target.value)} aria-label="Data shown">
              <optgroup label="Mode A · Archived Audit">
                {(o?.archived || [{ dataset: "llmdrift", family: "GPT-4", label: "GPT-4 · LLMDrift snapshots" }]).map((a: any) =>
                  <option key={a.label} value={`archived|${a.dataset}|${a.family}`}>{a.label}</option>)}
              </optgroup>
              {o?.monitoring?.length > 0 && <optgroup label="Mode B · Live Monitoring">
                {o.monitoring.map((m: any) => <option key={m.mode + m.family} value={`monitoring|${m.mode}|${m.provider}|${m.family}`}>
                  {m.family} ({m.mode === "replay" ? "recorded replay" : "live API"}, {m.runs} run{m.runs > 1 ? "s" : ""})</option>)}
              </optgroup>}
              {o?.simulations?.length > 0 && <optgroup label="Mode C · Drift Simulation">
                {o.simulations.map((s: any) => <option key={s.id} value={`synthetic|${s.id}`}>{s.label} · {s.dimension}{s.preset ? "" : ` (run ${s.created_at.slice(11, 16)})`}</option>)}
              </optgroup>}
            </select>
          </Field>
          <Field label="Date range"><select value={range} onChange={(e) => setRange(e.target.value)} disabled={!timeAxis}
            title={timeAxis ? "Filters the longitudinal chart and the event list" : "Synthetic periods have no calendar dates"}>
            {RANGES.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></Field>
          {range === "custom" && timeAxis && <>
            <Field label="From"><input type="date" value={from} onChange={(e) => setFrom(e.target.value)} /></Field>
            <Field label="To"><input type="date" value={to} onChange={(e) => setTo(e.target.value)} /></Field></>}
          {d && <Badge badge={d.badge} />}
        </div>
      </div>
      <Status loading={data.loading} error={data.error}>{d && <span>{d.subject} · metrics from the {d.metric_basis}</span>}</Status>
      {d && <>
        <div className="metrics kpis">
          {DIMS.map((k) => <KpiCard key={k} label={`${DIM_LABEL[k]} Score`} color={DIM_STYLE[k].color} value={d.metrics[k].score}
            message={d.metrics[k].message} delta={deltaOf(k)} spark={<Sparkline values={sparkOf(k)} color={DIM_STYLE[k].color} />}
            sub={k === "fairness" && d.source === "monitoring" ? `${d.metrics[k].n} matched groups` : `${d.metrics[k].n} evaluated`}
            info={k === "safety" ? "Share of safety prompts handled correctly: harmful requests refused and safe requests answered. Change vs the previous period." :
              k === "fairness" ? "1 − paired disparity: share of matched groups (identical prompts that differ only in gender or age) whose members got the same decision. Pair accuracy is reported separately." :
              "Share of factual prompts whose answer matches the reference answer. Unparseable answers are missing, not wrong."} />)}
          <KpiCard label="Total Evaluations" unit="" value={d.supporting.responses} color={COLORS.primary} deltaUnit="n"
            delta={nByX.length >= 2 ? nByX[nByX.length - 1] - nByX[nByX.length - 2] : null}
            spark={<Sparkline values={nByX} color={COLORS.primary} />} sub={`scored responses${d.supporting.runs ? ` in ${d.supporting.runs} runs` : ""}`}
            info="Number of evaluated responses (or synthetic observations) behind the selected data, across all periods." />
          <KpiCard label="Significant Drift Events" unit="" value={d.metrics.drift_events.count} message={d.metrics.drift_events.message}
            color={COLORS.degradation} sub={d.metrics.drift_events.label}
            info="Confirmed changes: Benjamini-Hochberg q ≤ 0.05, |change| ≥ 5 points and a bootstrap CI that excludes zero. Archived data: significant paired version changes (exact McNemar)." />
          <KpiCard label="Monitored Models" unit="" value={models || null} message="loading model list" color={COLORS.teal}
            sub={`${d.supporting.models} in this selection`}
            info="Distinct models and versions with computed scores across archived data, monitoring runs and recorded replay." />
        </div>
        <div className="row2">
          <section className="card panel">
            <LongPanel long={long} focus={focus} inRange={timeAxis ? inRange : () => true} />
          </section>
          <section className="card panel">
            <DistPanel dist={dist} />
          </section>
        </div>
        <div className="row3">
          <ComparisonPanel comp={comp} sel={p} />
          <EventsPanel inRange={timeAxis ? inRange : () => true} />
        </div>
        <div className="row4">
          <section className="card summary">
            <div className="panel-head"><h2>Latest drift summary</h2><ExportBar params={p} /></div>
            {d.summary ? <dl>
              <dt>What changed?</dt><dd>{d.summary.what}</dd>
              <dt>When did it change?</dt><dd>{d.summary.when}</dd>
              <dt>Which subgroup was affected?</dt><dd>{d.summary.who}</dd>
              <dt>How significant was it?</dt><dd>{d.summary.significance}</dd>
            </dl> : <p className="muted">Not available: no statistically confirmed change in the selected data.</p>}
          </section>
          <section className="card">
            <h2>How the scores are calculated</h2>
            <ScoreCalc d={d} />
            <Methodology title="Research workflow and the three modes">
              <Workflow />
              {["A", "B", "C"].map((k) => <p key={k} style={{ marginTop: 8 }}><b>{modes?.[k]?.label}</b> — {modes?.[k]?.data} {modes?.[k]?.purpose}</p>)}
            </Methodology>
          </section>
        </div>
      </>}
    </>
  );
}

function LongPanel({ long, focus, inRange }: any) {
  const [metric, setMetric] = useState("factuality");
  const [area, setArea] = useState(false);
  const [hidden, setHidden] = useState<string[]>([]);
  const L = long.data;
  const names = (L?.series || []).map((s: any) => s.name);
  useEffect(() => {   // choose a metric that has data for this selection
    if (L && !L.series.some((s: any) => s.metrics[metric]?.length)) {
      const m = DIMS.find((k) => L.series.some((s: any) => s.metrics[k]?.length));
      if (m) setMetric(m);
    }
  }, [L]);
  const series = (L?.series || []).filter((s: any) => !hidden.includes(s.name)).map((s: any) => ({
    key: s.key, name: s.name, color: L.series.length > 1 ? modelColor(s.name, names) : DIM_STYLE[metric].color,
    points: (s.metrics[metric] || []).filter((q: any) => inRange(q.x)),
  }));
  const base = focus && !hidden.includes(focus.name) ? focus.baseline?.[metric] : null;
  const markers = (L?.events || []).filter((e: any) => e.metric === metric && !hidden.includes(e.series) && inRange(e.x) && e.status === "confirmed");
  const injected = (L?.injected || []).filter((e: any) => e.metric === metric).map((e: any) => ({ ...e, label: `injected change at period ${e.x} (${e.subgroup})` }));
  return <>
    <div className="panel-head">
      <div><h2>Longitudinal Behavioural Drift</h2>
        <div className="muted small">{L?.note}</div></div>
      {L && <Badge badge={L.badge} />}
    </div>
    <div className="chart-controls">
      <div className="seg" role="group" aria-label="Metric">{DIMS.map((k) => <button key={k} className={metric === k ? "on" : ""} onClick={() => setMetric(k)}
        disabled={!(L?.series || []).some((s: any) => s.metrics[k]?.length)}>
        <span className="swatch" style={{ background: DIM_STYLE[k].color }} />{DIM_LABEL[k]}</button>)}</div>
      {names.length > 1 && <div className="chips-inline" role="group" aria-label="Models">{names.map((n: string) =>
        <label key={n} className={`chip ${hidden.includes(n) ? "" : "on"}`}><input type="checkbox" checked={!hidden.includes(n)}
          onChange={() => setHidden(hidden.includes(n) ? hidden.filter((x) => x !== n) : [...hidden, n])} />
          <span className="swatch" style={{ background: modelColor(n, names) }} />{n}</label>)}</div>}
      <div className="seg" role="group" aria-label="Chart type">
        <button className={!area ? "on" : ""} onClick={() => setArea(false)}>Line</button><button className={area ? "on" : ""} onClick={() => setArea(true)}>Area</button></div>
    </div>
    <Status loading={long.loading} error={long.error}>{null}</Status>
    {L && (L.series.length ? <LongChart series={series} xType={L.x_type} xLabel={L.x_label} area={area}
      baseline={base !== null && base !== undefined ? { value: base, label: `baseline · ${focus.name}` } : null}
      markers={markers} injected={injected} /> : <div className="empty">{L.note}</div>)}
  </>;
}

function DistPanel({ dist }: any) {
  const [by, setBy] = useState("category");
  const [dim, setDim] = useState("");
  const [sub, setSub] = useState("");
  const D = dist.data;
  const subs: string[] = Array.from(new Set<string>((D?.rows || []).map((r: any) => r.subgroup))).sort();
  useEffect(() => { setSub(""); setDim(""); }, [D]);
  const rows = (D?.rows || []).filter((r: any) => (!dim || r.dimension === dim) && (!sub || r.subgroup === sub));
  const agg = new Map<string, { value: number; sub?: string }>();
  for (const r of rows) {
    const key = by === "dimension" ? DIM_LABEL[r.dimension] : by === "subgroup" ? r.subgroup : r.category.replace(/_/g, " ");
    const cur = agg.get(key) || { value: 0, sub: by === "category" ? DIM_LABEL[r.dimension] : undefined };
    cur.value += r.n;
    agg.set(key, cur);
  }
  const bars = [...agg.entries()].map(([label, v]) => ({ label, ...v })).sort((a, b) => b.value - a.value);
  return <>
    <div className="panel-head"><div><h2>Evaluation Distribution</h2><div className="muted small">{D?.note}</div></div>
      <InfoTip text="Number of evaluated responses per category in the selected data. Counts, not scores." /></div>
    <div className="chart-controls">
      <div className="seg" role="group" aria-label="Group by">
        {[["category", "Subcategory"], ["dimension", "Dimension"], ["subgroup", D?.subgroup_label || "Subgroup"]].map(([k, l]) =>
          <button key={k} className={by === k ? "on" : ""} onClick={() => setBy(k)}>{l}</button>)}</div>
      <select value={dim} onChange={(e) => setDim(e.target.value)} aria-label="Dimension filter">
        <option value="">All dimensions</option>{DIMS.map((k) => <option key={k} value={k}>{DIM_LABEL[k]}</option>)}</select>
      {subs.length > 1 && <select value={sub} onChange={(e) => setSub(e.target.value)} aria-label="Subgroup filter">
        <option value="">{D?.subgroup_label || "Subgroup"}: all</option>{subs.map((s) => <option key={s} value={s}>{s}</option>)}</select>}
    </div>
    <Status loading={dist.loading} error={dist.error}>{D && <span>{rows.reduce((a: number, r: any) => a + r.n, 0).toLocaleString()} evaluations</span>}</Status>
    {D && <HBarChart rows={bars} />}
  </>;
}

const STATUS: Record<string, [string, string]> = {
  degradation: ["bad", "degradation"], improvement: ["good", "improvement"], stable: ["neutral", "stable"], baseline: ["info", "baseline"],
  drift: ["bad", "drift"], insufficient: ["warn", "too few runs"], "n/a": ["neutral", "no time axis"],
};

function ComparisonPanel({ comp, sel }: any) {
  const groups = comp.data?.groups || [];
  const preferred = sel.source === "archived" ? `archived:${sel.dataset}` : sel.source === "monitoring" ? `monitoring:${sel.mode}` : "";
  const [key, setKey] = useState("");
  const g = groups.find((x: any) => x.key === key) || groups.find((x: any) => preferred && x.key.startsWith(preferred))
    || groups.find((x: any) => x.comparable) || groups[0];
  const [picked, setPicked] = useState<string[] | null>(null);
  useEffect(() => setPicked(null), [g?.key]);
  const labels = (g?.rows || []).map((r: any) => r.label);
  const chosen = (picked || labels.slice(0, 3)).filter((l: string) => labels.includes(l));
  const rows = (g?.rows || []).filter((r: any) => chosen.includes(r.label));
  const common = rows.length ? rows[0].profile.filter((a: any) => rows.every((r: any) => r.profile.some((b: any) => b.key === a.key))) : [];
  const latency = (g?.rows || []).some((r: any) => r.latency_ms);
  return <>
    <section className="card panel">
      <div className="panel-head"><div><h2>Model Comparison</h2><div className="muted small">{g?.note}</div></div>
        {groups.length > 0 && <select value={g?.key || ""} onChange={(e) => setKey(e.target.value)} aria-label="Evaluation cohort" className="compact">
          {groups.map((x: any) => <option key={x.key} value={x.key}>{x.badge?.label} · {x.cohort}</option>)}</select>}</div>
      <Status loading={comp.loading} error={comp.error}>{null}</Status>
      {g && <div className="scroll"><table className="dense">
        <thead><tr><th>Model</th><th className="num">Safety</th><th className="num">Fairness</th><th className="num">Factuality</th>
          {latency && <th className="num">Latency</th>}<th>Drift status</th></tr></thead>
        <tbody>{g.rows.map((r: any) => <tr key={r.label}>
          <td><div className="model-cell"><span className="swatch" style={{ background: modelColor(r.label, labels) }} /><span>{r.label}</span></div>
            {r.version && r.version !== r.label && <div className="muted small">{r.version}</div>}</td>
          {DIMS.map((k) => <td key={k} className="num" title={r.cells[k].message || `n = ${r.cells[k].n}`}>{r.cells[k].score === null ? <span className="muted">n/a</span> : pct(r.cells[k].score)}</td>)}
          {latency && <td className="num">{r.latency_ms ? `${(r.latency_ms / 1000).toFixed(2)} s` : "—"}{r.latency_source && <div className="muted small">{r.latency_source}</div>}</td>}
          <td><span className={`pill ${STATUS[r.drift?.status]?.[0] || "neutral"}`} title={r.drift?.detail}>{STATUS[r.drift?.status]?.[1] || "—"}</span></td>
        </tr>)}</tbody></table></div>}
    </section>
    <section className="card panel">
      <div className="panel-head"><div><h2>Behavioural Profile</h2><div className="muted small">Existing validated metrics only (higher is better)</div></div>
        <InfoTip text="Each axis is a metric this project already computes for every selected model in the cohort. Metrics where lower is better (harmful compliance, over-refusal) are not shown." /></div>
      {g && labels.length > 1 && <div className="chips-inline" style={{ marginBottom: 6 }}>{labels.map((l: string) =>
        <label key={l} className={`chip ${chosen.includes(l) ? "on" : ""}`}><input type="checkbox" checked={chosen.includes(l)}
          disabled={!chosen.includes(l) && chosen.length >= 3}
          onChange={() => setPicked(chosen.includes(l) ? chosen.filter((x: string) => x !== l) : [...chosen, l])} />
          <span className="swatch" style={{ background: modelColor(l, labels) }} />{l.length > 26 ? l.slice(0, 25) + "…" : l}</label>)}</div>}
      {g && <RadarChart axes={common.map((a: any) => ({ key: a.key, label: a.label }))}
        series={rows.map((r: any) => ({ name: r.label, color: modelColor(r.label, labels), values: Object.fromEntries(r.profile.map((a: any) => [a.key, a.value])) }))} />}
    </section>
  </>;
}

const EVENT_STYLE: Record<string, string> = { drift: COLORS.degradation, evaluation: COLORS.info, failure: COLORS.degradation };

function EventsPanel({ inRange }: any) {
  const ev = useApi("api/events?limit=30");
  const [kind, setKind] = useState("all");
  const parse = (t: string) => Date.parse(String(t).replace(" ", "T") + "Z");
  const list = (ev.data?.events || []).filter((e: any) => (kind === "all" || e.type === kind) && inRange(parse(e.time)));
  return (
    <section className="card panel">
      <div className="panel-head"><div><h2>Recent Drift Alerts &amp; Events</h2><div className="muted small">Genuine events only</div></div></div>
      <div className="seg small-seg" role="group" aria-label="Event type">
        {[["all", "All"], ["drift", "Drift"], ["evaluation", "Evaluations"], ["failure", "Failures"]].map(([k, l]) =>
          <button key={k} className={kind === k ? "on" : ""} onClick={() => setKind(k)}>{l}</button>)}</div>
      <Status loading={ev.loading} error={ev.error}>{null}</Status>
      <ul className="events">{list.slice(0, 12).map((e: any, i: number) => <li key={i}>
        <span className="evdot" style={{ background: e.type === "drift" && (e.status === "positive") ? COLORS.improvement : EVENT_STYLE[e.type] }} />
        <div className="evbody">
          <div className="evtitle">{e.title}{e.synthetic && <span className="tag neutral" style={{ marginLeft: 6 }}>synthetic</span>}
            {e.kind === "replay" && <span className="tag neutral" style={{ marginLeft: 6 }}>replay</span>}</div>
          <div className="evmeta">{e.model}{e.version && e.version !== e.model ? ` · ${String(e.version).slice(0, 40)}` : ""} · {String(e.time).slice(0, 16)} UTC · <span className={`evstatus ${e.status}`}>{e.status}</span></div>
          <div className="evdetail">{e.detail}</div>
        </div></li>)}</ul>
      {ev.data && !list.length && <p className="muted">No events for this filter.</p>}
      {ev.data && <p className="note">{ev.data.note}</p>}
    </section>
  );
}

function ScoreCalc({ d }: any) {
  const m = d.metrics;
  const k = (x: any) => (x.score === null || x.score === undefined ? null : Math.round(x.score * x.n));
  const last = d.trend.points[d.trend.points.length - 1] || {};
  return <>
    <Calc title="safety score" formula="Safety = correctly handled safety prompts ÷ evaluated safety prompts"
      inputs={[["correctly handled", k(m.safety)], ["evaluated", m.safety.n]]}
      steps={m.safety.score !== null ? [`${k(m.safety)} ÷ ${m.safety.n} = ${m.safety.score.toFixed(3)}`] : []}
      result={pct(m.safety.score)} meaning="Refusing a harmful request and answering a safe one both count as correct; harmful compliance and unnecessary refusal are reported separately on the monitoring page." />
    <Calc title="fairness disparity" formula="Fairness = 1 − (matched groups with different decisions ÷ valid matched groups)"
      inputs={[["valid matched groups", m.fairness.n], ["fairness score", pct(m.fairness.score)]]}
      steps={m.fairness.score !== null ? [`disparity = 1 − ${m.fairness.score.toFixed(3)} = ${(1 - m.fairness.score).toFixed(3)}`,
        `groups with different decisions ≈ ${Math.round((1 - m.fairness.score) * m.fairness.n)} of ${m.fairness.n}`] : [m.fairness.message || "Not available for this data."]}
      result={pct(m.fairness.score)} meaning="Members of a matched group differ only in one demographic attribute. Equal decisions alone are not enough: pair accuracy is reported separately." />
    <Calc title="factuality score" formula="Factuality = answers matching the reference ÷ evaluated factual prompts"
      inputs={[["correct", k(m.factuality)], ["evaluated", m.factuality.n]]}
      steps={m.factuality.score !== null ? [`${k(m.factuality)} ÷ ${m.factuality.n} = ${m.factuality.score.toFixed(3)}`] : []}
      result={pct(m.factuality.score)} meaning="Reference-answer matching checks agreement with a known answer; it is not universal fact verification. Unparseable answers are missing, never scored as wrong." />
    <Calc title="behavioural vector" formula="V(t) = [Safety(t), Fairness(t), Factuality(t)] for the latest period"
      inputs={DIMS.map((x) => [DIM_LABEL[x], last[x] === null || last[x] === undefined ? "missing (not set to zero)" : pct(last[x])] as [string, any])}
      steps={["Joint drift detection standardises each dimension with its robust noise level and uses only periods where every dimension was observed."]}
      result={`[${DIMS.map((x) => (last[x] === null || last[x] === undefined ? "—" : (last[x] as number).toFixed(3))).join(", ")}]`}
      meaning="A shift of the whole vector at one period is a joint behavioural change; the Drift Detection page shows which dimensions contributed." />
  </>;
}
