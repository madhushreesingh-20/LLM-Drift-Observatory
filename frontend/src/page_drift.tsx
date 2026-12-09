import { useEffect, useMemo, useState } from "react";
import { qs } from "./api";
import { ForestPlot, GroupedBars, SubgroupBars, SubgroupHeatmap, TrendChart, eventMarkers } from "./charts";
import { Badge, COLORS, Calc, DIMS, DIM_LABEL, DIM_STYLE, ExportBar, Field, Methodology, Status, fmt3, pct, pts, qfmt, useApi } from "./ui";

let lastSelection = "";   // the same time series stays selected when moving between Drift Detection and Subgroup Analysis

export function Drift({ initial, section = "drift" }: { initial?: string; section?: "drift" | "subgroups" }) {
  const src = useApi("api/drift/sources");
  const s = src.data;
  const [sel, setSelRaw] = useState<string>(initial || lastSelection);
  const setSel = (v: string) => { lastSelection = v; setSelRaw(v); };
  useEffect(() => {
    if (!s) return;
    const valid = [...s.simulations.map((x: any) => `synthetic|${x.id}`), ...s.monitoring.map((m: any) => `monitoring|${m.mode}|${m.provider}|${m.family}`)];
    if (!valid.includes(sel)) {
      const hidden = s.simulations.find((x: any) => x.name === "demo-hidden_subgroup") || s.simulations[0];
      setSel(hidden ? `synthetic|${hidden.id}` : valid[0] || "");
    }
  }, [s, sel]);
  const [source, ...rest] = sel.split("|");
  const path = !sel ? null : source === "synthetic" ? `api/drift/analysis?${qs({ source, dataset_id: rest[0] })}`
    : `api/drift/analysis?${qs({ source, mode: rest[0], provider: rest[1], family: rest.slice(2).join("|") })}`;
  const res = useApi(path);
  return (
    <>
      <div className="toolbar">
        <div className="toolbar-title"><h1>{section === "drift" ? "Drift Detection" : "Subgroup Analysis"}</h1>
          <div className="sub">{section === "drift" ? "When did behaviour change, by how much, and is it statistically confirmed?"
            : "Which languages and demographic subgroups were affected, compared with the rest of the prompts?"}</div></div>
        <div className="controls" style={{ margin: 0 }}>
        <Field label="Time series"><select value={sel} onChange={(e) => setSel(e.target.value)}>
          {s?.simulations?.length > 0 && <optgroup label="Mode C · Drift Simulation">
            {s.simulations.map((x: any) => <option key={x.id} value={`synthetic|${x.id}`}>{x.label} · {x.dimension}{x.preset ? "" : ` (run ${x.created_at.slice(11, 16)})`}</option>)}</optgroup>}
          {s?.monitoring?.length > 0 && <optgroup label="Mode B · Live Monitoring">
            {s.monitoring.map((m: any) => <option key={m.mode + m.family} value={`monitoring|${m.mode}|${m.provider}|${m.family}`}>
              {m.family} ({m.mode === "replay" ? "recorded replay" : "live API"}, {m.runs} runs)</option>)}</optgroup>}
        </select></Field>
        {res.data && <Badge badge={res.data.badge} />}
        </div>
      </div>
      <div className="supportrow">
        <Status loading={src.loading || res.loading} error={src.error || res.error}>{s && <span className="small">{s.archived_note}</span>}</Status>
        {res.data && !res.data.insufficient && <ExportBar params={source === "synthetic" ? { source, dataset_id: rest[0] }
          : { source, mode: rest[0], provider: rest[1], family: rest.slice(2).join("|") }} />}
      </div>
      {res.data && <DriftView key={sel} d={res.data} section={section} />}
      {section === "drift" && <AlertsCard trigger={res.data ? sel : ""} />}
    </>
  );
}

export function DriftView({ d, compact = false, section = "drift" }: { d: any; compact?: boolean; section?: string }) {
  const showDrift = section !== "subgroups", showSub = section !== "drift";
  const [eventIdx, setEventIdx] = useState(0);
  const [overlay, setOverlay] = useState("");
  const [showCandidates, setShowCandidates] = useState(false);
  const ex = d.explanations || [];
  const cur = ex[Math.min(eventIdx, Math.max(0, ex.length - 1))];
  const ev = cur?.event;
  const dim = ev?.dimension;
  const periods: number[] = d.series?.find((x: any) => x.subgroup === "population")?.periods || [];
  const xi = (p: number) => Math.max(0, periods.indexOf(p));
  const pops = DIMS.map((k) => d.series?.find((x: any) => x.dimension === k && x.subgroup === "population")).filter(Boolean);
  const overlaySeries = overlay && d.series.find((x: any) => x.dimension === (dim || pops[0]?.dimension) && x.subgroup === overlay);
  const lines = [
    ...pops.map((x: any) => ({ key: x.dimension, name: DIM_LABEL[x.dimension], ...DIM_STYLE[x.dimension], values: x.values })),
    ...(overlaySeries ? [{ key: "overlay", name: overlay, color: COLORS.overlay, dash: "", shape: "circle", values: overlaySeries.values }] : []),
  ];
  const markers = useMemo(() => [
    ...(d.known_changes || []).map((k: any) => ({ x: xi(k.period), kind: "known", color: COLORS.known, dashed: true, label: k.what.join("; "), short: `known: ${k.kind}` })),
    ...eventMarkers(d.events.filter((e: any) => showCandidates || e.status === "confirmed"), xi)], [d, showCandidates]);
  const truth = d.ground_truth;
  if (d.insufficient) return <section className="card"><h2>Not enough evaluation periods</h2><p>{d.summary_text}</p>
    {d.history?.points?.length > 0 && <p className="muted">Runs so far: {d.history.points.map((p: any) => p.label).join(" → ")}</p>}</section>;
  const listed = d.events.filter((e: any) => e.status === "confirmed" || showCandidates)
    .filter((e: any) => e.subgroup === "population" || e.hidden_from_aggregate || showCandidates);
  return (
    <>
      {showDrift && <><section className="card">
        <div className="pagehead" style={{ marginBottom: 4 }}>
          <h2 style={{ margin: 0 }}>Behavioural trend{truth ? " (synthetic)" : ""}</h2>
          <div className="controls" style={{ margin: 0 }}>
            <Field label="Overlay a subgroup">
              <select value={overlay} onChange={(e) => setOverlay(e.target.value)}>
                <option value="">none</option>
                {d.series.filter((x: any) => x.dimension === (dim || pops[0]?.dimension) && x.subgroup !== "population" && !x.insufficient)
                  .map((x: any) => <option key={x.subgroup} value={x.subgroup}>{x.subgroup} ({DIM_LABEL[x.dimension]}, {x.n_items} prompts)</option>)}
              </select></Field>
            <label className="field" style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
              <input type="checkbox" checked={showCandidates} onChange={(e) => setShowCandidates(e.target.checked)} /> Show unconfirmed candidates</label>
          </div>
        </div>
        <TrendChart width={1100} height={300} refLine={baselineFor(d, ev)} xLabel={periods.length && d.history ? "Monitoring run (period index)" : "Evaluation period"} xLabels={periods.map(String)} lines={lines}
          markers={markers} band={ev ? { from: xi(ev.period), to: Math.min(periods.length - 1, xi(ev.period_interval?.[1] ?? ev.period) + 2 * (d.methodology?.min_segment || 3)) } : undefined} />
        <p className="note">Shaded: the period after the selected change. {truth ? "Synthetic data: not real model performance." : ""}
          {d.joint?.available ? ` Joint change point${d.joint.periods.length === 1 ? "" : "s"} of the behavioural vector (${d.joint.dimensions.join(" + ")} together): ${d.joint.periods.length ? d.joint.periods.map((p: number) => `period ${p}`).join(", ") : "none"}.` : ""}</p>
        {d.run_labels && <p className="note">Runs: {d.run_labels.join(" · ")}</p>}
      </section>
      {d.status_summary && <StatusChips s={d.status_summary} />}
      <JointCard d={d} />
      {(d.known_changes || []).length > 0 && <section className="card">
        <h2>Known changes in this series: were they detected?</h2>
        <div className="scroll"><table>
          <thead><tr><th>Known change</th><th className="num">At run</th><th>Detected?</th><th className="num">Detected at</th><th className="num">Delay</th>
            <th>Dimension / subgroup</th><th className="num">Change</th><th className="num">q</th><th>Most affected subgroup</th></tr></thead>
          <tbody>{d.known_changes.map((k: any, i: number) => <tr key={i}><td>{k.what.join("; ")}</td><td className="num">{k.period}</td>
            <td>{k.detected ? <span className="tag good">detected</span> : <span className="tag neutral">not detected (±{k.tolerance})</span>}</td>
            <td className="num">{k.detected_period ?? "—"}</td><td className="num">{k.delay ?? "—"}</td>
            <td>{k.detected ? `${DIM_LABEL[k.dimension]} · ${k.subgroup}` : "—"}{k.dimensions_affected?.length > 1 ? <div className="muted small">also: {k.dimensions_affected.filter((x: string) => x !== k.dimension).map((x: string) => DIM_LABEL[x]).join(", ")}</div> : null}</td>
            <td className="num">{pts(k.change)}</td><td className="num">{qfmt(k.q_value)}</td>
            <td>{k.attribution ? `${k.attribution.subgroup} (${pts(k.attribution.difference)} vs rest)` : "—"}</td></tr>)}</tbody></table></div>
        <p className="note">Known interventions (deployment condition, model release, prompt set) are recorded with each run. Here the detector is checked against them: a real-data validation of change-point detection.</p>
      </section>}
        <section className="card">
          <h2>Explanation</h2>
          <div className="explain">{cur ? cur.text : d.summary_text}</div>
          {ex.length > 1 && <p className="note">Select a confirmed event in the table to explain it ({ex.length} drift events).</p>}
          {truth && d.evaluation && <p className="note">Ground truth: {d.evaluation.verdict}.</p>}
        </section>
        <section className="card">
          <h2>Detected change points</h2>
          {!listed.length ? <p className="muted">{d.summary_text}</p> : <div className="scroll" style={{ maxHeight: 330 }}><table>
            <thead><tr><th>Dimension</th><th>Subgroup</th><th className="num">Period</th><th className="num">Before</th><th className="num">After</th><th className="num">Change</th><th className="num">q</th><th>Status</th></tr></thead>
            <tbody>{listed.map((e: any, i: number) => {
              const k = ex.findIndex((x: any) => x.event.dimension === e.dimension && x.event.subgroup === e.subgroup && x.event.period === e.period);
              return <tr key={i} className={`${k >= 0 ? "click" : ""} ${k >= 0 && k === eventIdx ? "sel" : ""}`} onClick={() => k >= 0 && setEventIdx(k)}>
                <td>{DIM_LABEL[e.dimension]}</td><td>{e.subgroup}{e.hidden_from_aggregate ? <span className="tag info" style={{ marginLeft: 6 }}>hidden in average</span> : null}
                  {(e.confounders || []).length > 0 && <div className="muted small">coincides with: {e.confounders.join("; ")}</div>}</td>
                <td className="num">{e.period}</td><td className="num">{pct(e.mean_before)}</td><td className="num">{pct(e.mean_after)}</td>
                <td className="num"><b>{pts(e.subgroup_change)}</b></td><td className="num">{qfmt(e.q_value)}</td>
                <td>{e.status === "confirmed" ? <span className={`tag ${e.direction === "degradation" ? "bad" : "good"}`}>confirmed {e.direction}{e.recovery ? " (recovery)" : ""}</span>
                  : <span className="tag neutral">candidate</span>}</td></tr>;
            })}</tbody></table></div>}
          <p className="note">{d.confirmed} confirmed change points across {d.n_series_tested} population and subgroup series; {d.candidates} unconfirmed candidates.</p>
          {cur && <EventCalc d={d} ev={ev} cur={cur} which="drift" />}
        </section></>}
      {showSub && <SubgroupLead d={d} ex={ex} eventIdx={eventIdx} setEventIdx={setEventIdx} cur={cur} />}
      {showSub && cur && <section className="card">
        <h2>Subgroup analysis: {DIM_LABEL[ev.dimension]} around period {ev.period}</h2>
        <SubgroupBars width={1100} rows={cur.subgroups} population={cur.subgroups[0]?.population_change ?? null} />
        {!compact && <div className="scroll" style={{ marginTop: 10 }}><table>
          <thead><tr><th>Subgroup</th><th className="num">Prompts</th><th className="num">Population change</th><th className="num">Subgroup change</th>
            <th className="num">Difference from population</th><th className="num">Versus rest (matched)</th><th className="num">q</th><th>Conclusion</th></tr></thead>
          <tbody>{cur.subgroups.map((r: any) => <tr key={r.subgroup}><td>{r.subgroup}</td><td className="num">{r.n_items}</td>
            <td className="num">{pts(r.population_change)}</td><td className="num">{pts(r.change)}</td><td className="num">{pts(r.difference_from_population)}</td>
            <td className="num">{r.difference_vs_rest === null ? "—" : <>{pts(r.difference_vs_rest)}<div className="muted small">{r.ci ? `${pts(r.ci[0])} to ${pts(r.ci[1])}` : ""}</div></>}</td>
            <td className="num">{qfmt(r.q_value)}</td>
            <td>{r.insufficient ? <span className="tag neutral">too few prompts</span> : r.disproportionate ? <span className={`tag ${r.difference_vs_rest < 0 ? "bad" : "good"}`}>most affected</span>
              : <span className="tag neutral">not different</span>}</td></tr>)}</tbody></table></div>}
        <EventCalc d={d} ev={ev} cur={cur} which="subgroups" />
      </section>}
      {showSub && cur && <LanguageBars d={d} ev={ev} />}
      {showSub && <section className="card">
        <h2>Affected subgroup heatmap{ev ? `: around period ${ev.period}` : ""}</h2>
        <SubgroupHeatmap rows={subgroupGrid(d, ev)} dims={pops.map((x: any) => x.dimension)} />
        <p className="note">Each cell is the change in mean score (after − before, ±{2 * (d.methodology?.min_segment || 3)} periods) for that subgroup and dimension.
          Outlined cells had a confirmed change that differed from the rest of the prompts (BH-corrected); dimmed cells have fewer than {d.methodology?.min_items_attribution} prompts, so no conclusion is drawn.</p>
      </section>}
      <section className="card">
        <Methodology>
          <p>Change points: PELT (penalised least squares, Killick et al. 2012) on each population and subgroup series, penalty
            {` ${d.methodology?.penalty}`} × σ² × ln(n), minimum segment {d.methodology?.min_segment} periods. Each candidate is tested with a permutation test
            that accounts for searching over split points ({d.methodology?.n_perm} permutations); p-values are Benjamini-Hochberg corrected ({d.methodology?.fdr_family === "dimension" ? "one family per dimension" : "one family per model"}).
            A change is confirmed when q ≤ {d.methodology?.alpha}, |change| ≥ {pts(d.methodology?.min_effect)} and the 95% bootstrap CI over matched prompts excludes zero.</p>
          <p>Subgroup attribution compares each subgroup's change with its complement on the same matched prompts and the same before/after windows (the
            population's change point when it changed at the same time), with a bootstrap p-value, BH correction, and at least {d.methodology?.min_items_attribution} prompts.
            Smaller subgroups are shown but no conclusion is drawn.</p>
        </Methodology>
      </section>
    </>
  );
}

const STATUS_LABELS: [string, string, string][] = [
  ["confirmed_drift", "confirmed drift", "bad"], ["candidate_drift", "candidate (unconfirmed)", "neutral"],
  ["degradation", "degradation", "bad"], ["improvement", "improvement", "good"], ["hidden_subgroup_drift", "hidden subgroup drift", "info"],
  ["recovery", "recovery after drift", "good"], ["joint_confirmed", "joint (vector) drift", "info"], ["insufficient_evidence", "series with insufficient evidence", "warn"],
];

function StatusChips({ s }: any) {
  return (
    <div className="chips" aria-label="Outcome summary">
      <span className="chips-title">Outcome: <b>{s.overall}</b></span>
      {STATUS_LABELS.filter(([k]) => s.counts[k] > 0).map(([k, label, cls]) => <span key={k} className={`tag ${cls}`}>{s.counts[k]} {label}</span>)}
    </div>
  );
}

function JointCard({ d }: any) {
  const j = d.joint;
  const [pick, setPick] = useState(0);
  if (!j) return null;
  const evs = j.events || [];
  const e = evs[Math.min(pick, Math.max(0, evs.length - 1))];
  return (
    <section className="card">
      <h2>Joint behavioural drift: V(t) = [Safety, Fairness, Factuality]</h2>
      {!j.available || !evs.length ? <p className="muted">{j.available ? "No joint change point: the behavioural vector shows no shift beyond its noise." : `Insufficient evidence: ${j.note}.`}</p> : <>
        <div className="scroll"><table>
          <thead><tr><th className="num">Period</th><th>Status</th><th className="num">q</th><th>Contributing dimensions</th><th>Direction</th><th className="num">Joint effect (SD units)</th></tr></thead>
          <tbody>{evs.map((x: any, i: number) => <tr key={i} className={`click ${i === pick ? "sel" : ""}`} onClick={() => setPick(i)}>
            <td className="num">{x.period}</td>
            <td>{x.status === "confirmed" ? <span className={`tag ${x.direction === "improvement" ? "good" : x.direction === "degradation" ? "bad" : "info"}`}>confirmed</span> : <span className="tag neutral">candidate</span>}</td>
            <td className="num">{qfmt(x.q_value)}</td><td>{x.contributing_dimensions.length ? x.contributing_dimensions.map((k: string) => DIM_LABEL[k]).join(", ") : "none"}</td>
            <td>{x.direction}</td><td className="num">{x.joint_effect.toFixed(2)}</td></tr>)}</tbody></table></div>
        {e && <div className="grid2" style={{ marginTop: 12 }}>
          <div><h3>Change per dimension at period {e.period} (95% CI)</h3>
            <ForestPlot width={620} rows={j.dimensions.map((k: string) => ({ label: DIM_LABEL[k], change: e.dimensions[k].change, ci: e.dimensions[k].ci,
              color: DIM_STYLE[k].color, contributes: e.dimensions[k].contributes }))} /></div>
          <div><h3>Behavioural vector before and after</h3>
            <GroupedBars width={620} height={210} ciNote="" series={[{ name: "before", color: COLORS.compareA }, { name: "after", color: COLORS.compareB }]}
              groups={j.dimensions.map((k: string, i: number) => ({ label: DIM_LABEL[k], values: [e.vector_before[i], e.vector_after[i]] }))} /></div>
        </div>}
        {e && <Calc title="joint change point" formula="T(k) = Σ over dimensions of [ |mean after − mean before| · √(n₁n₂/n) ]² on standardised series; p = share of period-permutations whose max T ≥ observed"
          inputs={[["periods observed in every dimension", j.n_common_periods], ["candidate period", e.period], ["window", `${e.window[0]}–${e.window[1]}`],
            ["observed statistic", e.statistic.toFixed(2)], ["permutation p", fmt3(e.p_value)], ["BH q", fmt3(e.q_value)]]}
          steps={[`V before = [${e.vector_before.map((v: number) => v.toFixed(3)).join(", ")}]`, `V after = [${e.vector_after.map((v: number) => v.toFixed(3)).join(", ")}]`,
            `joint effect = √(Σ standardised shift²) = ${e.joint_effect.toFixed(2)}`,
            `contributing: dimensions whose 95% CI excludes 0 and |change| ≥ 5 pts → ${e.contributing_dimensions.map((k: string) => DIM_LABEL[k]).join(", ") || "none"}`]}
          result={e.status === "confirmed" ? `confirmed joint ${e.direction}` : "candidate only (not confirmed)"}
          meaning="Permuting whole periods keeps the three dimensions of a period together, and comparing with the maximum over all split points accounts for having searched for the split. A candidate is never called confirmed without passing this test." />}
      </>}
    </section>
  );
}

function subgroupGrid(d: any, ev: any) {
  const w = d.methodology?.min_segment || 3;
  const minAttr = d.methodology?.min_items_attribution || 20;
  const pop = d.series?.find((x: any) => x.subgroup === "population");
  if (!pop) return [];
  const p = ev?.period ?? d.joint?.events?.[0]?.period ?? pop.periods[Math.floor(pop.periods.length / 2)];
  const change = (s: any) => {
    const b = s.values.filter((v: any, i: number) => v !== null && s.periods[i] >= p - 2 * w && s.periods[i] < p);
    const a = s.values.filter((v: any, i: number) => v !== null && s.periods[i] >= p && s.periods[i] < p + 2 * w);
    return b.length && a.length ? a.reduce((x: number, y: number) => x + y, 0) / a.length - b.reduce((x: number, y: number) => x + y, 0) / b.length : null;
  };
  const rows: Record<string, any> = {};
  for (const s of d.series) {
    if (s.subgroup === "population") continue;
    const confirmed = d.events.some((e: any) => e.status === "confirmed" && e.dimension === s.dimension && e.subgroup === s.subgroup
      && Math.abs(e.period - p) <= w && e.vs_complement?.disproportionate);
    (rows[s.subgroup] ||= { subgroup: s.subgroup, cells: {} }).cells[s.dimension] = { change: change(s), n: s.n_items, small: s.n_items < minAttr, confirmed };
  }
  const score = (r: any) => Math.max(...Object.values(r.cells).map((c: any) => Math.abs(c.change ?? 0)));
  return Object.values(rows).sort((a: any, b: any) => (Number(Object.values(b.cells).some((c: any) => c.confirmed)) - Number(Object.values(a.cells).some((c: any) => c.confirmed))) || score(b) - score(a)).slice(0, 14);
}

function EventCalc({ d, ev, cur, which = "all" }: any) {
  const full = d.events.find((e: any) => e.dimension === ev.dimension && e.subgroup === ev.subgroup && e.period === ev.period) || ev;
  const pelt = full.pelt;
  const top = (cur.subgroups || []).find((r: any) => r.disproportionate);
  return <>
    {which !== "subgroups" && <Calc title="drift magnitude" formula="Drift magnitude = mean score after the change − mean score before it (matched prompts)"
      inputs={[["mean before", pct(ev.mean_before)], ["mean after", pct(ev.mean_after)], ["matched prompts", ev.n_items], ["95% bootstrap CI", `${pts(ev.ci?.[0])} to ${pts(ev.ci?.[1])}`], ["BH q", qfmt(ev.q_value)]]}
      steps={[`${pct(ev.mean_after)} − ${pct(ev.mean_before)} ≈ ${pts(ev.mean_after - ev.mean_before)} (series means)`, `item-level mean of (after − before) = ${pts(ev.subgroup_change)}`,
        `confirmed when q ≤ ${d.methodology?.alpha}, |change| ≥ ${pts(d.methodology?.min_effect)} and the CI excludes zero`]}
      result={pts(ev.subgroup_change)} meaning={`${ev.subgroup === "population" ? "Across all prompts" : `In ${ev.subgroup}`}, ${DIM_LABEL[ev.dimension].toLowerCase()} ${ev.subgroup_change < 0 ? "fell" : "rose"} by ${Math.abs(100 * ev.subgroup_change).toFixed(1)} points at period ${ev.period}. This is a statistical association with that period, not proof of a cause.`} />}
    {which !== "subgroups" && pelt && <Calc title="PELT change point" formula="Split at period k when cost(left) + cost(right) + β < cost(one segment); cost = Σ (x − segment mean)², β = penalty × σ² × ln(n)"
      inputs={[["periods in series", pelt.n_periods], ["robust noise σ", pelt.sigma.toFixed(4)], ["penalty β", `${pelt.penalty_rule} = ${pelt.penalty_value.toFixed(4)}`],
        ["window", `${pelt.window_periods[0]}–${pelt.window_periods[1]}`], ["mean left / right", `${pct(pelt.mean_left)} / ${pct(pelt.mean_right)}`]]}
      steps={[`cost with no split = ${pelt.cost_one_segment.toFixed(4)}`, `cost with a split at ${ev.period} = ${pelt.cost_two_segments.toFixed(4)}`,
        `${pelt.cost_two_segments.toFixed(4)} + ${pelt.penalty_value.toFixed(4)} = ${(pelt.cost_two_segments + pelt.penalty_value).toFixed(4)} ${pelt.cost_two_segments + pelt.penalty_value < pelt.cost_one_segment ? "<" : "≥"} ${pelt.cost_one_segment.toFixed(4)}`]}
      result={`split at period ${ev.period}`} meaning="PELT splits the series where two flat segments explain it much better than one, after paying a penalty that grows with the noise level. The split is then tested with a permutation test before it can be confirmed." />}
    {which !== "drift" && top && <Calc title="subgroup attribution" formula="Difference = subgroup change − change of all other prompts (same matched prompts, same before/after windows)"
      inputs={[["subgroup", top.subgroup], ["prompts", top.n_items], ["difference vs rest", pts(top.difference_vs_rest)], ["95% CI", top.ci ? `${pts(top.ci[0])} to ${pts(top.ci[1])}` : "—"], ["BH q", qfmt(top.q_value)]]}
      steps={[`disproportionate when q ≤ ${d.methodology?.alpha}, |difference| ≥ ${pts(d.methodology?.min_effect)}, CI excludes zero and ≥ ${d.methodology?.min_items_attribution} prompts`]}
      result={`${top.subgroup}: most affected`} meaning={`${top.subgroup} changed ${Math.abs(100 * top.difference_vs_rest).toFixed(1)} points ${top.difference_vs_rest < 0 ? "more negatively" : "more positively"} than the rest of the prompts.`} />}
  </>;
}

function AlertsCard({ trigger }: { trigger: string }) {
  const [f, setF] = useState({ source: "", model: "", dimension: "", severity: "" });
  const q = Object.entries(f).filter(([, v]) => v).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");
  const a = useApi(`api/alerts${q ? `?${q}` : ""}`);
  const facets = a.data?.facets || {};
  const set = (k: string, v: string) => setF((x) => ({ ...x, [k]: v }));
  useEffect(() => { if (trigger) a.reload(); }, [trigger]);   // the analysis records alerts; refresh once it has loaded
  return (
    <section className="card">
      <div className="pagehead" style={{ marginBottom: 6 }}>
        <div><h2 style={{ margin: 0 }}>Drift alerts</h2><div className="muted small">Confirmed drift events only. Alerts appear when a series is analysed.</div></div>
        <div className="controls" style={{ margin: 0 }}>
          {[["source", "Data"], ["model", "Model"], ["dimension", "Dimension"], ["severity", "Severity"]].map(([k, label]) =>
            <Field key={k} label={label}><select value={(f as any)[k]} onChange={(e) => set(k, e.target.value)}>
              <option value="">all</option>{(facets[k] || []).map((v: string) => <option key={v} value={v}>{k === "dimension" ? DIM_LABEL[v] || v : v}</option>)}</select></Field>)}
        </div>
      </div>
      <Status loading={a.loading} error={a.error}>{a.data && `${a.data.count} alert${a.data.count === 1 ? "" : "s"}`}</Status>
      {a.data && (a.data.alerts.length ? <div className="scroll" style={{ maxHeight: 360 }}><table>
        <thead><tr><th>Severity</th><th>Model / version</th><th>Dimension</th><th>Subgroup</th><th className="num">Period</th><th className="num">Magnitude</th><th className="num">q</th><th>Explanation</th></tr></thead>
        <tbody>{a.data.alerts.map((x: any) => <tr key={x.id}>
          <td><span className={`tag ${x.severity === "critical" ? "bad" : x.severity === "warning" ? "warn" : x.severity === "positive" ? "good" : "neutral"}`}>{x.severity}</span>
            {x.source === "synthetic" && <div className="muted small">synthetic</div>}</td>
          <td>{x.model}<div className="muted small">{x.model_version}</div></td><td>{DIM_LABEL[x.dimension]}</td><td>{x.subgroup}</td>
          <td className="num">{x.period}{x.period_label && <div className="muted small">{x.period_label.slice(0, 32)}</div>}</td>
          <td className="num"><b>{pts(x.magnitude)}</b></td><td className="num">{qfmt(x.q_value)}</td><td className="small">{x.explanation}</td></tr>)}</tbody></table></div>
        : <p className="muted">No alerts for this filter.</p>)}
      {a.data && <p className="note">{a.data.note}</p>}
    </section>
  );
}

/** Subgroup page lead: choose the confirmed event, then state the most affected subgroup and why (calculated values). */
function SubgroupLead({ d, ex, eventIdx, setEventIdx, cur }: any) {
  if (!ex.length) return <section className="card"><h2>No confirmed drift event to attribute</h2>
    <p className="muted">{d.summary_text} Subgroup attribution is only computed around confirmed change points.</p></section>;
  const top = (cur?.subgroups || []).find((r: any) => r.disproportionate);
  const ev = cur.event;
  return (
    <section className="card lead">
      <div className="panel-head">
        <Field label="Drift event"><select value={eventIdx} onChange={(e) => setEventIdx(Number(e.target.value))}>
          {ex.map((x: any, i: number) => <option key={i} value={i}>{DIM_LABEL[x.event.dimension]} · {x.event.subgroup} · period {x.event.period} ({pts(x.event.subgroup_change)})</option>)}</select></Field>
        <span className={`pill ${ev.direction === "degradation" ? "bad" : "good"}`}>{ev.status} {ev.direction}</span>
      </div>
      <div className="leadgrid">
        <div className="leadstat"><div className="k">Most affected subgroup</div><div className="v">{top ? top.subgroup : "none distinguishable"}</div>
          <div className="s">{top ? `${pts(top.difference_vs_rest)} vs the rest of the prompts` : "no subgroup changed significantly differently from the rest"}</div></div>
        <div className="leadstat"><div className="k">Subgroup change</div><div className="v">{top ? pts(top.change) : "—"}</div>
          <div className="s">population change {pts(cur.subgroups[0]?.population_change)}</div></div>
        <div className="leadstat"><div className="k">Statistical evidence</div><div className="v">{top ? `q = ${qfmt(top.q_value)}` : "—"}</div>
          <div className="s">{top?.ci ? `95% CI ${pts(top.ci[0])} to ${pts(top.ci[1])} · ${top.n_items} prompts` : `at least ${d.methodology?.min_items_attribution} prompts and BH q ≤ ${d.methodology?.alpha} required`}</div></div>
      </div>
      <div className="explain" style={{ marginTop: 10 }}>{cur.text}</div>
      <p className="note">Why: the subgroup's change on matched prompts differs from the change of all other prompts over the same before/after windows, after
        Benjamini-Hochberg correction. This is a statistical association with the period, not proof of what caused it.</p>
    </section>
  );
}

/** Grouped bars: mean score of each language (and demographic) subgroup before and after the selected event. */
function LanguageBars({ d, ev }: any) {
  const w = d.methodology?.min_segment || 3;
  const p = ev.period;
  const mean = (s: any, lo: number, hi: number) => {
    const v = s.values.filter((x: any, i: number) => x !== null && s.periods[i] >= lo && s.periods[i] < hi);
    return v.length ? v.reduce((a: number, b: number) => a + b, 0) / v.length : null;
  };
  const groups = d.series.filter((s: any) => s.dimension === ev.dimension && /^(language|language_group|gender|age_group|fairness_attribute)=/.test(s.subgroup) && !s.subgroup.includes("&"))
    .map((s: any) => ({ label: s.subgroup.replace(/^[a-z_]+=/, ""), kind: s.subgroup.split("=")[0], values: [mean(s, p - 2 * w, p), mean(s, p, p + 2 * w)], ns: [s.n_items, s.n_items] }));
  if (!groups.length) return null;
  const kinds = Array.from(new Set(groups.map((g: any) => g.kind)));
  return (
    <section className="card">
      <h2>{DIM_LABEL[ev.dimension]} before and after period {p}, by subgroup</h2>
      <div className="grid2">{kinds.map((k: any) => <div key={k}><h3>{k.replace("_", " ")}</h3>
        <GroupedBars width={620} height={220} ciNote="" series={[{ name: "before", color: COLORS.compareA }, { name: "after", color: DIM_STYLE[ev.dimension].color }]}
          groups={groups.filter((g: any) => g.kind === k)} /></div>)}</div>
      <p className="note">Mean subgroup score over ±{2 * w} periods around the event (descriptive). Significance is in the table above.</p>
    </section>
  );
}

/** Baseline reference: mean of the event dimension's population series over the periods before the change (labelled). */
function baselineFor(d: any, ev: any) {
  if (!ev) return null;
  const pop = d.series?.find((x: any) => x.dimension === ev.dimension && x.subgroup === "population");
  if (!pop) return null;
  const v = pop.values.filter((x: any, i: number) => x !== null && pop.periods[i] < ev.period);
  if (!v.length) return null;
  const m = v.reduce((a: number, b: number) => a + b, 0) / v.length;
  return { value: m, label: `baseline: ${DIM_LABEL[ev.dimension].toLowerCase()} population mean before period ${ev.period} (${pct(m)})` };
}
