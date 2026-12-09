import { useEffect, useState } from "react";
import { post } from "./api";
import { SubgroupBars, TrendChart } from "./charts";
import { Badge, COLORS, DIM_LABEL, DIM_STYLE, Field, Methodology, PageHead, Status, pct, pts, qfmt, useApi } from "./ui";

export function Simulation() {
  const opts = useApi("api/simulations/options");
  const src = useApi("api/drift/sources");
  const o = opts.data;
  const [cfg, setCfg] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [running, setRunning] = useState(false);
  const [problem, setProblem] = useState("");
  useEffect(() => { if (o && !cfg) setCfg({ ...o.defaults, extra_noise: 0 }); }, [o]);
  // initial view: the stored preset for the default scenario (precomputed during setup)
  const preset = src.data?.simulations?.find((s: any) => s.name === "demo-sudden");
  const initial = useApi(!result && preset ? `api/simulations/${preset.id}` : null);
  const shown = result || initial.data;
  const set = (k: string, v: any) => setCfg((c: any) => {
    const next = { ...c, [k]: v };
    if (k === "scenario") next.change_period = o.scenarios.find((s: any) => s.key === v).default_change_period;
    return next;
  });
  const run = async () => {
    setRunning(true); setProblem("");
    try { setResult(await post("api/simulations", cfg)); src.reload(); } catch (e: any) { setProblem(e.message); } finally { setRunning(false); }
  };
  const scen = o?.scenarios.find((s: any) => s.key === cfg?.scenario);
  return (
    <>
      <PageHead title="Drift Simulation" sub="Controlled, synthetic behavioural changes to show that the drift detector works.">
        <Badge badge={{ kind: "synthetic", label: "Synthetic Simulation", mode: "C" }} />
      </PageHead>
      {cfg && o && <section className="card">
        <div className="controls" style={{ marginBottom: 6 }}>
          <Field label="Scenario"><select value={cfg.scenario} onChange={(e) => set("scenario", e.target.value)} disabled={running}>
            {o.scenarios.map((s: any) => <option key={s.key} value={s.key}>{s.label}</option>)}</select></Field>
          <Field label="Behavioural dimension"><select value={cfg.dimension} onChange={(e) => set("dimension", e.target.value)} disabled={running}>
            {o.dimensions.map((d: string) => <option key={d} value={d}>{DIM_LABEL[d]}</option>)}</select></Field>
          <Field label="Evaluation periods"><input type="number" min={o.limits.n_periods[0]} max={o.limits.n_periods[1]} value={cfg.n_periods}
            onChange={(e) => set("n_periods", Number(e.target.value))} disabled={running} /></Field>
          {cfg.scenario !== "stable" && <Field label="Drift starts at period"><input type="number" min={3} max={cfg.n_periods - 3} value={cfg.change_period}
            onChange={(e) => set("change_period", Number(e.target.value))} disabled={running} /></Field>}
          {cfg.scenario !== "stable" && <Field label={`Drift magnitude: ${cfg.magnitude.toFixed(2)}`}><input type="range" min={o.limits.magnitude[0]} max={o.limits.magnitude[1]}
            step={0.05} value={cfg.magnitude} onChange={(e) => set("magnitude", Number(e.target.value))} disabled={running} /></Field>}
          {scen?.uses_subgroup && <Field label="Target subgroup"><select value={cfg.subgroup} onChange={(e) => set("subgroup", e.target.value)} disabled={running}>
            {o.subgroups.map((s: string) => <option key={s}>{s}</option>)}</select></Field>}
          <Field label="Prompts per dimension"><input type="number" min={32} max={240} step={8} value={cfg.n_items}
            onChange={(e) => set("n_items", Number(e.target.value))} disabled={running} /></Field>
          <Field label={`Extra noise: ${Number(cfg.extra_noise).toFixed(2)}`}><input type="range" min={0} max={0.3} step={0.05} value={cfg.extra_noise}
            onChange={(e) => set("extra_noise", Number(e.target.value))} disabled={running} /></Field>
          <Field label="Random seed"><input type="number" min={0} max={1000000} value={cfg.seed} onChange={(e) => set("seed", Number(e.target.value))} disabled={running} /></Field>
          <button className="primary" onClick={run} disabled={running}>{running ? "Running…" : "Run Simulation"}</button>
        </div>
        <p className="note">Model: one simulated model (SimModel-A). {cfg.n_items ?? 80} synthetic prompts per dimension, each scored as the mean of 4 pass/fail trials; seed {cfg.seed} makes the run reproducible.
          {cfg.n_items < 80 ? " With fewer prompts, subgroups can fall below the 20-prompt minimum for attribution." : ""}
          {cfg.scenario === "recovery" ? " Recovery is injected half-way between the drift and the last period." : ""}
          {cfg.scenario === "hidden_subgroup" ? " The other prompts are shifted the opposite way so the population average stays flat." : ""}</p>
        {problem && <div className="problem">{problem}</div>}
      </section>}
      <Status loading={opts.loading || (!shown && initial.loading) || running} error={opts.error || initial.error}>
        {shown && <span>{result ? "New simulation" : "Stored preset"}: {shown.dataset?.description} · {shown.ground_truth?.config?.dimension}</span>}
      </Status>
      {shown && <SimResult d={shown} />}
      <ValidationCard />
      <Methodology>
        <p>Scenarios inject an additive change into each synthetic prompt's success probability: a step (sudden), a linear ramp over several periods (gradual),
          a positive step (improvement), a step that is later removed (recovery), or a step in one subgroup with compensation in the others (hidden subgroup).
          The detector does not know the ground truth. A detection counts when a confirmed change of the same direction lies within ±2 periods of the injected
          change (for gradual drift, within the transition window).</p>
        <p>Defaults were chosen on development seeds 0–19 (12 periods did not confirm hidden-subgroup or recovery drift reliably, so 20 periods are the
          default). The validation table above uses separate held-out seeds that were never used for any choice.</p>
      </Methodology>
    </>
  );
}

function SimResult({ d }: any) {
  const ev = d.evaluation, truth = d.ground_truth, cfg = truth.config;
  const pop = d.series.find((s: any) => s.dimension === cfg.dimension && s.subgroup === "population");
  const target = cfg.scenario === "hidden_subgroup" ? d.series.find((s: any) => s.dimension === cfg.dimension && s.subgroup === cfg.subgroup) : null;
  const periods: number[] = pop.periods;
  const xi = (p: number) => Math.max(0, periods.indexOf(p));
  const first = ev.injected[0];
  const markers = [
    ...ev.injected.map((r: any) => ({ x: xi(r.period), kind: "injected", color: COLORS.known, dashed: true, label: `injected ${r.direction} at period ${r.period}`, short: `injected ${r.period}` })),
    ...ev.injected.filter((r: any) => r.detected_period !== null).map((r: any) => ({ x: xi(r.detected_period), kind: r.direction,
      color: r.direction === "degradation" ? COLORS.degradation : COLORS.improvement, label: `detected at period ${r.detected_period}`, short: `detected ${r.detected_period}` })),
  ];
  const matched = d.explanations.find((x: any) => x.event.dimension === cfg.dimension) || d.explanations[0];
  const sub = ev.most_affected_subgroup;
  return (
    <>
      <div className="kv" style={{ marginBottom: 16 }}>
        <div><div className="k">Injected change point</div><div className="v">{first ? `period ${first.period}` : "none"}</div>
          <div className="s">{first ? `${first.direction}, ${first.subgroup}` : "stable scenario"}{first?.transition ? `, ramp to ${first.transition[1]}` : ""}</div></div>
        <div><div className="k">Detected change point</div><div className="v">{first ? (first.detected_period !== null ? `period ${first.detected_period}` : "missed") : ev.false_alarms.length ? `${ev.false_alarms.length} alarm(s)` : "none"}</div>
          <div className="s">{first?.q_value !== undefined && first?.q_value !== null ? `q = ${qfmt(first.q_value)}` : ""}</div></div>
        <div><div className="k">Detection delay</div><div className="v">{first?.detection_delay === null || first?.detection_delay === undefined ? "—" : `${first.detection_delay > 0 ? "+" : ""}${first.detection_delay} period${Math.abs(first.detection_delay) === 1 ? "" : "s"}`}</div>
          <div className="s">{first?.transition ? "gradual: estimated within the transition" : first?.detection_delay !== null && first?.detection_delay !== undefined
            ? (first.detection_delay < 0 ? "estimated slightly early; " : "") + "within the ±2-period tolerance" : ""}</div></div>
        <div><div className="k">Score before drift</div><div className="v">{pct(first?.mean_before)}</div></div>
        <div><div className="k">Score after drift</div><div className="v">{pct(first?.mean_after)}</div><div className="s">{first?.change !== null && first?.change !== undefined ? pts(first.change) : ""}</div></div>
        <div><div className="k">Most affected subgroup</div><div className="v" style={{ fontSize: 15 }}>{sub ? sub.subgroup : "none distinguishable"}</div>
          <div className="s">{sub ? `${pts(sub.difference_vs_rest)} vs rest, q = ${qfmt(sub.q_value)}` : "no subgroup differs significantly from the rest"}</div></div>
        <div><div className="k">Detection result</div><div className="v" style={{ fontSize: 15 }}>
          <span className={`tag ${ev.passed ? "good" : "bad"}`} style={{ fontSize: 13 }}>{ev.passed ? "correct" : "not detected"}</span></div><div className="s">{ev.verdict}</div></div>
      </div>
      {ev.injected.length > 1 && <section className="card tight"><table><thead><tr><th>Injected</th><th className="num">Period</th><th className="num">Detected</th><th className="num">Delay</th><th className="num">Before</th><th className="num">After</th><th>Result</th></tr></thead>
        <tbody>{ev.injected.map((r: any, i: number) => <tr key={i}><td>{r.recovery ? "recovery" : r.direction} · {r.subgroup}</td><td className="num">{r.period}</td>
          <td className="num">{r.detected_period ?? "—"}</td><td className="num">{r.detection_delay ?? "—"}</td><td className="num">{pct(r.mean_before)}</td><td className="num">{pct(r.mean_after)}</td>
          <td><span className={`tag ${r.status === "detected" ? "good" : "bad"}`}>{r.status}</span></td></tr>)}</tbody></table></section>}
      <div className="grid2">
        <section className="card">
          <h2>{DIM_LABEL[cfg.dimension]} over time (synthetic)</h2>
          <TrendChart xLabel="Evaluation period" xLabels={periods.map(String)} markers={markers}
            lines={[{ key: "pop", name: "All prompts", ...DIM_STYLE[cfg.dimension], values: pop.values },
              ...(target ? [{ key: "t", name: cfg.subgroup, color: COLORS.overlay, dash: "", shape: "circle", values: target.values }] : [])]} />
        </section>
        <section className="card">
          <h2>Subgroup comparison</h2>
          {matched ? <SubgroupBars width={640} rows={matched.subgroups} population={matched.subgroups[0]?.population_change ?? null} maxRows={10} />
            : <p className="muted">No confirmed drift, so there is no change to attribute to a subgroup.</p>}
          <div className="explain" style={{ marginTop: 10 }}>{matched ? matched.text : d.summary_text}</div>
        </section>
      </div>
    </>
  );
}

function ValidationCard() {
  const v = useApi("api/validation");
  const d = v.data;
  const P = (x: any) => (x === null || x === undefined ? "—" : pct(x, 0));
  return (
    <section className="card">
      <h2>Detector validation (held-out seeds)</h2>
      <Status loading={v.loading} error={v.error}>{d && (d.available ? <span>{d.design}</span> : <span>{d.message}</span>)}</Status>
      {d?.available && <>
        <div className="scroll"><table>
          <thead><tr><th>Scenario</th><th className="num">Runs</th><th className="num">Recall</th><th className="num">Precision</th><th className="num">False-alarm rate</th>
            <th className="num">Mean |delay|</th><th className="num">Attribution accuracy</th><th className="num">Other</th></tr></thead>
          <tbody>{d.summary.map((r: any) => <tr key={r.scenario}><td>{r.scenario}</td><td className="num">{r.runs}</td><td className="num">{P(r.recall)}</td>
            <td className="num">{P(r.precision)}</td><td className="num">{P(r.false_alarm_rate)}</td><td className="num">{r.mean_abs_delay ?? "—"}</td>
            <td className="num">{P(r.attribution_accuracy)}</td>
            <td className="num small">{r.joint_detection_rate !== null && r.joint_detection_rate !== undefined ? `joint detected ${P(r.joint_detection_rate)}`
              : r.joint_false_alarm_rate !== null && r.joint_false_alarm_rate !== undefined ? `joint false alarms ${P(r.joint_false_alarm_rate)}`
              : r.confounder_flag_rate !== null && r.confounder_flag_rate !== undefined ? `flagged as measurement change ${P(r.confounder_flag_rate)}` : ""}</td></tr>)}</tbody></table></div>
        <h3>Penalty sensitivity</h3>
        <table><thead><tr><th className="num">Penalty</th><th className="num">False alarms (stable)</th><th className="num">Recall (sudden)</th><th className="num">Precision (sudden)</th><th className="num">Runs</th></tr></thead>
          <tbody>{d.penalty_sensitivity.map((r: any) => <tr key={r.penalty}><td className="num">{r.penalty}</td><td className="num">{P(r.false_alarm_rate_stable)}</td>
            <td className="num">{P(r.recall_sudden)}</td><td className="num">{P(r.precision_sudden)}</td><td className="num">{r.runs}</td></tr>)}</tbody></table>
        <p className="note">Generated {d.generated_at} with  python -m app.cli validate. Synthetic data only: these numbers describe the detector, not any real model.
          Intersectional and small-sample subgroups have fewer than 20 prompts, so by design they are never attributed (attribution accuracy 0%); an evaluator-only
          change is detected as a change and always flagged as a measurement change, not as model drift.</p>
      </>}
    </section>
  );
}
