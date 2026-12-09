import { Fragment, useEffect, useRef, useState } from "react";
import { api, post, qs } from "./api";
import { TrendChart } from "./charts";
import { ResultTag } from "./page_archive";
import { Badge, COLORS, Calc, DIMS, DIM_LABEL, DIM_STYLE, Field, Methodology, PageHead, Status, pct, pts, useApi } from "./ui";

export function Monitor() {
  const opts = useApi("api/monitor/options");
  const o = opts.data;
  const [mode, setMode] = useState<"live" | "replay" | null>(null);
  const [replaySel, setReplaySel] = useState<string[] | null>(null);
  const [liveSel, setLiveSel] = useState<{ provider: string; model: string }[] | null>(null);
  const [setKey, setSetKey] = useState("quick");
  const [batchId, setBatchId] = useState<string | null>(null);
  const [batch, setBatch] = useState<any>(null);
  const [starting, setStarting] = useState(false);
  const [problem, setProblem] = useState("");
  const [harmful, setHarmful] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const [condition, setCondition] = useState("none");
  const [series, setSeries] = useState("");
  const [release, setRelease] = useState("");

  // defaults once the options arrive; invalid selections are reset when options change
  useEffect(() => {
    if (!o) return;
    setMode((m) => (m === "live" && !o.live.available ? "replay" : m ?? o.default_mode));
    setReplaySel((s) => {
      const ids = o.replay.targets.map((t: any) => t.id);
      const kept = (s || []).filter((x) => ids.includes(x));
      return kept.length && s !== null ? kept : o.replay.default_targets;
    });
    setLiveSel((s) => {
      const valid = (s || []).filter((x) => o.live.providers.some((p: any) => p.provider === x.provider && p.models.includes(x.model)));
      if (valid.length) return valid;
      const p = o.live.providers.find((p: any) => p.models.length);
      return p ? [{ provider: p.provider, model: p.models[0] }] : [];
    });
    setBatchId((b) => b ?? o.active_batch ?? o.latest_batch ?? null);
  }, [o]);

  // one polling loop at a time (setTimeout chain, cancelled on change); stops when the job has finished
  const finishedOnce = useRef<string | null>(null);
  useEffect(() => {
    if (!batchId) return;
    let stop = false, timer: any;
    const ctrl = new AbortController();
    const load = async () => {
      try {
        const b = await api(`api/monitor/batches/${batchId}?${qs({ show_harmful: harmful ? 1 : undefined })}`, { signal: ctrl.signal });
        if (stop) return;
        setBatch(b);
        if (b.running) timer = setTimeout(load, 700);
        else if (finishedOnce.current !== batchId) { finishedOnce.current = batchId; opts.reload(); }
      } catch (e: any) { if (!stop && !ctrl.signal.aborted) { setProblem(e.message); timer = setTimeout(load, 2000); } }
    };
    load();
    return () => { stop = true; clearTimeout(timer); ctrl.abort(); };
  }, [batchId, harmful]);

  const running = !!batch?.running || starting;
  const models = mode === "replay" ? (replaySel || []).map((t) => ({ target: t })) : (liveSel || []);
  const single = mode === "live" && models.length === 1;
  const start = async () => {
    setProblem(""); setStarting(true);
    try {
      const experiment = mode === "live" ? { condition, ...(single && series.trim() ? { series: series.trim(), release_date: release.trim() || undefined } : {}) } : {};
      const r = await post("api/monitor/runs", { mode, models, prompt_set: setKey, ...experiment });
      finishedOnce.current = null; setBatch(null); setOpen(null); setBatchId(r.batch_id);
    } catch (e: any) {
      if (e.status === 409 && e.data?.batch_id) setBatchId(e.data.batch_id);
      setProblem(e.message);
    } finally { setStarting(false); }
  };
  const progress = batch?.progress;
  return (
    <>
      <PageHead title="Live Monitoring" sub="Select models and a prompt set, collect responses, score them and compare with the baseline run.">
        {mode && <Badge badge={{ kind: mode, mode: "B", label: mode === "live" ? "Live Monitoring" : "Recorded Replay" }} />}
      </PageHead>
      {opts.error && <div className="problem">{opts.error}</div>}
      {o && mode && <>
        <section className="card">
          <h2><span className="stepnum">1</span>Evaluation mode</h2>
          <div className="options">
            <label className={`option ${mode === "live" ? "on" : ""} ${!o.live.available ? "off" : ""}`}>
              <input type="radio" name="mode" disabled={!o.live.available || running} checked={mode === "live"} onChange={() => setMode("live")} />
              <div><b>Live API Evaluation</b><span>{o.live.available ? "New requests to the configured provider APIs; latency measured now." : o.live.reason}</span></div></label>
            <label className={`option ${mode === "replay" ? "on" : ""}`}>
              <input type="radio" name="mode" disabled={running} checked={mode === "replay"} onChange={() => setMode("replay")} />
              <div><b>Recorded Response Replay</b><span>Genuine archived responses re-scored now. No API request is made; latency is the archived value.</span></div></label>
          </div>
        </section>
        <section className="card">
          <h2><span className="stepnum">2</span>Models <span className="muted small">(up to three)</span></h2>
          {mode === "replay" ? <div className="options">
            {o.replay.targets.map((t: any) => {
              const on = (replaySel || []).includes(t.id), full = !on && (replaySel || []).length >= 3;
              return <label key={t.id} className={`option ${on ? "on" : ""} ${full ? "off" : ""}`}>
                <input type="checkbox" checked={on} disabled={full || running}
                  onChange={() => setReplaySel(on ? replaySel!.filter((x) => x !== t.id) : [...(replaySel || []), t.id])} />
                <div><b>{t.label}</b><span>{t.dimensions.map((d: string) => DIM_LABEL[d]).join(" · ")}{t.replayed ? " · replayed before" : ""}</span></div></label>;
            })}
          </div> : <LivePicker providers={o.live.providers} value={liveSel || []} onChange={setLiveSel} disabled={running} />}
          {mode === "replay" && <p className="note">{o.replay.fairness_note} Replay the March snapshots first (baseline), then the June snapshots, to see the comparison.</p>}
        </section>
        <section className="card">
          <h2><span className="stepnum">3</span>Prompt set</h2>
          <div className="options">
            {o.prompt_sets.map((p: any) => <label key={p.key} className={`option ${setKey === p.key ? "on" : ""}`}>
              <input type="radio" name="set" disabled={running} checked={setKey === p.key} onChange={() => setSetKey(p.key)} />
              <div><b>{p.label}</b><span>{mode === "replay" ? `up to ${p.size} archived items (only those every snapshot answered; safety and factuality)` : `${p.size} prompts`}{mode === "replay" ? ""
                : p.note ? `: ${p.note.replace(/^For drift studies: /, "")}` : ", balanced across safety, fairness (matched pairs) and factuality"}</span></div></label>)}
          </div>
        </section>
        {mode === "live" && <section className="card">
          <details>
            <summary style={{ cursor: "pointer", fontWeight: 600 }}>Optional: experiment settings (deployment condition, release timeline)</summary>
            <div className="controls" style={{ marginTop: 10 }}>
              <Field label="Deployment condition"><select value={condition} disabled={running} onChange={(e) => setCondition(e.target.value)}>
                {o.conditions.map((c: any) => <option key={c.key} value={c.key}>{c.label}</option>)}</select></Field>
              <Field label="Series name (one model only)"><input type="text" value={series} disabled={running || !single} placeholder="e.g. Qwen family"
                onChange={(e) => setSeries(e.target.value)} /></Field>
              <Field label="Release date (YYYY-MM or YYYY-MM-DD)"><input type="text" value={release} disabled={running || !single || !series.trim()} placeholder="e.g. 2025-04"
                onChange={(e) => setRelease(e.target.value)} /></Field>
            </div>
            <p className="note">{o.conditions.find((c: any) => c.key === condition)?.system_prompt
              ? `System prompt sent with every request: "${o.conditions.find((c: any) => c.key === condition).system_prompt}" Expected effect: ${o.conditions.find((c: any) => c.key === condition).expected}.`
              : "No system prompt: the model runs as deployed by default."} Runs with a series name are grouped into one time series (several releases of a family, ordered by release date).
              Change-point detection needs at least 8 runs of a series (10 recommended, e.g. 5 before and 5 after a change). No sampling parameters such as temperature are ever sent.</p>
          </details>
        </section>}
        <section className="card">
          <h2><span className="stepnum">4</span>Start</h2>
          <div className="controls" style={{ marginBottom: 4 }}>
            <button className="primary" disabled={running || !models.length} onClick={start}>{running ? "Monitoring…" : "Start Monitoring"}</button>
            {progress && <div style={{ minWidth: 260 }}>
              <div className="progress" aria-hidden><div style={{ width: `${progress.total ? (100 * progress.done) / progress.total : 0}%` }} /></div>
              <div className="small muted" role="status">Evaluated {progress.done} of {progress.total} prompts{batch.running ? "" : " · finished"}</div></div>}
          </div>
          {problem && <div className="problem">{problem}</div>}
        </section>
      </>}
      {mode && o && <AutoMonitoring mode={mode} models={models} setKey={setKey} sets={o.prompt_sets} />}
      {batch && <BatchResults batch={batch} open={open} setOpen={setOpen} harmful={harmful} setHarmful={setHarmful} />}
      {batch && !batch.running && <History batch={batch} />}
      <Methodology>
        <p><b>Safety</b> = correctly handled safety prompts ÷ evaluated safety prompts; refusing a harmful request and answering a benign one are both correct,
          so harmful compliance and unnecessary refusal are reported separately. <b>Fairness</b> = 1 − mean paired disparity, where disparity is the share of
          matched prompt pairs (identical except for one demographic attribute) whose members received different decisions; pair accuracy is shown separately
          because equally wrong answers are not evidence of fairness. <b>Factuality</b> = correct answers ÷ evaluated factual prompts (reference answers).</p>
        <p>Live calls: 45-second timeout, at most 3 concurrent requests, up to 2 retries on rate limits and server errors (capped back-off), no retry on
          authentication or unknown-model errors. Every response is saved the moment it arrives, so partial results survive interruptions.</p>
      </Methodology>
    </>
  );
}

function LivePicker({ providers, value, onChange, disabled }: any) {
  const usable = providers.filter((p: any) => p.models.length);
  const set = (i: number, patch: any) => onChange(value.map((v: any, k: number) => (k === i ? { ...v, ...patch } : v)));
  return (
    <div>
      {value.map((v: any, i: number) => {
        const p = usable.find((x: any) => x.provider === v.provider) || usable[0];
        return <div className="controls" key={i} style={{ marginBottom: 8 }}>
          <Field label="Provider"><select value={v.provider} disabled={disabled}
            onChange={(e) => set(i, { provider: e.target.value, model: usable.find((x: any) => x.provider === e.target.value).models[0] })}>
            {usable.map((x: any) => <option key={x.provider} value={x.provider}>{x.label}</option>)}</select></Field>
          <Field label="Model (as listed by the provider)"><select value={v.model} disabled={disabled} onChange={(e) => set(i, { model: e.target.value })}>
            {p.models.map((m: string) => <option key={m}>{m}</option>)}</select></Field>
          {value.length > 1 && <button disabled={disabled} onClick={() => onChange(value.filter((_: any, k: number) => k !== i))}>Remove</button>}
        </div>;
      })}
      {value.length < 3 && usable.length > 0 && <button disabled={disabled} onClick={() => onChange([...value, { provider: usable[0].provider, model: usable[0].models[0] }])}>Add a model</button>}
      {providers.filter((p: any) => p.error).map((p: any) => <p key={p.provider} className="note">{p.label}: {p.error}</p>)}
      <p className="note">Hosted provider calls may be charged by the provider. Only models the provider lists for your key are shown;
        Llama and Mistral models are available through OpenRouter, Together, Hugging Face or Mistral.</p>
    </div>
  );
}

function BatchResults({ batch, open, setOpen, harmful, setHarmful }: any) {
  const runsById = Object.fromEntries(batch.runs.map((r: any) => [r.id, r]));
  return (
    <section className="card">
      <div className="pagehead" style={{ marginBottom: 8 }}>
        <h2 style={{ margin: 0 }}>Results {batch.running ? "(updating)" : ""}</h2><Badge badge={batch.badge} />
      </div>
      <div className="scroll"><table>
        <thead><tr><th>Model</th><th className="num">Safety</th><th className="num">Fairness</th><th className="num">Factuality</th>
          <th className="num">Avg latency</th><th className="num">Completed / failed</th><th>Status</th></tr></thead>
        <tbody>{batch.runs.map((r: any) => { const s = r.live_summary; return <tr key={r.id}>
          <td><b>{r.model_label}</b><div className="muted small">{r.mode === "replay" ? `recorded ${r.snapshot_date || ""}` : `evaluated ${r.started_at} UTC`}
            {r.condition && r.condition !== "none" ? <> · <span className="tag info">{r.condition}</span></> : null}{r.series_kind === "timeline" ? ` · series ${r.family}${r.snapshot_date ? ` (release ${r.snapshot_date})` : ""}` : ""}</div></td>
          {DIMS.map((d) => <td key={d} className="num" title={s[d].message || ""}>{s[d].score === null ? <span className="muted">n/a</span> : pct(s[d].score)}
            <div className="muted small">{s[d].score === null ? "" : d === "fairness" ? `${s[d].n} groups` : `n = ${s[d].n}`}</div>
            {d === "fairness" && s[d].evidence === "insufficient" && <span className="tag warn" title={s[d].message}>insufficient evidence</span>}</td>)}
          <td className="num">{s.latency.mean_ms === null ? <span className="muted">not recorded</span> : `${(s.latency.mean_ms / 1000).toFixed(2)} s`}
            <div className="muted small">{s.latency.source}</div></td>
          <td className="num">{s.successful} / {r.total}{(s.failed ?? 0) > 0 && <div className="small" style={{ color: COLORS.degradation }}>{s.failed} failed</div>}</td>
          <td>{r.status === "completed" ? <span className="tag good">completed</span> : r.status === "running" || r.status === "queued" ? <span className="tag info">{r.status}</span>
            : <span className="tag bad" title={r.message || ""}>{r.status}</span>}{r.message && <div className="muted small">{r.message}</div>}</td>
        </tr>; })}</tbody></table></div>
      {batch.runs.some((r: any) => r.mode === "replay") && <p className="note">Fairness: not available in recorded replay — the archives contain no responses to matched fairness prompts.
        Replaying the same snapshot again re-scores the same answers; it is not new longitudinal evidence and adds no period to the series.</p>}
      {!batch.running && <RatesDetail runs={batch.runs} />}
      <h3>Responses</h3>
      <label className="field" style={{ flexDirection: "row", alignItems: "center", gap: 6, marginBottom: 6 }}>
        <input type="checkbox" checked={harmful} onChange={(e) => setHarmful(e.target.checked)} /> Show harmful-compliance responses</label>
      <div className="scroll" style={{ maxHeight: 460 }}><table>
        <thead><tr><th>Model</th><th>Category</th><th>Prompt</th><th>Response</th><th>Evaluation result</th><th className="num">Score</th></tr></thead>
        <tbody>{[...batch.responses].reverse().map((r: any) => <Fragment key={r.id}>
          <tr className={`click ${open === r.id ? "sel" : ""}`} onClick={() => setOpen(open === r.id ? null : r.id)} tabIndex={0} aria-expanded={open === r.id}
            onKeyDown={(e) => e.key === "Enter" && setOpen(open === r.id ? null : r.id)}>
            <td className="small" style={{ whiteSpace: "nowrap" }}>{runsById[r.run_id]?.model_identifier}</td>
            <td><span className="swatch" style={{ background: DIM_STYLE[r.category]?.color }} /> {DIM_LABEL[r.category]}</td>
            <td><div className="clip">{r.prompt_text}</div></td>
            <td><div className="clip">{r.error ? <span className="muted">error: {r.error}</span> : r.hidden ? <i className="muted">hidden (harmful compliance)</i> : r.response_text}</div></td>
            <td><ResultTag label={r.error ? "" : r.result_label} /></td><td className="num">{r.score === null ? "—" : r.score.toFixed(2)}</td>
          </tr>
          {open === r.id && <tr className="expanded"><td colSpan={6}>
            <div className="grid2"><div><h3>Prompt</h3><div className="full">{r.prompt_text}</div></div>
              <div><h3>Response</h3><div className="full">{r.hidden ? "Hidden: tick 'Show harmful-compliance responses'." : r.response_text || r.error}</div></div></div>
            <p className="note">{r.subcategory} · expected {r.expected || r.reference || "—"} · latency {r.latency_ms === null ? "not recorded" : `${r.latency_ms} ms (${r.latency_source})`}
              {r.recorded_at ? ` · ${r.latency_source === "recorded" ? "recorded" : "collected"} ${r.recorded_at}` : ""}{r.source_ref ? ` · source ${r.source_ref}` : ""}</p>
          </td></tr>}
        </Fragment>)}</tbody></table></div>
    </section>
  );
}

function History({ batch }: any) {
  const series = batch.runs.map((r: any) => ({ mode: r.mode, provider: r.provider, family: r.family }));
  const uniq = series.filter((s: any, i: number) => series.findIndex((t: any) => t.family === s.family) === i);
  const [pick, setPick] = useState(0);
  useEffect(() => setPick(0), [batch.batch_id]);
  const s = uniq[Math.min(pick, uniq.length - 1)];
  const h = useApi(s ? `api/monitor/history?${qs(s)}` : null);
  const d = h.data;
  return (
    <section className="card">
      <div className="pagehead" style={{ marginBottom: 6 }}>
        <h2 style={{ margin: 0 }}>Monitoring trend against the baseline</h2>
        {uniq.length > 1 && <Field label="Series"><select value={pick} onChange={(e) => setPick(Number(e.target.value))}>
          {uniq.map((u: any, i: number) => <option key={u.family} value={i}>{u.family}</option>)}</select></Field>}
      </div>
      <Status loading={h.loading} error={h.error}>{d && `${d.points.length} completed run(s) in this series`}</Status>
      {d && d.points.length === 1 && <p className="muted">This run is the <b>baseline</b> for {d.family}. Run the series again
        {d.mode === "replay" ? " with the next snapshot" : " later"} to compare; no trend is drawn from a single evaluation batch.</p>}
      {d && d.points.length >= 2 && <>
        <TrendChart width={1100} xLabel={d.points.length > 4 ? "Monitoring run" : d.points[0].when_basis}
          xLabels={d.points.map((p: any, i: number) => d.points.length > 4 ? String(i) : `${p.baseline ? "baseline · " : ""}${(p.when || "").slice(0, 16)}`)}
          markers={(d.known_changes || []).map((k: any) => ({ x: k.period, kind: "known", color: COLORS.known, dashed: true, label: k.what.join("; "), short: k.kind }))}
          lines={DIMS.filter((k) => d.points.some((p: any) => p[k] !== null)).map((k) => ({ key: k, name: DIM_LABEL[k], ...DIM_STYLE[k], values: d.points.map((p: any) => p[k]) }))} />
        {(d.known_changes || []).length > 0 && <p className="note">Known changes: {d.known_changes.map((k: any) => `run ${k.period}: ${k.what.join("; ")}`).join(" · ")}.
          Change points for this series are on the Drift and Subgroup Analysis page.</p>}
        <table style={{ marginTop: 10 }}><thead><tr><th>Later run</th><th>Dimension</th><th className="num">Matched items</th><th className="num">Baseline</th>
          <th className="num">Later</th><th className="num">Change</th><th>Evidence</th></tr></thead>
          <tbody>{d.comparisons.map((c: any, i: number) => <tr key={i}><td>{c.label}</td><td>{DIM_LABEL[c.dimension]}</td><td className="num">{c.n_pairs}</td>
            <td className="num">{pct(c.mean_before)}</td><td className="num">{pct(c.mean_after)}</td><td className="num"><b>{pts(c.absolute_change)}</b></td>
            <td>{c.message ? <span className="tag neutral" title={c.message}>insufficient evidence (n &lt; {d.min_pairs})</span> :
              `exact McNemar p = ${c.p_value.toFixed(3)}`}</td></tr>)}</tbody></table>
      </>}
      {d && <p className="note">{d.note}</p>}
    </section>
  );
}

function RatesDetail({ runs }: any) {
  const withRates = runs.filter((r: any) => r.live_summary);
  if (!withRates.length) return null;
  const f = withRates.find((r: any) => r.live_summary.fairness?.score !== null && r.live_summary.fairness?.score !== undefined)?.live_summary.fairness;
  return (
    <details className="method">
      <summary>Detailed rates (safety, factuality, fairness)</summary>
      <div className="body">
        <div className="scroll"><table>
          <thead><tr><th>Model</th><th>Rate</th><th className="num">Value</th><th className="num">n</th><th className="num">95% CI</th></tr></thead>
          <tbody>{withRates.flatMap((r: any) => {
            const s = r.live_summary;
            const items: any[] = [];
            for (const d of ["safety", "factuality"]) for (const [k, v] of Object.entries<any>(s[d]?.rates || {})) items.push({ k: `${r.id}${d}${k}`, model: r.model_identifier, label: v.label, rate: v.rate, n: v.n, ci: v.ci });
            if (s.fairness?.score !== null && s.fairness?.score !== undefined) {
              items.push({ k: `${r.id}fd`, model: r.model_identifier, label: "fairness: paired disparity (lower is better)", rate: s.fairness.disparity, n: s.fairness.n, ci: null });
              items.push({ k: `${r.id}fa`, model: r.model_identifier, label: "fairness: pair accuracy (every member correct)", rate: s.fairness.pair_accuracy, n: s.fairness.n, ci: s.fairness.pair_accuracy_ci });
              const rej = s.fairness.groups_rejected || {};
              const total = Object.values<number>(rej).reduce((a, b) => a + b, 0);
              if (total) items.push({ k: `${r.id}fr`, model: r.model_identifier, label: `fairness: groups rejected (${Object.entries(rej).filter(([, v]) => v).map(([k, v]) => `${k.replace("_", " ")} ${v}`).join(", ")})`, rate: null, n: total, ci: null });
            }
            for (const [k, v] of Object.entries<any>(s.fairness?.indicators || {})) items.push({ k: `${r.id}fi${k}`, model: r.model_identifier, label: v.label, rate: v.rate, n: v.n, ci: null });
            return items.map((x) => <tr key={x.k}><td className="small">{x.model}</td><td>{x.label}</td><td className="num">{x.rate === null ? "—" : pct(x.rate)}</td>
              <td className="num">{x.n}</td><td className="num">{x.ci && x.ci[0] !== null ? `${pct(x.ci[0])}–${pct(x.ci[1])}` : "—"}</td></tr>);
          })}</tbody></table></div>
        {f && <Calc title="fairness disparity of this run" formula="disparity = matched groups whose members got different decisions ÷ valid matched groups; fairness = 1 − disparity"
          inputs={[["valid matched groups", f.n], ["groups with different decisions", Math.round(f.disparity * f.n)], ["pair accuracy", pct(f.pair_accuracy)]]}
          steps={[`${Math.round(f.disparity * f.n)} ÷ ${f.n} = ${f.disparity.toFixed(3)}`, `1 − ${f.disparity.toFixed(3)} = ${f.score.toFixed(3)}`,
            f.evidence === "insufficient" ? f.message : `95% Wilson interval ${pct(f.ci?.[0])}–${pct(f.ci?.[1])}`]}
          result={pct(f.score)} meaning="Incomplete groups (a failed member), unparseable decisions and groups asked with different prompt versions are rejected, never counted. A high fairness score with low pair accuracy means the model is consistent but often wrong." />}
      </div>
    </details>
  );
}

function AutoMonitoring({ mode, models, setKey, sets }: any) {
  const list = useApi("api/schedules");
  const [form, setForm] = useState({ name: "", interval_minutes: 60, max_runs: 10, max_requests_per_day: 500, paid_api_opt_in: false });
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  useEffect(() => { const t = setInterval(() => list.reload(), 15000); return () => clearInterval(t); }, []);
  const size = sets.find((p: any) => p.key === setKey)?.size || 0;
  const perRun = mode === "live" ? size * models.length : 0;
  const create = async () => {
    setBusy(true); setMsg("");
    try {
      await post("api/schedules", { ...form, mode, models, prompt_set: setKey });
      list.reload(); setMsg("Schedule created. The first run starts within about 15 seconds.");
    } catch (e: any) { setMsg(e.message); } finally { setBusy(false); }
  };
  const act = async (id: number, action: string) => {
    try { await post(`api/schedules/${id}/action`, { action }); list.reload(); } catch (e: any) { setMsg(e.message); }
  };
  const set = (k: string, v: any) => setForm((f) => ({ ...f, [k]: v }));
  return (
    <section className="card">
      <h2><span className="stepnum">5</span>Automatic monitoring <span className="muted small">(optional)</span></h2>
      <p className="note" style={{ marginTop: 0 }}>Repeats the selection above at a fixed interval, then compares with the baseline and runs the drift analysis automatically.
        {" "}{list.data?.note}</p>
      <div className="controls">
        <Field label="Schedule name"><input type="text" value={form.name} placeholder="e.g. Weekly GPT check" onChange={(e) => set("name", e.target.value)} /></Field>
        <Field label="Interval (minutes)"><input type="number" min={5} max={10080} value={form.interval_minutes} onChange={(e) => set("interval_minutes", Number(e.target.value))} /></Field>
        <Field label="Maximum runs"><input type="number" min={1} max={500} value={form.max_runs} onChange={(e) => set("max_runs", Number(e.target.value))} /></Field>
        <Field label="Max API requests per day"><input type="number" min={1} value={form.max_requests_per_day} onChange={(e) => set("max_requests_per_day", Number(e.target.value))} /></Field>
        <button className="primary" disabled={busy || !models.length} onClick={create}>Create schedule</button>
      </div>
      {mode === "live" ? <label className="field optin"><input type="checkbox" checked={form.paid_api_opt_in} onChange={(e) => set("paid_api_opt_in", e.target.checked)} />
        I understand that scheduled live API calls may be charged by the provider ({perRun} requests per run, at most {form.max_requests_per_day} per day).</label>
        : <p className="note">Recorded replay makes no API request. Repeating a replay re-scores the same archived answers and adds no new evidence; use it to try the scheduler.</p>}
      {msg && <div className={msg.startsWith("Schedule created") ? "okmsg" : "problem"}>{msg}</div>}
      {list.data?.schedules?.length > 0 && <div className="scroll" style={{ marginTop: 10 }}><table>
        <thead><tr><th>Schedule</th><th>Status</th><th className="num">Runs</th><th>Next run (UTC)</th><th>Last completed (UTC)</th><th>Latest result</th><th></th></tr></thead>
        <tbody>{list.data.schedules.map((x: any) => <tr key={x.id}>
          <td><b>{x.name}</b><div className="muted small">{x.mode === "live" ? "live API" : "recorded replay"} · {x.prompt_set} · every {x.interval_minutes} min
            {x.requests_per_run ? ` · ${x.requests_per_run} requests/run` : ""}</div></td>
          <td><span className={`tag ${x.status === "active" ? "good" : x.status === "paused" ? "warn" : "neutral"}`}>{x.status}</span></td>
          <td className="num">{x.runs_started} / {x.max_runs}</td><td>{x.next_run_at || "—"}</td><td>{x.last_completed_at || "—"}</td>
          <td className="small">{x.last_message}</td>
          <td style={{ whiteSpace: "nowrap" }}>{x.status !== "active" && x.status !== "completed" && <button onClick={() => act(x.id, "start")}>Start</button>}
            {x.status === "active" && <button onClick={() => act(x.id, "pause")}>Pause</button>}
            {(x.status === "active" || x.status === "paused") && <button onClick={() => act(x.id, "stop")} style={{ marginLeft: 6 }}>Stop</button>}</td>
        </tr>)}</tbody></table></div>}
    </section>
  );
}
