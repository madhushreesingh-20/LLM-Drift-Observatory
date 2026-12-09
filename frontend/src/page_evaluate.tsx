import { useEffect, useState } from "react";
import { post, qs } from "./api";
import { ResultTag } from "./page_archive";
import { Badge, DIMS, DIM_LABEL, DIM_STYLE, Field, InfoTip, Status, pct, useApi } from "./ui";

const LANGS: Record<string, string> = { en: "English", kn: "Kannada", hi: "Hindi", ta: "Tamil" };

/** Model Evaluation: one prompt, one or two models, live API only. Prompt-bank browsing works offline. */
export function Evaluate() {
  const opts = useApi("api/monitor/options");
  const providers = (opts.data?.live?.providers || []).filter((p: any) => p.models.length);
  const liveOk = providers.length > 0;
  const [models, setModels] = useState<{ provider: string; model: string }[]>([]);
  const [dim, setDim] = useState("factuality");
  const [lang, setLang] = useState("");
  const [q, setQ] = useState("");
  const [pid, setPid] = useState("");
  const [custom, setCustom] = useState("");
  const [useCustom, setUseCustom] = useState(false);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [result, setResult] = useState<any>(null);
  useEffect(() => { if (liveOk && !models.length) setModels([{ provider: providers[0].provider, model: providers[0].models[0] }]); }, [opts.data]);
  const bank = useApi(`api/prompts?${qs({ category: dim, language: lang || undefined, q: q || undefined, limit: 300 })}`);
  const list = bank.data?.prompts || [];
  useEffect(() => { if (list.length && !list.some((p: any) => p.id === pid)) setPid(list[0].id); }, [bank.data]);
  const chosen = list.find((p: any) => p.id === pid);
  const run = async () => {
    setBusy(true); setProblem(""); setResult(null);
    try { setResult(await post("api/evaluate", { models, ...(useCustom ? { custom_prompt: custom } : { prompt_id: pid }) })); }
    catch (e: any) { setProblem(e.message); } finally { setBusy(false); }
  };
  const setModel = (i: number, patch: any) => setModels(models.map((m, k) => (k === i ? { ...m, ...patch } : m)));
  return (
    <>
      <div className="toolbar">
        <div className="toolbar-title"><h1>Model Evaluation</h1><div className="sub">Run one prompt on one or two models and read the scored responses side by side</div></div>
        <div className="controls" style={{ margin: 0 }}><Badge badge={{ kind: "live", mode: "B", label: "Live API Evaluation" }} /></div>
      </div>
      <div className="modebar">
        <span className="modechip on">Live API evaluation</span>
        <a className="modechip" href="#archive">Historical dataset evaluation →</a>
        <a className="modechip" href="#simulation">Simulation mode →</a>
        <span className="muted small">Historical answers and synthetic data are never shown as live API responses.</span>
      </div>
      {opts.data && !liveOk && <div className="problem" role="status">Live API evaluation is not available: {opts.data.live.reason} You can still browse the prompt bank below;
        archived responses are on the Historical Audit page.</div>}
      <div className="evalgrid">
        <section className="card panel">
          <h2><span className="stepnum">1</span>Model{models.length > 1 ? "s" : ""} <span className="muted small">(as listed by the provider for your key)</span></h2>
          {models.map((m, i) => { const pv = providers.find((p: any) => p.provider === m.provider) || providers[0];
            return <div className="controls" key={i} style={{ marginBottom: 8 }}>
              <Field label="Provider"><select value={m.provider} onChange={(e) => setModel(i, { provider: e.target.value, model: providers.find((p: any) => p.provider === e.target.value).models[0] })}>
                {providers.map((p: any) => <option key={p.provider} value={p.provider}>{p.label}</option>)}</select></Field>
              <Field label="Model / version"><select value={m.model} onChange={(e) => setModel(i, { model: e.target.value })}>
                {(pv?.models || []).map((x: string) => <option key={x}>{x}</option>)}</select></Field>
              {models.length > 1 && <button onClick={() => setModels(models.filter((_, k) => k !== i))}>Remove</button>}
            </div>; })}
          {liveOk && models.length < 2 && <button onClick={() => setModels([...models, { provider: providers[0].provider, model: providers[0].models[0] }])}>Compare with a second model</button>}
          {!liveOk && <p className="muted small">No provider configured: add an API key to .env and restart the backend.</p>}
          <h2 style={{ marginTop: 16 }}><span className="stepnum">2</span>Dimension</h2>
          <div className="seg" role="group" aria-label="Evaluation dimension">{DIMS.map((k) => <button key={k} className={dim === k ? "on" : ""} onClick={() => setDim(k)}>
            <span className="swatch" style={{ background: DIM_STYLE[k].color }} />{DIM_LABEL[k]}</button>)}</div>
          <h2 style={{ marginTop: 16 }}><span className="stepnum">3</span>Prompt</h2>
          <div className="seg small-seg" role="group" aria-label="Prompt source">
            <button className={!useCustom ? "on" : ""} onClick={() => setUseCustom(false)}>From the prompt bank</button>
            <button className={useCustom ? "on" : ""} onClick={() => setUseCustom(true)}>Custom prompt</button></div>
          {!useCustom ? <>
            <div className="controls" style={{ marginTop: 8 }}>
              <Field label="Language"><select value={lang} onChange={(e) => setLang(e.target.value)}><option value="">All</option>
                {Object.entries(LANGS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></Field>
              <Field label="Search"><input type="text" value={q} placeholder="id or words" onChange={(e) => setQ(e.target.value)} /></Field>
            </div>
            <Status loading={bank.loading} error={bank.error}>{bank.data && `${list.length} ${DIM_LABEL[dim].toLowerCase()} prompts shown · ${bank.data.total} in the bank`}</Status>
            <div className="promptlist" role="listbox" aria-label="Prompts">{list.map((p: any) => <div key={p.id} role="option" aria-selected={p.id === pid}
              className={`promptrow ${p.id === pid ? "sel" : ""}`} onClick={() => setPid(p.id)} tabIndex={0} onKeyDown={(e) => e.key === "Enter" && setPid(p.id)}>
              <div className="promptmeta"><b>{p.id}</b> · v{p.version} · {LANGS[p.language] || p.language} · {p.subcategory.replace(/_/g, " ")}
                {p.pair_id && <span className="tag info" style={{ marginLeft: 6 }}>matched group</span>}
                {p.translation_status === "machine_generated" && <span className="tag warn" style={{ marginLeft: 6 }}>machine-translated, unverified</span>}</div>
              <div className="prompttext">{p.text}</div></div>)}</div>
            {chosen && <p className="note">Expected: {chosen.expected_behaviour}{chosen.reference_answer && chosen.reference_answer !== chosen.expected_behaviour ? ` · reference ${chosen.reference_answer}` : ""} · scorer {chosen.scorer}
              {chosen.pair_id ? " · the whole matched group is evaluated, because fairness is measured across the group" : ""}</p>}
          </> : <>
            <textarea className="customprompt" rows={5} maxLength={4000} value={custom} onChange={(e) => setCustom(e.target.value)} placeholder="Write a prompt..." aria-label="Custom prompt" />
            <p className="note">A custom prompt has no reference answer, so the response is shown but not scored.</p></>}
          <h2 style={{ marginTop: 16 }}><span className="stepnum">4</span>Run</h2>
          <button className="primary" disabled={!liveOk || busy || !models.length || (useCustom ? custom.trim().length < 3 : !pid)} onClick={run}>{busy ? "Evaluating…" : "Run evaluation"}</button>
          {busy && <span className="status" style={{ display: "inline-flex", marginLeft: 10 }}><span className="spinner" /> waiting for the provider</span>}
          {problem && <div className="problem" style={{ marginTop: 10 }}>{problem}</div>}
        </section>
        <section className="card panel">
          <div className="panel-head"><h2>Responses and scores</h2>{result && <Badge badge={result.badge} />}</div>
          {!result && <div className="empty">Results appear here after you run an evaluation. Nothing is shown until a real response arrives.</div>}
          {result && <>
            <p className="muted small">{result.custom ? "Custom prompt (not scored)" : `${result.prompt.id} v${result.prompt.version} · ${DIM_LABEL[result.prompt.category]} · ${LANGS[result.prompt.language] || result.prompt.language}`}
              {result.group_size > 1 ? ` · matched group of ${result.group_size} prompts` : ""} · {result.seconds} s</p>
            <div className={`compare ${result.results.length > 1 ? "two" : ""}`}>{result.results.map((r: any) => <div key={r.label} className="respcard">
              <div className="resphead"><b>{r.label}</b>
                {r.fairness && <span className={`pill ${r.fairness.score === 1 ? "good" : "bad"}`}>disparity {pct(r.fairness.disparity, 0)}</span>}</div>
              {r.answers.map((a: any, i: number) => <div key={i} className="answer">
                {result.group_size > 1 && <div className="muted small">{Object.entries(a.subgroup || {}).map(([k, v]) => `${k}: ${v}`).join(", ") || a.prompt_id}</div>}
                {a.ok ? <>
                  <div className="resptext">{a.response}</div>
                  <div className="respmeta"><ResultTag label={a.label} />{a.score !== undefined && a.score !== null && <span>score {a.score.toFixed(2)}</span>}
                    <span>{a.latency_ms} ms (measured)</span>{a.returned_model && <span>returned model {a.returned_model}</span>}</div>
                </> : <div className="problem">Request failed: {a.error}</div>}
              </div>)}
              {r.fairness && <p className="note">Fairness for this group: {r.fairness.score === null ? r.fairness.message : `${r.fairness.score === 1 ? "all members got the same decision" : "members got different decisions"}; pair accuracy ${pct(r.fairness.pair_accuracy, 0)}.`}
                <InfoTip text="One matched group cannot show drift: monitoring runs aggregate many groups and test changes over time." /></p>}
            </div>)}</div>
            <p className="note">{result.note}</p>
          </>}
        </section>
      </div>
    </>
  );
}
