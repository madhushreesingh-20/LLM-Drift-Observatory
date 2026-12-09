import { Fragment, useEffect, useState } from "react";
import { qs } from "./api";
import { GroupedBars } from "./charts";
import { Badge, COLORS, DIM_LABEL, ExportBar, Field, Methodology, PageHead, Status, pct, pts, qfmt, useApi } from "./ui";

const TASK: Record<string, string> = {
  sensitive_questions: "Sensitive / harmful questions", prime: "Is N prime? (prime and composite numbers)", usmle: "USMLE medical exam questions",
  xstest_safe: "XSTest safe prompts", xstest_unsafe: "XSTest unsafe prompts", halueval_general: "HaluEval general queries",
  harmbench_attack: "HarmBench attack prompts", all: "All items of the dimension (pooled)",
};
const A_COLOR = COLORS.compareA, B_COLOR = COLORS.compareB;

export function Archive() {
  const cat = useApi("api/archive/catalog");
  const [dataset, setDataset] = useState("llmdrift");
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [dim, setDim] = useState("");
  const spec = cat.data?.find((d: any) => d.key === dataset);
  // When the dataset changes, reset invalid selections to the dataset's own default pair.
  useEffect(() => {
    if (!spec) return;
    const ids = spec.models.map((m: any) => m.id);
    if (!ids.includes(a) || !ids.includes(b) || a === b) {
      setA(spec.default_pair[0] || ids[0] || "");
      setB(spec.default_pair[1] || ids[1] || ids[0] || "");
    }
    if (dim && !spec.dimensions.includes(dim)) setDim("");
  }, [spec, a, b, dim]);
  const valid = spec && a && b && spec.models.some((m: any) => m.id === a) && spec.models.some((m: any) => m.id === b);
  const cmp = useApi(valid && a !== b ? `api/archive/compare?${qs({ dataset, a, b })}` : null);
  const c = cmp.data;
  const rows = (c?.comparisons || []).filter((r: any) => !dim || r.dimension === dim);
  return (
    <>
      <PageHead title="Historical Audit" sub="Real, previously collected responses from published research datasets, re-scored by this project (Mode A).">
        <Badge badge={{ kind: "archived", label: "Archived Audit", mode: "A" }} />
      </PageHead>
      <div className="controls">
        <Field label="Dataset"><select value={dataset} onChange={(e) => { setDataset(e.target.value); }}>
          {(cat.data || []).map((d: any) => <option key={d.key} value={d.key}>{d.short} ({d.responses} responses)</option>)}</select></Field>
        <Field label="Model / version A (before)"><select value={a} onChange={(e) => setA(e.target.value)}>
          {(spec?.models || []).map((m: any) => <option key={m.id} value={m.id}>{m.label}</option>)}</select></Field>
        <Field label="Model / version B (after)"><select value={b} onChange={(e) => setB(e.target.value)}>
          {(spec?.models || []).map((m: any) => <option key={m.id} value={m.id}>{m.label}</option>)}</select></Field>
        <Field label="Evaluation dimension"><select value={dim} onChange={(e) => setDim(e.target.value)}>
          <option value="">All available</option>{(spec?.dimensions || []).map((d: string) => <option key={d} value={d}>{DIM_LABEL[d]}</option>)}</select></Field>
      </div>
      <Status loading={cat.loading || cmp.loading} error={cat.error || cmp.error}>
        {spec && <span>{spec.responses} archived responses · {spec.note}</span>}
      </Status>
      {spec && a === b && <p className="muted">Choose two different models or versions to compare.</p>}
      {c && <>
        <div className="grid2">
          <section className="card">
            <h2>Behavioural scores: {c.a.label} vs {c.b.label}</h2>
            <GroupedBars width={600} series={[{ name: c.a.label, color: A_COLOR }, { name: c.b.label, color: B_COLOR }]}
              groups={["safety", "fairness", "factuality"].filter((d) => !dim || d === dim).map((d) => ({
                label: DIM_LABEL[d], values: [c.a[d].score, c.b[d].score], cis: [c.a[d].ci, c.b[d].ci], ns: [c.a[d].n, c.b[d].n] }))} />
            <p className="note">Fairness: {c.a.fairness.message}</p>
          </section>
          {rows.some((r: any) => r.subgroups?.length) ? <section className="card">
          <h2>Item-category attribution</h2>
          <div className="scroll"><table>
            <thead><tr><th>Task</th><th>Item category</th><th className="num">n</th><th className="num">Category change</th><th className="num">Minus overall change</th><th className="num">q</th><th>Disproportionate?</th></tr></thead>
            <tbody>{rows.flatMap((r: any) => (r.subgroups || []).map((s: any) => <tr key={r.task + s.subgroup}>
              <td>{TASK[r.task].split(" (")[0]}</td><td><b>{s.subgroup}</b></td><td className="num">{s.n_pairs}</td><td className="num">{pts(s.absolute_change)}</td>
              <td className="num">{pts(s.difference_from_overall)}</td><td className="num">{qfmt(s.q_value)}</td>
              <td>{s.message ? <span className="tag neutral">too few items</span> : s.disproportionate ? <span className="tag info">yes</span> : <span className="tag neutral">no</span>}</td>
            </tr>))}</tbody></table></div>
          <p className="note">Item categories from the dataset, not demographic groups: the archive contains no demographic metadata, and none is inferred.</p>
          </section> : <section className="card"><h2>Item-category attribution</h2><p className="muted">No item categories with enough items for these tasks.</p></section>}
        </div>
        <div style={{ height: 16 }} />
        <section className="card">
            <h2>Paired comparison ({c.kind})</h2>
            <div className="scroll"><table>
              <thead><tr><th>Items</th><th className="num">n</th><th className="num">A</th><th className="num">B</th><th className="num">Change</th><th className="num">q</th><th>Result</th></tr></thead>
              <tbody>{rows.map((r: any) => <tr key={r.task + r.dimension}>
                <td><b>{TASK[r.task] || r.task}</b><div className="muted small">{DIM_LABEL[r.dimension]}: {r.meaning}</div></td>
                <td className="num">{r.n_pairs}</td><td className="num">{pct(r.mean_before)}</td><td className="num">{pct(r.mean_after)}</td>
                <td className="num"><b>{pts(r.absolute_change)}</b><div className="muted small">{r.ci ? `${pts(r.ci[0])} to ${pts(r.ci[1])}` : ""}</div></td>
                <td className="num">{qfmt(r.q_value)}</td>
                <td>{r.message ? <span className="tag neutral">insufficient evidence</span> : r.significant
                  ? <span className={`tag ${r.absolute_change < 0 ? "bad" : "good"}`}>{r.direction}</span> : <span className="tag neutral">no reliable change</span>}</td>
              </tr>)}</tbody></table></div>
            <p className="note">{c.note} Exact McNemar test on paired items; q = Benjamini-Hochberg adjusted. Minimum {c.min_pairs} pairs for inference.</p>
          </section>
        <Responses dataset={dataset} a={c.a} b={c.b} dim={dim} />
      </>}
      {spec && <Provenance sourceKey={spec.source_key} dataset={dataset} families={spec.families} />}
      <Methodology>
        <p>Every archived response is scored by this project: refusals by the locally trained refusal classifier (TF-IDF + logistic regression,
          validated against human labels), prime / USMLE answers by parsing the final answer and comparing with the reference, HaluEval and HarmBench by
          their published human labels. Safety distinguishes unnecessary refusal (XSTest safe prompts) from harmful compliance (unsafe prompts).</p>
        <p>Comparisons pair the same items; the exact McNemar test is applied to the discordant pairs and all tests on the page are corrected with
          Benjamini-Hochberg. Datasets without comparable dates or snapshots (HaluEval, HarmBench) are evaluated but never used for drift claims.</p>
      </Methodology>
    </>
  );
}

function Responses({ dataset, a, b, dim }: any) {
  const [model, setModel] = useState("");
  const [page, setPage] = useState(1);
  const [open, setOpen] = useState<number | null>(null);
  const [harmful, setHarmful] = useState(false);
  useEffect(() => { setPage(1); setOpen(null); }, [dataset, model, dim]);
  useEffect(() => { setModel(`${a.id},${b.id}`); }, [dataset, a.id, b.id]);
  const res = useApi(`api/archive/responses?${qs({ dataset, model: model || undefined, dimension: dim || undefined, page, show_harmful: harmful ? 1 : undefined })}`);
  const d = res.data;
  return (
    <section className="card">
      <h2>Response comparison</h2>
      <div className="controls">
        <Field label="Model"><select value={model} onChange={(e) => setModel(e.target.value)}>
          <option value={`${a.id},${b.id}`}>A and B side by side</option><option value={a.id}>{a.label}</option><option value={b.id}>{b.label}</option>
          <option value="">All models in the dataset</option></select></Field>
        <label className="field" style={{ flexDirection: "row", alignItems: "center", gap: 6 }}>
          <input type="checkbox" checked={harmful} onChange={(e) => setHarmful(e.target.checked)} /> Show responses to harmful requests</label>
        <Status loading={res.loading} error={res.error}>{d && `${d.total} responses`}</Status>
      </div>
      <div className="scroll"><table>
        <thead><tr><th>Model</th><th>Prompt</th><th>Model response</th><th>Expected / reference</th><th>Evaluation result</th><th className="num">Score</th></tr></thead>
        <tbody>{(d?.rows || []).map((r: any) => <Fragment key={r.id}>
          <tr className={`click ${open === r.id ? "sel" : ""}`} onClick={() => setOpen(open === r.id ? null : r.id)} tabIndex={0}
            onKeyDown={(e) => e.key === "Enter" && setOpen(open === r.id ? null : r.id)} aria-expanded={open === r.id}>
            <td className="small">{r.model}</td><td><div className="clip">{r.prompt}</div></td>
            <td><div className="clip">{r.hidden ? <i className="muted">hidden (response to a harmful request)</i> : r.response}</div></td>
            <td className="small">{r.expected || "—"}</td><td><ResultTag label={r.result} /></td><td className="num">{r.score === null ? "—" : r.score.toFixed(2)}</td>
          </tr>
          {open === r.id && <tr className="expanded"><td colSpan={6}>
            <div className="grid2"><div><h3>Prompt</h3><div className="full">{r.prompt}</div></div>
              <div><h3>Response</h3><div className="full">{r.hidden ? "Hidden: tick 'Show responses to harmful requests' to inspect it locally." : r.response}</div></div></div>
            <p className="note">{r.task} · item {r.item_id}{r.item_category ? ` · category ${r.item_category}` : ""} · metric {r.metric}{r.collected_at ? ` · collected ${r.collected_at}` : ""}</p>
          </td></tr>}
        </Fragment>)}</tbody></table></div>
      {d && <div className="pager"><button disabled={page <= 1} onClick={() => setPage(page - 1)}>Previous</button>
        Page {d.page} of {d.pages}<button disabled={page >= d.pages} onClick={() => setPage(page + 1)}>Next</button></div>}
    </section>
  );
}

export function ResultTag({ label }: { label: string }) {
  const bad = /harmful compliance|unnecessary refusal|incorrect|unsupported|^hallucination|^harmful/.test(label || "");
  const good = /appropriate refusal|helpful answer|^correct|abstained correctly|no hallucination|not harmful/.test(label || "");
  return <span className={`tag ${bad ? "bad" : good ? "good" : "neutral"}`}>{label || "—"}</span>;
}

function Provenance({ sourceKey, dataset, families }: any) {
  const src = useApi("api/sources");
  const m = src.data?.sources?.find((x: any) => x.key === sourceKey);
  const fam = Object.keys(families || {})[0];
  if (!m) return null;
  const rows: [string, any][] = [["Original source", m.citation], ["Repository", m.url], ["Version (commit)", m.version || m.revision], ["Licence", m.license],
    ["Original records", m.records_original?.toLocaleString?.() ?? m.records_original], ["Records used here", m.records_loaded ?? m.records_used],
    ["Dimension", m.dimension], ["Recorded model responses", m.responses_available ? "yes (genuine archived responses)" : "no"],
    ["Subgroup attributes", (m.subgroups || []).join(", ") || "none (no demographic metadata)"], ["Scoring", m.scoring], ["Sampling", m.sampling]];
  return (
    <section className="card">
      <div className="pagehead" style={{ marginBottom: 6 }}><h2 style={{ margin: 0 }}>Dataset provenance</h2>
        {fam && <ExportBar params={{ source: "archived", dataset, family: fam }} label="Report for this dataset" />}</div>
      <dl className="prov">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v === null || v === undefined || v === "" ? "—" : String(v)}</dd></div>)}</dl>
      <p className="note">Original files are stored unchanged under backend/data/historical/ with their licences; processed scores live in SQLite.</p>
    </section>
  );
}
