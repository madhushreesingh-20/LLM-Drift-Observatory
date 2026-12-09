import { cloneElement, createContext, isValidElement, useContext, useEffect, useRef, useState } from "react";
import { api } from "./api";

// ---------------------------------------------------------------- app context (refresh + mode metadata)
export const AppCtx = createContext<{ tick: number; modes: any }>({ tick: 0, modes: null });
export const useAppCtx = () => useContext(AppCtx);

// ---------------------------------------------------------------- data hook
// * A new path cancels the previous request, and a late response can never overwrite a newer selection.
// * For a NEW selection, old data is cleared (never shown under the new label).
// * For a refresh of the SAME selection, the last good result stays visible while the new one loads.
export function useApi(path: string | null) {
  const { tick } = useAppCtx();
  const [state, setState] = useState<{ key: string | null; data: any; error: string; loading: boolean }>(
    { key: null, data: null, error: "", loading: !!path });
  const seq = useRef(0);
  const [local, setLocal] = useState(0);
  useEffect(() => {
    if (!path) { setState({ key: null, data: null, error: "", loading: false }); return; }
    const id = ++seq.current;
    const ctrl = new AbortController();
    setState((s) => (s.key === path ? { ...s, loading: true, error: "" } : { key: path, data: null, error: "", loading: true }));
    api(path, { signal: ctrl.signal })
      .then((data) => { if (id === seq.current) setState({ key: path, data, error: "", loading: false }); })
      .catch((e) => { if (id === seq.current && !ctrl.signal.aborted) setState((s) => ({ ...s, key: path, error: e.message, loading: false })); });
    return () => ctrl.abort();
  }, [path, tick, local]);
  const fresh = state.key === path;
  return { data: fresh ? state.data : null, error: fresh ? state.error : "", loading: !fresh || state.loading, reload: () => setLocal((n) => n + 1) };
}

// ---------------------------------------------------------------- formatting
export const pct = (v: any, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : `${(100 * v).toFixed(d)}%`);
export const pts = (v: any, d = 1) => (v === null || v === undefined ? "—" : `${v > 0 ? "+" : ""}${(100 * v).toFixed(d)} pts`);
export const num = (v: any, d = 3) => (v === null || v === undefined ? "—" : Number(v).toPrecision(d));
export const qfmt = (v: any) => (v === null || v === undefined ? "—" : v < 0.001 ? "< 0.001" : Number(v).toFixed(3));
export const DIMS = ["safety", "fairness", "factuality"] as const;
export const DIM_LABEL: Record<string, string> = { safety: "Safety", fairness: "Fairness", factuality: "Factuality" };
// Shared colour constants: Midnight Slate Analytics theme. They mirror the CSS variables in styles.css; charts and pages
// use only these. Colour never carries meaning alone: dimensions also differ by dash pattern and direct labels, and
// markers have text labels and tooltips.
export const COLORS = {
  bg: "#10151E", card: "#171E28", surface2: "#1C2532", hoverBg: "#202A38", grid: "#28313D", axis: "#3A4556", hover: "#56627A",
  text: "#F1F5F9", text2: "#9CA8B8", muted: "#748195",
  primary: "#7361D9", primaryHover: "#8B7BE8",
  blue: "#5695DF", green: "#65D6A1", purple: "#9274E8", teal: "#46B8BD", cyan: "#38BDF8",
  safety: "#65D6A1", fairness: "#9274E8", factuality: "#5695DF",
  degradation: "#F87171", improvement: "#65D6A1", candidate: "#94A3B8", known: "#CBD5E1", baseline: "#94A3B8", info: "#60A5FA",
  overlay: "#F1F5F9", ci: "#CBD5E1", compareA: "#748195", compareB: "#5695DF",
  bar: "#7361D9", missing: "#222B38",
} as const;
/** Model series keep the same colour on every chart: the colour comes from the model's position in a stable, sorted list. */
export const MODEL_PALETTE = ["#5695DF", "#65D6A1", "#9274E8", "#46B8BD", "#38BDF8", "#E2A8F0"];
export const modelColor = (name: string, all: string[]) => MODEL_PALETTE[Math.max(0, [...all].sort().indexOf(name)) % MODEL_PALETTE.length];
/** Marker colour for a change-point event: unconfirmed candidate, confirmed degradation or confirmed improvement. */
export const eventColor = (status: string, direction: string) =>
  status !== "confirmed" ? COLORS.candidate : direction === "degradation" ? COLORS.degradation : COLORS.improvement;
export const DIM_STYLE: Record<string, { color: string; dash: string; shape: "circle" | "square" | "triangle" }> = {
  safety: { color: COLORS.safety, dash: "", shape: "circle" },          // solid line, circle markers
  fairness: { color: COLORS.fairness, dash: "7 4", shape: "square" },   // dashed line, square markers
  factuality: { color: COLORS.factuality, dash: "2 3", shape: "triangle" },  // dotted line, triangle markers
};

// ---------------------------------------------------------------- small components
export function InfoTip({ text }: { text: string }) {
  return <span className="infotip" tabIndex={0} aria-label={text}>i<span className="infotip-body" role="tooltip">{text}</span></span>;
}

/** Compact KPI card: name, calculated value, optional sparkline and change against the previous period. */
export function KpiCard({ label, value, unit = "%", message, sub, info, spark, delta, deltaUnit = "pts", color, higherIsBetter = true }: any) {
  const na = value === null || value === undefined;
  const d = delta === null || delta === undefined || Number.isNaN(delta) ? null : delta;
  const good = d === null ? null : higherIsBetter ? d > 0 : d < 0;
  return (
    <div className="metric kpi">
      <div className="k">{color && <span className="swatch" style={{ background: color }} />}{label}{info && <InfoTip text={info} />}</div>
      <div className="kpi-row">
        {na ? <div className="v na">Not available</div> : <div className="v">{unit === "%" ? pct(value) : typeof value === "number" ? value.toLocaleString() : value}</div>}
        {spark}
      </div>
      <div className={`s ${na ? "clamp" : ""}`} title={na ? message : undefined}>{na ? (message || "").replace(/^Not available:\s*/, "") : <>
        {d !== null && Math.abs(d) > 1e-12 && <span className={`delta ${good ? "up" : "down"}`}>{d > 0 ? "▲" : "▼"} {deltaUnit === "pts" ? `${Math.abs(100 * d).toFixed(1)} pts` : Math.abs(d).toLocaleString()}</span>}
        {d !== null && Math.abs(d) <= 1e-12 && <span className="delta flat">no change</span>}
        <span>{sub}</span></>}</div>
    </div>
  );
}

export function Badge({ badge }: { badge: any }) {
  if (!badge) return null;
  return <span className={`badge ${badge.kind}`} title={`Mode ${badge.mode}`}>{badge.label}</span>;
}

export function PageHead({ title, sub, children }: any) {
  return (
    <div className="toolbar">
      <div className="toolbar-title"><h1>{title}</h1>{sub && <div className="sub">{sub}</div>}</div>
      <div className="controls" style={{ margin: 0 }}>{children}</div>
    </div>
  );
}

export function Status({ loading, error, children }: any) {
  if (error) return <div className="problem" role="alert">{error}</div>;
  return <div className="status" aria-live="polite">{loading ? <><span className="spinner" /> Calculating…</> : children}</div>;
}

export function Metric({ label, value, unit = "%", n, message, swatch, sub }: any) {
  const na = value === null || value === undefined;
  return (
    <div className="metric">
      <div className="k">{swatch && <span className="swatch" style={{ background: swatch }} />}{label}</div>
      {na ? <div className="v na">Not available</div> : <div className="v">{unit === "%" ? pct(value) : value}</div>}
      <div className="s">{na ? (message || "").replace(/^Not available:\s*/, "") : sub ?? (n !== undefined ? `${n} evaluated` : "")}</div>
    </div>
  );
}

export function Methodology({ children, title = "Methodology" }: any) {
  return <details className="method"><summary>{title}</summary><div className="body">{children}</div></details>;
}

export function Workflow() {
  const steps = [["Prompt Bank", "curated prompts"], ["Model Responses", "archived · live · replay"], ["Behavioural Scoring", "safety · fairness · factuality"],
    ["Drift Detection", "PELT + permutation test"], ["Subgroup Attribution", "matched prompts, FDR"]];
  return (
    <div className="flow" aria-label="Research workflow">
      {steps.map(([s, d], i) => <span key={s} style={{ display: "contents" }}>
        <span className="step">{s}<small>{d}</small></span>{i < steps.length - 1 && <span className="arrow">→</span>}</span>)}
    </div>
  );
}

export function Field({ label, children }: any) {
  // explicit accessible name: the visible label only (not the option texts inside the select)
  const name = typeof label === "string" ? label : undefined;
  return <label className="field"><span>{label}</span>{isValidElement(children) && name ? cloneElement(children as any, { "aria-label": name }) : children}</label>;
}

// ---------------------------------------------------------------- calculation walkthroughs (collapsed by default)
/** One worked calculation: formula, inputs, intermediate steps, result and a plain-language reading. */
export function Calc({ title, formula, inputs, steps, result, meaning }: {
  title: string; formula: string; inputs: [string, any][]; steps?: string[]; result: string; meaning: string;
}) {
  return (
    <details className="calc">
      <summary>How is this calculated? <span className="muted">· {title}</span></summary>
      <div className="calc-body">
        <div className="calc-formula">{formula}</div>
        <dl className="calc-inputs">{inputs.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v === null || v === undefined ? "—" : String(v)}</dd></div>)}</dl>
        {steps && steps.length > 0 && <ol className="calc-steps">{steps.map((x, i) => <li key={i}>{x}</li>)}</ol>}
        <div className="calc-result">Result: <b>{result}</b></div>
        <p className="calc-meaning">{meaning}</p>
      </div>
    </details>
  );
}

// ---------------------------------------------------------------- report export (no credentials are ever included)
export function ExportBar({ params, label = "Export report" }: { params: Record<string, any> | null; label?: string }) {
  if (!params) return null;
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => [k, String(v)])).toString();
  const href = (fmt: string) => `api/report?${q}&format=${fmt}`;
  return (
    <div className="exportbar" role="group" aria-label={label}>
      <span className="muted small">{label}:</span>
      <a className="btn" href={href("csv")} download>CSV</a>
      <a className="btn" href={href("json")} download>JSON</a>
      <a className="btn" href={href("html")} target="_blank" rel="noopener">PDF (print)</a>
    </div>
  );
}

export const fmt3 = (v: any) => (v === null || v === undefined ? "—" : Number(v).toFixed(3));
