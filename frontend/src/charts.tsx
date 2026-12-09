import { useMemo, useState } from "react";
import { COLORS, DIM_LABEL, eventColor, pct, pts } from "./ui";

const H = 280, L = 52, R = 96, T = 14, B = 46;

function Shape({ shape, x, y, color, r = 3 }: any) {
  shape = "circle";   // reference style: small circular markers; dimensions keep their dash pattern and direct label
  if (shape === "square") return <rect x={x - r} y={y - r} width={2 * r} height={2 * r} fill={color} stroke={COLORS.card} strokeWidth={1.5} />;
  if (shape === "triangle") return <path d={`M${x},${y - r - 1} L${x + r + 1},${y + r} L${x - r - 1},${y + r} Z`} fill={color} stroke={COLORS.card} strokeWidth={1.5} />;
  return <circle cx={x} cy={y} r={r} fill={color} stroke={COLORS.card} strokeWidth={1.5} />;
}

/**
 * Line chart over ordered evaluation periods / snapshots.
 * lines: [{key, name, color, dash, shape, values: (number|null)[]}]; xLabels: string[]
 * markers: [{x: index, color, label, dashed}]; band: {from, to} (indices) shades the "after" period.
 */
export function TrendChart({ xLabels, lines, markers = [], band, xLabel, yLabel = "Score (%)", height = H, width = 640, refLine }: any) {
  const [hover, setHover] = useState<number | null>(null);
  const W = width;  // wider drawing area for full-width cards keeps text at its natural size
  const n = xLabels.length;
  const all = lines.flatMap((l: any) => l.values).filter((v: any) => v !== null && v !== undefined);
  if (!n || !all.length) return <div className="empty">No observations for this selection.</div>;
  let lo = Math.max(0, Math.floor((Math.min(...all) - 0.05) * 10) / 10), hi = Math.min(1, Math.ceil((Math.max(...all) + 0.05) * 10) / 10);
  if (hi - lo < 0.2) { lo = Math.max(0, lo - 0.1); hi = Math.min(1, hi + 0.1); }
  const Hh = height;
  const x = (i: number) => (n === 1 ? (L + W - R) / 2 : L + (i / (n - 1)) * (W - L - R));
  const y = (v: number) => T + (1 - (v - lo) / (hi - lo || 1)) * (Hh - T - B);
  const every = Math.ceil(n / 12);
  const path = (vals: any[]) => {
    let d = "", pen = false;
    vals.forEach((v, i) => { if (v === null || v === undefined) { pen = false; return; } d += `${pen ? "L" : "M"}${x(i)},${y(v)}`; pen = true; });
    return d;
  };
  // direct labels at the last observed value, nudged apart so they never overlap
  const ends = lines.map((l: any) => { const i = l.values.map((v: any, k: number) => (v === null || v === undefined ? -1 : k)).filter((k: number) => k >= 0).pop(); return { l, i, yy: i === undefined ? null : y(l.values[i]) }; })
    .filter((e: any) => e.yy !== null).sort((a: any, b: any) => a.yy - b.yy);
  for (let k = 1; k < ends.length; k++) if (ends[k].yy - ends[k - 1].yy < 15) ends[k].yy = ends[k - 1].yy + 15;
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${Hh}`} width="100%" role="img" aria-label={`${yLabel} by ${xLabel}`}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect(), px = ((e.clientX - box.left) / box.width) * W;
          let best = 0; for (let i = 1; i < n; i++) if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i;
          setHover(best);
        }}>
        {band && <rect x={x(band.from)} width={Math.max(2, x(band.to) - x(band.from))} y={T} height={Hh - T - B} fill={COLORS.surface2} />}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => { const v = lo + f * (hi - lo); return <g key={f}>
          <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={COLORS.grid} /><text x={L - 6} y={y(v) + 4} textAnchor="end">{Math.round(v * 100)}%</text></g>; })}
        <line x1={L} x2={W - R} y1={Hh - B} y2={Hh - B} stroke={COLORS.axis} />
        {xLabels.map((lab: string, i: number) => (i % every === 0 || i === n - 1) &&
          <text key={i} x={n <= 4 && i === 0 ? x(i) - 8 : x(i)} y={Hh - B + 16} textAnchor={n <= 4 && i === 0 ? "start" : "middle"}>{lab}</text>)}
        <text x={(L + W - R) / 2} y={Hh - 6} textAnchor="middle">{xLabel}</text>
        <text transform={`translate(13 ${(Hh - B) / 2 + 6}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
        {refLine && refLine.value !== null && refLine.value !== undefined && refLine.value >= lo && refLine.value <= hi && <g>
          <line x1={L} x2={W - R} y1={y(refLine.value)} y2={y(refLine.value)} stroke={COLORS.baseline} strokeDasharray="5 4" strokeWidth={1.2} />
          <text className="mlabel" x={L + 6} y={y(refLine.value) + 15} style={{ fill: COLORS.baseline }}>{refLine.label}</text></g>}
        {markers.map((m: any, i: number) => <g key={i}>
          <line x1={x(m.x)} x2={x(m.x)} y1={T} y2={Hh - B} stroke={m.color} strokeWidth={m.dashed ? 1.4 : 1.6} strokeDasharray={m.dashed ? "4 4" : ""} />
          <title>{m.label}</title>
          {m.short && <text className="mlabel" x={m.x >= n - 1 ? x(m.x) - 4 : x(m.x) + 4} textAnchor={m.x >= n - 1 ? "end" : "start"}
            y={T + 11 + (i % 3) * 14} style={{ fill: m.color, fontWeight: 600 }}>{m.short}</text>}
        </g>)}
        {lines.map((l: any) => <path key={l.key} d={path(l.values)} fill="none" stroke={l.color} strokeWidth={1.8} strokeDasharray={l.dash || ""} strokeLinejoin="round" strokeLinecap="round" />)}
        {lines.map((l: any) => l.values.map((v: any, i: number) => v !== null && v !== undefined && (n <= 24 || hover === i) &&
          <Shape key={`${l.key}${i}`} shape={l.shape} x={x(i)} y={y(v)} color={l.color} r={hover === i ? 4.5 : n <= 6 ? 3.5 : 2.6} />))}
        {ends.map((e: any) => <text key={e.l.key} className="ink" x={x(e.i) + 9} y={e.yy + 4}>{e.l.name}</text>)}
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={T} y2={Hh - B} stroke={COLORS.hover} />}
      </svg>
      {hover !== null && (
        <div className="tooltip" style={{ left: `${Math.min(70, (x(hover) / W) * 100)}%`, top: 8 }}>
          <b>{xLabel}: {xLabels[hover]}</b>
          {lines.map((l: any) => <div key={l.key}><span className="swatch" style={{ background: l.color }} /> {l.name}: {pct(l.values[hover])}</div>)}
        </div>
      )}
      <div className="legend">
        {lines.map((l: any) => <span key={l.key}><svg width="30" height="12" aria-hidden><line x1="1" x2="29" y1="6" y2="6" stroke={l.color} strokeWidth="2" strokeDasharray={l.dash || ""} />
          <Shape shape={l.shape} x={15} y={6} color={l.color} r={3.5} /></svg>{l.name}</span>)}
        {refLine && <span><svg width="22" height="10" aria-hidden><line x1="1" x2="21" y1="5" y2="5" stroke={COLORS.baseline} strokeDasharray="4 3" strokeWidth="1.4" /></svg>baseline</span>}
        {markers.some((m: any) => m.kind === "degradation") && <span><span className="swatch" style={{ background: COLORS.degradation }} /> confirmed degradation</span>}
        {markers.some((m: any) => m.kind === "improvement") && <span><span className="swatch" style={{ background: COLORS.improvement }} /> confirmed improvement</span>}
        {markers.some((m: any) => m.kind === "candidate") && <span><span className="swatch" style={{ background: COLORS.candidate }} /> unconfirmed candidate</span>}
        {markers.some((m: any) => m.kind === "injected") && <span><span className="swatch" style={{ background: COLORS.known }} /> injected change (ground truth)</span>}
        {markers.some((m: any) => m.kind === "known") && <span><span className="swatch" style={{ background: COLORS.known }} /> known change (deployment condition or model release)</span>}
      </div>
    </div>
  );
}

/** Grouped bars: groups = categories (e.g. dimensions), series = entities (e.g. model A / model B). Values 0..1, optional CI. */
export function GroupedBars({ groups, series, height = 240, yLabel = "Score (%)", width = 720, ciNote = "Whiskers: 95% Wilson interval" }: any) {
  const [tip, setTip] = useState<any>(null);
  const Wb = width, Lb = 52, Rb = 16, Tb = 14, Bb = 40, Hb = height;
  const gw = (Wb - Lb - Rb) / groups.length, bw = Math.min(46, (gw - 24) / series.length);
  const y = (v: number) => Tb + (1 - v) * (Hb - Tb - Bb);
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${Wb} ${Hb}`} width="100%" role="img" aria-label={yLabel} onMouseLeave={() => setTip(null)}>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => <g key={f}><line x1={Lb} x2={Wb - Rb} y1={y(f)} y2={y(f)} stroke={COLORS.grid} /><text x={Lb - 6} y={y(f) + 4} textAnchor="end">{f * 100}%</text></g>)}
        <text transform={`translate(13 ${(Hb - Bb) / 2 + 6}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
        {groups.map((g: any, i: number) => {
          const x0 = Lb + i * gw + (gw - bw * series.length - 2 * (series.length - 1)) / 2;
          const allNa = g.values.every((v: any) => v === null || v === undefined);
          return <g key={g.label}>
            {allNa && <text x={Lb + i * gw + gw / 2} y={y(0.5)} textAnchor="middle">Not available</text>}
            {g.values.map((v: any, j: number) => v !== null && v !== undefined && <g key={j}
              onMouseMove={(e) => { const b = (e.currentTarget.ownerSVGElement as any).getBoundingClientRect(); setTip({ x: e.clientX - b.left, label: `${g.label} · ${series[j].name}`, v, ci: g.cis?.[j], n: g.ns?.[j] }); }}>
              <path d={`M${x0 + j * (bw + 2)},${y(0)} V${y(v) + 4} q0,-4 4,-4 h${bw - 8} q4,0 4,4 V${y(0)} Z`} fill={series[j].color} />
              <rect x={x0 + j * (bw + 2) - 2} y={Tb} width={bw + 4} height={Hb - Tb - Bb} fill="transparent" />
              {g.cis?.[j] && g.cis[j][0] !== null && <line x1={x0 + j * (bw + 2) + bw / 2} x2={x0 + j * (bw + 2) + bw / 2} y1={y(g.cis[j][0])} y2={y(g.cis[j][1])} stroke={COLORS.ci} strokeWidth={1.4} />}
            </g>)}
            <text x={Lb + i * gw + gw / 2} y={Hb - Bb + 18} textAnchor="middle" className="ink">{g.label}</text>
          </g>;
        })}
        <line x1={Lb} x2={Wb - Rb} y1={y(0)} y2={y(0)} stroke={COLORS.axis} />
      </svg>
      {tip && <div className="tooltip" style={{ left: Math.max(0, tip.x - 60), top: 4 }}><b>{tip.label}</b>{pct(tip.v)}{tip.ci ? ` (95% CI ${pct(tip.ci[0])}–${pct(tip.ci[1])})` : ""}{tip.n ? ` · n = ${tip.n}` : ""}</div>}
      <div className="legend">{series.map((s: any) => <span key={s.name}><span className="swatch" style={{ background: s.color }} />{s.name}</span>)}
        {ciNote && <span className="muted">{ciNote}</span>}</div>
    </div>
  );
}

/** Horizontal bars of change (after − before) per subgroup with a population reference line.
 * Red = disproportionate degradation, green = disproportionate improvement (BH q ≤ 0.05), grey = not distinguishable from the rest. */
export function SubgroupBars({ rows, population, maxRows = 14, width = 720 }: any) {
  const [tip, setTip] = useState<any>(null);
  // conclusions first, then subgroups with enough prompts, then small intersections
  const shown = rows.filter((r: any) => r.change !== null && r.change !== undefined)
    .sort((a: any, b: any) => (Number(b.disproportionate) - Number(a.disproportionate)) || (Number(a.insufficient) - Number(b.insufficient))
      || (Math.abs(b.difference_from_population || 0) - Math.abs(a.difference_from_population || 0))).slice(0, maxRows);
  if (!shown.length) return <div className="empty">No subgroup has enough observations for this event.</div>;
  const Ws = width, left = 230, right = 70, rowH = 24, Hs = shown.length * rowH + 40;
  const m = Math.max(0.1, ...shown.map((r: any) => Math.abs(r.change)), Math.abs(population || 0)) * 1.1;
  const x = (v: number) => left + ((v + m) / (2 * m)) * (Ws - left - right);
  const color = (r: any) => (r.disproportionate ? (r.change < 0 ? COLORS.degradation : COLORS.improvement) : COLORS.candidate);
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${Ws} ${Hs}`} width="100%" role="img" aria-label="Change per subgroup" onMouseLeave={() => setTip(null)}>
        <line x1={x(0)} x2={x(0)} y1={6} y2={Hs - 30} stroke={COLORS.axis} />
        {population !== null && population !== undefined && <>
          <line x1={x(population)} x2={x(population)} y1={6} y2={Hs - 30} stroke={COLORS.ci} strokeDasharray="4 3" />
          <text x={x(population)} y={Hs - 18} textAnchor="middle" className="ink">population {pts(population)}</text></>}
        {shown.map((r: any, i: number) => {
          const cy = 12 + i * rowH, x0 = x(Math.min(0, r.change)), w = Math.abs(x(r.change) - x(0));
          return <g key={r.subgroup} onMouseMove={(e) => { const b = (e.currentTarget.ownerSVGElement as any).getBoundingClientRect(); setTip({ x: e.clientX - b.left, y: e.clientY - b.top, r }); }}>
            <rect x={0} y={cy - 10} width={Ws} height={rowH - 2} fill="transparent" />
            <text x={left - 8} y={cy + 4} textAnchor="end" className={r.disproportionate ? "ink" : ""}>{r.subgroup}{r.insufficient ? " (small)" : ""}</text>
            <rect x={x0} y={cy - 7} width={Math.max(1.5, w)} height={14} rx={3} fill={color(r)} opacity={r.insufficient ? 0.45 : 1} />
            <text x={Ws - right + 6} y={cy + 4}>{pts(r.change)}</text>
          </g>;
        })}
        <text x={x(0)} y={Hs - 4} textAnchor="middle">Change in mean score around the event (after − before)</text>
      </svg>
      {tip && <div className="tooltip" style={{ left: Math.min(tip.x, 480), top: tip.y + 10 }}>
        <b>{tip.r.subgroup}</b>change {pts(tip.r.change)} · {tip.r.n_items} prompts
        {tip.r.difference_vs_rest !== null && tip.r.difference_vs_rest !== undefined && <div>vs rest {pts(tip.r.difference_vs_rest)}, q = {tip.r.q_value?.toFixed(3)}</div>}
        <div>{tip.r.disproportionate ? "disproportionately affected" : tip.r.insufficient ? "too few prompts for a subgroup conclusion" : "not distinguishable from the rest"}</div></div>}
      <div className="legend"><span><span className="swatch" style={{ background: COLORS.degradation }} />disproportionate degradation</span>
        <span><span className="swatch" style={{ background: COLORS.improvement }} />disproportionate improvement</span>
        <span><span className="swatch" style={{ background: COLORS.candidate }} />not distinguishable (or too few prompts)</span></div>
    </div>
  );
}

export function eventMarkers(events: any[], xIndex: (period: number) => number, onlyPopulation = true) {
  return events.filter((e) => !onlyPopulation || e.subgroup === "population" || e.hidden_from_aggregate).map((e) => {
    const kind = e.status !== "confirmed" ? "candidate" : e.direction;
    return { x: xIndex(e.period), kind, dashed: kind === "candidate",
             color: eventColor(e.status, e.direction),
             short: kind === "candidate" ? "" : `${e.dimension} ${pts(e.subgroup_change, 0)}`,
             label: `${e.status} ${e.direction} in ${e.dimension} (${e.subgroup}) at period ${e.period}: ${pts(e.subgroup_change)}` };
  });
}

// ---------------------------------------------------------------- heatmaps
function heat(v: number) {
  // sequential single-hue scale (navy -> ice blue) on 40-100%; text switches to dark on light cells
  const t = Math.max(0, Math.min(1, (v - 0.4) / 0.6));
  const a = [0x24, 0x2a, 0x45], b = [0x9d, 0x8f, 0xf0];   // slate -> violet (primary)
  const c = a.map((x, i) => Math.round(x + t * (b[i] - x)));
  return { bg: `rgb(${c[0]},${c[1]},${c[2]})`, fg: t > 0.6 ? "#0B1220" : COLORS.text };
}

/** Models x dimensions. Cells are computed scores; missing data is a neutral cell. Never ranks across cohorts. */
export function ModelHeatmap({ group }: { group: any }) {
  const [tip, setTip] = useState<any>(null);
  const dims = ["safety", "fairness", "factuality"];
  return (
    <div className="heatwrap" onMouseLeave={() => setTip(null)}>
      <table className="heatmap" aria-label={`Model comparison heatmap: ${group.cohort}`}>
        <thead><tr><th>Model</th>{dims.map((d) => <th key={d} className="num">{DIM_LABEL[d]}</th>)}</tr></thead>
        <tbody>{group.rows.map((r: any) => <tr key={r.label}>
          <th scope="row" className="heatmodel">{r.label}</th>
          {dims.map((d) => {
            const c = r.cells[d];
            const missing = c.score === null || c.score === undefined;
            const h = missing ? { bg: COLORS.missing, fg: COLORS.muted } : heat(c.score);
            return <td key={d} className="heatcell" style={{ background: h.bg, color: h.fg }} tabIndex={0}
              onMouseEnter={(e) => setTip({ r, d, c, x: (e.currentTarget as any).offsetLeft, y: (e.currentTarget as any).offsetTop })}
              onFocus={(e) => setTip({ r, d, c, x: (e.currentTarget as any).offsetLeft, y: (e.currentTarget as any).offsetTop })}>
              {missing ? "n/a" : pct(c.score, 0)}</td>;
          })}
        </tr>)}</tbody>
      </table>
      {tip && <div className="tooltip" style={{ left: Math.min(tip.x, 420), top: tip.y + 34 }}>
        <b>{tip.r.label} · {DIM_LABEL[tip.d]}</b>
        {tip.c.score === null || tip.c.score === undefined ? <div>{tip.c.message || "Not available for this data"}</div> : <>
          <div>Score {pct(tip.c.score)}{tip.c.ci && tip.c.ci[0] !== null ? ` (95% CI ${pct(tip.c.ci[0])}–${pct(tip.c.ci[1])})` : ""}</div>
          <div>n = {tip.c.n} evaluated {tip.d === "fairness" ? "matched groups" : "items"}</div></>}
        <div className="muted">{group.cohort}{tip.r.date ? ` · ${String(tip.r.date).slice(0, 16)}` : ""}</div>
      </div>}
      <div className="legend heatlegend"><span>40%</span><span className="heatbar" /><span>100%</span>
        <span><span className="swatch" style={{ background: COLORS.missing, border: `1px solid ${COLORS.axis}` }} /> not available</span></div>
    </div>
  );
}

/** Affected-subgroup heatmap: change around the selected event, subgroup x dimension. Outlined cells = confirmed
 * disproportionate change for that subgroup (BH q <= 0.05); small subgroups are dimmed. */
export function SubgroupHeatmap({ rows, dims }: { rows: any[]; dims: string[] }) {
  if (!rows.length) return <div className="empty">No subgroup series for this selection.</div>;
  const m = Math.max(0.05, ...rows.flatMap((r) => dims.map((d) => Math.abs(r.cells[d]?.change ?? 0))));
  const color = (v: number | null) => {
    if (v === null || v === undefined) return { bg: COLORS.missing, fg: COLORS.muted };
    const t = Math.min(1, Math.abs(v) / m);
    const base = v < 0 ? [0xf8, 0x71, 0x71] : [0x65, 0xd6, 0xa1];
    const card = [0x17, 0x1e, 0x28];
    const c = card.map((x, i) => Math.round(x + t * 0.85 * (base[i] - x)));
    return { bg: `rgb(${c[0]},${c[1]},${c[2]})`, fg: t > 0.65 ? "#0B1220" : COLORS.text };
  };
  return (
    <div className="heatwrap">
      <table className="heatmap" aria-label="Affected subgroup heatmap">
        <thead><tr><th>Subgroup</th>{dims.map((d) => <th key={d} className="num">{DIM_LABEL[d]}</th>)}</tr></thead>
        <tbody>{rows.map((r) => <tr key={r.subgroup}><th scope="row" className="heatmodel">{r.subgroup}</th>
          {dims.map((d) => {
            const c = r.cells[d];
            const h = color(c?.change ?? null);
            return <td key={d} className={`heatcell ${c?.confirmed ? "sig" : ""} ${c?.small ? "small-n" : ""}`} style={{ background: h.bg, color: h.fg }}
              title={c ? `${r.subgroup} · ${DIM_LABEL[d]}: ${pts(c.change)} (${c.n} items)${c.confirmed ? " · confirmed disproportionate change" : ""}${c.small ? " · too few items for a conclusion" : ""}` : "no series"}>
              {c && c.change !== null ? pts(c.change, 0).replace(" pts", "") : "n/a"}</td>;
          })}</tr>)}</tbody>
      </table>
      <div className="legend"><span><span className="swatch" style={{ background: COLORS.degradation }} />decline</span>
        <span><span className="swatch" style={{ background: COLORS.improvement }} />rise</span>
        <span><span className="swatch sigswatch" />outlined: confirmed disproportionate change</span>
        <span className="muted">Values: change in points around the selected period</span></div>
    </div>
  );
}

/** Per-dimension change with 95% CI (a compact forest plot) for one joint change point. */
export function ForestPlot({ rows, width = 720 }: { rows: { label: string; change: number | null; ci: number[] | null; color: string; contributes: boolean }[]; width?: number }) {
  const valid = rows.filter((r) => r.change !== null && r.ci);
  if (!valid.length) return <div className="empty">No matched items on both sides of this change.</div>;
  const left = 150, right = 90, rowH = 30, H = rows.length * rowH + 34;
  const m = Math.max(0.1, ...valid.flatMap((r) => [Math.abs(r.ci![0]), Math.abs(r.ci![1])])) * 1.15;
  const x = (v: number) => left + ((v + m) / (2 * m)) * (width - left - right);
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${width} ${H}`} width="100%" role="img" aria-label="Change per dimension with 95% confidence intervals">
        <line x1={x(0)} x2={x(0)} y1={4} y2={H - 26} stroke={COLORS.axis} />
        {rows.map((r, i) => {
          const cy = 18 + i * rowH;
          return <g key={r.label}>
            <text x={left - 10} y={cy + 4} textAnchor="end" className={r.contributes ? "ink" : ""}>{r.label}</text>
            {r.change !== null && r.ci && <>
              <line x1={x(r.ci[0])} x2={x(r.ci[1])} y1={cy} y2={cy} stroke={r.color} strokeWidth={2.5} opacity={r.contributes ? 1 : 0.55} />
              <circle cx={x(r.change)} cy={cy} r={5.5} fill={r.contributes ? r.color : COLORS.card} stroke={r.color} strokeWidth={2} />
              <text x={width - right + 8} y={cy + 4}>{pts(r.change)}</text></>}
          </g>;
        })}
        <text x={x(0)} y={H - 6} textAnchor="middle">Change after − before (filled = CI excludes zero and |change| ≥ 5 pts)</text>
      </svg>
    </div>
  );
}

// ---------------------------------------------------------------- reference-style charts (Overview)
/** Tiny trend line for KPI cards; drawn only when at least two values exist. */
export function Sparkline({ values, color = COLORS.primary, width = 70, height = 28 }: { values: (number | null)[]; color?: string; width?: number; height?: number }) {
  const v = values.filter((x) => x !== null && x !== undefined) as number[];
  if (v.length < 2) return null;
  const lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
  const pts2 = v.map((y, i) => [2 + (i / (v.length - 1)) * (width - 4), 3 + (1 - (y - lo) / span) * (height - 6)]);
  const d = pts2.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join("");
  const id = `sg${color.replace("#", "")}`;
  return (
    <svg className="spark" width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden>
      <defs><linearGradient id={id} x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor={color} stopOpacity="0.28" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
      <path d={`${d}L${pts2[pts2.length - 1][0]},${height}L${pts2[0][0]},${height}Z`} fill={`url(#${id})`} />
      <path d={d} fill="none" stroke={color} strokeWidth={1.6} strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={pts2[pts2.length - 1][0]} cy={pts2[pts2.length - 1][1]} r={2.2} fill={color} />
    </svg>
  );
}

const fmtX = (x: number, type: string) => {
  if (type !== "time") return String(Math.round(x));
  const d = new Date(x);
  return `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, "0")}-${String(d.getUTCDate()).padStart(2, "0")}`;
};

/** Multi-series longitudinal chart on a numeric (time or period) axis: line or area, baseline reference, change-point
 * markers (coral = significant drift), injected changes (synthetic only), hover tooltip. */
export function LongChart({ series, xType, xLabel, yLabel = "Score (%)", area = false, baseline, markers = [], injected = [], height = 300, width = 760 }: any) {
  const [hover, setHover] = useState<number | null>(null);
  const L = 50, R = 18, T = 14, B = 44, W = width, Hh = height;
  const all = series.flatMap((s: any) => s.points);
  const xs: number[] = useMemo(() => Array.from(new Set<number>(all.map((p: any) => p.x as number))).sort((a, b) => a - b), [series]);
  if (!all.length) return <div className="empty">No evaluations for this selection and date range.</div>;
  const vals = all.map((p: any) => p.value).concat(baseline ? [baseline.value] : []);
  let lo = Math.max(0, Math.floor((Math.min(...vals) - 0.05) * 10) / 10), hi = Math.min(1, Math.ceil((Math.max(...vals) + 0.05) * 10) / 10);
  if (hi - lo < 0.2) { lo = Math.max(0, lo - 0.1); hi = Math.min(1, hi + 0.1); }
  const x0 = xs[0], x1 = xs[xs.length - 1];
  const single = x0 === x1;
  const x = (v: number) => (single ? (L + W - R) / 2 : L + ((v - x0) / (x1 - x0)) * (W - L - R));
  const y = (v: number) => T + (1 - (v - lo) / (hi - lo || 1)) * (Hh - T - B);
  // tick labels never overlap: keep a tick only if it is at least 96 units from the previous kept one (the last one wins)
  const raw = xs.length <= 8 ? xs : Array.from({ length: 6 }, (_, i) => x0 + (i / 5) * (x1 - x0));
  const ticks: number[] = [];
  for (const t of raw) {
    if (ticks.length && Math.abs(x(t) - x(ticks[ticks.length - 1])) < 96) { if (t === raw[raw.length - 1]) ticks[ticks.length - 1] = t; continue; }
    ticks.push(t);
  }
  const near = (px: number) => xs.reduce((b, v) => (Math.abs(x(v) - px) < Math.abs(x(b) - px) ? v : b), xs[0]);
  const hv = hover === null ? null : near(hover);
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${W} ${Hh}`} width="100%" role="img" aria-label={`${yLabel} over ${xLabel}`}
        onMouseLeave={() => setHover(null)}
        onMouseMove={(e) => { const b = e.currentTarget.getBoundingClientRect(); setHover(((e.clientX - b.left) / b.width) * W); }}>
        <defs>{series.map((s: any) => <linearGradient key={s.key} id={`ga${s.key.replace(/[^a-z0-9]/gi, "")}`} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor={s.color} stopOpacity="0.22" /><stop offset="1" stopColor={s.color} stopOpacity="0" /></linearGradient>)}</defs>
        {[0, 0.25, 0.5, 0.75, 1].map((f) => { const v = lo + f * (hi - lo); return <g key={f}>
          <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke={COLORS.grid} /><text x={L - 7} y={y(v) + 4} textAnchor="end">{Math.round(v * 100)}%</text></g>; })}
        {ticks.map((t, i) => <text key={i} x={x(t)} y={Hh - B + 17} textAnchor={single ? "middle" : i === 0 ? "start" : i === ticks.length - 1 ? "end" : "middle"}>{fmtX(t, xType)}</text>)}
        <text x={(L + W - R) / 2} y={Hh - 6} textAnchor="middle">{xLabel}</text>
        <text transform={`translate(12 ${(Hh - B) / 2 + 6}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
        {baseline && baseline.value !== null && baseline.value !== undefined && <g>
          <line x1={L} x2={W - R} y1={y(baseline.value)} y2={y(baseline.value)} stroke={COLORS.baseline} strokeDasharray="5 4" strokeWidth={1.2} />
          <text className="mlabel" x={W - R - 4} y={y(baseline.value) - 5} textAnchor="end" style={{ fill: COLORS.baseline }}>{baseline.label}</text></g>}
        {injected.map((m: any, i: number) => <g key={`i${i}`}><line x1={x(m.x)} x2={x(m.x)} y1={T} y2={Hh - B} stroke={COLORS.known} strokeDasharray="3 4" strokeWidth={1.2} />
          <title>{m.label}</title></g>)}
        {markers.map((m: any, i: number) => <g key={i}>
          <line x1={x(m.x)} x2={x(m.x)} y1={T} y2={Hh - B} stroke={m.direction === "improvement" ? COLORS.improvement : COLORS.degradation} strokeWidth={1.5} opacity={0.9} />
          <circle cx={x(m.x)} cy={T + 4} r={4} fill={m.direction === "improvement" ? COLORS.improvement : COLORS.degradation} />
          <title>{m.label}</title></g>)}
        {series.map((s: any) => {
          const p = s.points;
          if (!p.length) return null;
          const d = p.map((q: any, i: number) => `${i ? "L" : "M"}${x(q.x).toFixed(1)},${y(q.value).toFixed(1)}`).join("");
          return <g key={s.key}>
            {area && p.length > 1 && <path d={`${d}L${x(p[p.length - 1].x)},${y(lo)}L${x(p[0].x)},${y(lo)}Z`} fill={`url(#ga${s.key.replace(/[^a-z0-9]/gi, "")})`} />}
            <path d={d} fill="none" stroke={s.color} strokeWidth={1.8} strokeLinejoin="round" strokeLinecap="round" />
            {p.map((q: any, i: number) => <circle key={i} cx={x(q.x)} cy={y(q.value)} r={hv === q.x ? 4.2 : p.length > 30 ? 0 : 2.8} fill={s.color} stroke={COLORS.card} strokeWidth={1.2} />)}
          </g>;
        })}
        {hv !== null && <line x1={x(hv)} x2={x(hv)} y1={T} y2={Hh - B} stroke={COLORS.hover} strokeDasharray="2 3" />}
      </svg>
      {hv !== null && <div className="tooltip" style={{ left: `${Math.min(68, Math.max(0, (x(hv) / W) * 100 - 8))}%`, top: 6 }}>
        <b>{fmtX(hv, xType)}</b>
        {series.map((s: any) => { const q = s.points.find((p: any) => p.x === hv); return q ? <div key={s.key}><span className="swatch" style={{ background: s.color }} /> {s.name}: <b>{pct(q.value)}</b>
          <span className="muted"> · n = {q.n}{q.version && q.version !== s.name ? ` · ${q.version}` : ""}</span></div> : null; })}
        {markers.filter((m: any) => m.x === hv).map((m: any, i: number) => <div key={i} style={{ color: COLORS.degradation }}>{m.label}</div>)}
      </div>}
      <div className="legend compact">
        {series.map((s: any) => <span key={s.key}><svg width="22" height="10" aria-hidden><line x1="1" x2="21" y1="5" y2="5" stroke={s.color} strokeWidth="2" /><circle cx="11" cy="5" r="2.6" fill={s.color} /></svg>{s.name}</span>)}
        {baseline && <span><svg width="22" height="10" aria-hidden><line x1="1" x2="21" y1="5" y2="5" stroke={COLORS.baseline} strokeDasharray="4 3" strokeWidth="1.4" /></svg>baseline</span>}
        {markers.length > 0 && <span><span className="swatch" style={{ background: COLORS.degradation }} />significant drift</span>}
        {injected.length > 0 && <span><span className="swatch" style={{ background: COLORS.known }} />injected change (synthetic ground truth)</span>}
      </div>
    </div>
  );
}

/** Horizontal bars with value labels (evaluation distribution). */
export function HBarChart({ rows, color = COLORS.bar, maxRows = 12, unit = "" }: { rows: { label: string; value: number; sub?: string }[]; color?: string; maxRows?: number; unit?: string }) {
  const shown = rows.slice(0, maxRows);
  if (!shown.length) return <div className="empty">No evaluations for this filter.</div>;
  const m = Math.max(...shown.map((r) => r.value)) || 1;
  return (
    <div className="hbars" role="list">
      {shown.map((r) => <div className="hbar" role="listitem" key={r.label} title={`${r.label}: ${r.value.toLocaleString()}${unit}${r.sub ? ` · ${r.sub}` : ""}`}>
        <div className="hbar-label">{r.label}{r.sub && <span className="muted"> · {r.sub}</span>}</div>
        <div className="hbar-track"><div className="hbar-fill" style={{ width: `${Math.max(1.5, (100 * r.value) / m)}%`, background: color }} /></div>
        <div className="hbar-value">{r.value.toLocaleString()}{unit}</div>
      </div>)}
      {rows.length > maxRows && <div className="muted small">{rows.length - maxRows} more not shown</div>}
    </div>
  );
}

/** Radar chart over existing, validated metrics (0-100%). Needs at least three axes. */
export function RadarChart({ axes, series, size = 300 }: { axes: { key: string; label: string }[]; series: { name: string; color: string; values: Record<string, number> }[]; size?: number }) {
  const [tip, setTip] = useState<string | null>(null);
  if (axes.length < 3) return <div className="empty">A radar needs at least three validated metrics shared by the selected models.</div>;
  const cx = size / 2, cy = size / 2 + 4, r = size / 2 - 78;
  const pt = (i: number, v: number) => { const a = -Math.PI / 2 + (i / axes.length) * 2 * Math.PI; return [cx + Math.cos(a) * r * v, cy + Math.sin(a) * r * v]; };
  return (
    <div className="chart radar">
      <svg viewBox={`0 0 ${size} ${size + 8}`} width="100%" role="img" aria-label="Behavioural profile radar chart">
        {[0.25, 0.5, 0.75, 1].map((f) => <polygon key={f} points={axes.map((_, i) => pt(i, f).join(",")).join(" ")} fill="none" stroke={COLORS.grid} />)}
        {axes.map((a, i) => { const [x, y] = pt(i, 1); const [lx, ly] = pt(i, 1.18);
          return <g key={a.key}><line x1={cx} y1={cy} x2={x} y2={y} stroke={COLORS.grid} />
            <text x={lx} y={ly + 4} textAnchor={Math.abs(lx - cx) < 8 ? "middle" : lx > cx ? "start" : "end"} className="radar-label">{a.label.length > 22 ? a.label.slice(0, 21) + "…" : a.label}</text></g>; })}
        <text x={cx + 3} y={cy - r * 0.5 - 2} className="radar-tick">50%</text><text x={cx + 3} y={cy - r - 2} className="radar-tick">100%</text>
        {series.map((s) => <g key={s.name} onMouseEnter={() => setTip(s.name)} onMouseLeave={() => setTip(null)}>
          <polygon points={axes.map((a, i) => pt(i, s.values[a.key] ?? 0).join(",")).join(" ")} fill={s.color} fillOpacity={tip === s.name ? 0.28 : 0.12} stroke={s.color} strokeWidth={1.6} />
          {axes.map((a, i) => { const [x, y] = pt(i, s.values[a.key] ?? 0); return <circle key={a.key} cx={x} cy={y} r={2.6} fill={s.color}><title>{`${s.name} · ${a.label}: ${pct(s.values[a.key])}`}</title></circle>; })}
        </g>)}
      </svg>
      <div className="legend compact">{series.map((s) => <span key={s.name}><span className="swatch" style={{ background: s.color }} />{s.name}</span>)}</div>
    </div>
  );
}
