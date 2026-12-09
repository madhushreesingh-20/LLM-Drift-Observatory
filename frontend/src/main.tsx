import "./styles.css";
import { createRoot } from "react-dom/client";
import { useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { AppCtx } from "./ui";
import { Overview } from "./page_overview";
import { Archive } from "./page_archive";
import { Monitor } from "./page_monitor";
import { Evaluate } from "./page_evaluate";
import { Drift } from "./page_drift";
import { Simulation } from "./page_simulation";

// Navigation: every entry maps to functionality that exists in the backend. Hash routes of earlier versions stay valid.
const PAGES: [string, string, string, any][] = [
  ["overview", "Overview", "Research summary", Overview],
  ["monitor", "Live Monitoring", "Runs, schedules, baseline", Monitor],
  ["evaluate", "Model Evaluation", "Single prompt, prompt bank", Evaluate],
  ["archive", "Historical Audit", "Archived responses", Archive],
  ["drift", "Drift Detection", "Change points (PELT)", (p: any) => <Drift section="drift" {...p} />],
  ["subgroups", "Subgroup Analysis", "Attribution, disparities", (p: any) => <Drift section="subgroups" {...p} />],
  ["simulation", "Simulation", "Detector validation", Simulation],
];

function Icon() {
  // minimal research mark: a trend line crossing a change point
  return <svg className="logo" viewBox="0 0 24 24" width="22" height="22" aria-hidden>
    <rect x="1" y="1" width="22" height="22" rx="6" fill="#7361D9" />
    <path d="M5 15 L9 12 L12 13.5 L15 8 L19 9.5" fill="none" stroke="#F1F5F9" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    <line x1="15" y1="5" x2="15" y2="19" stroke="#F87171" strokeWidth="1.4" strokeDasharray="2 2" />
  </svg>;
}

function App() {
  const [route, setRoute] = useState(location.hash.slice(1) || "overview");
  const [tick, setTick] = useState(0);
  const [modes, setModes] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [problem, setProblem] = useState("");
  useEffect(() => {
    const onHash = () => setRoute(location.hash.slice(1) || "overview");
    window.addEventListener("hashchange", onHash);
    let stop = false, attempt = 0;
    const check = async () => {           // wait for real readiness, never spin forever
      try {
        const h = await api("api/health");
        if (stop) return;
        setHealth(h);
        if (h.ready) { setProblem(""); setModes(await api("api/modes")); return; }
        setProblem(`The backend is preparing the demonstration data (${h.problem}).`);
      } catch (e: any) { if (!stop) setProblem(e.message); }
      if (!stop && ++attempt < 40) setTimeout(check, 1500);
      else if (!stop) setProblem("The backend did not become ready. Close it and run scripts\\start_all.bat again.");
    };
    check();
    // live monitoring status in the header (lightweight: one small request every 10 s)
    const poll = setInterval(() => { api("api/health").then((h) => { if (!stop) setHealth(h); }).catch(() => {}); }, 10000);
    return () => { stop = true; clearInterval(poll); window.removeEventListener("hashchange", onHash); };
  }, []);
  const ctx = useMemo(() => ({ tick, modes }), [tick, modes]);
  const page = PAGES.find((p) => p[0] === route) || PAGES[0];
  const Page = page[3];
  const sch = health?.scheduler;
  const live = health?.monitoring_active;
  return (
    <AppCtx.Provider value={ctx}>
      <div className="shell">
        <nav aria-label="Pages">
          <div className="brand"><Icon /><div><div className="brand-name">LLM Drift Observatory</div><div className="tagline">Safety · Fairness · Factuality</div></div></div>
          <div className="navlist">
            {PAGES.map(([id, name, hint]) => <a key={id} href={`#${id}`} className={page[0] === id ? "on" : ""} aria-current={page[0] === id ? "page" : undefined} title={hint}>
              <span className="navdot" />{name}</a>)}
          </div>
          <div className="foot">
            <button onClick={() => setTick((t) => t + 1)} title="Reload dataset metadata and the analysis on this page">Refresh</button>
            {health && <div>v{health.version} · {health.archived_responses} archived responses · {health.prompts} prompts
              {sch?.active_schedules ? ` · ${sch.active_schedules} schedule(s) active` : ""}</div>}
          </div>
        </nav>
        <div className="workspace">
          <header className="topbar">
            <div className="crumb"><span className="crumb-app">LLM Drift Observatory</span><span className="crumb-sep">/</span><span className="crumb-page">{page[1]}</span></div>
            <div className="topbar-right">
              <span className={`livepill ${live ? "on" : sch?.active_schedules ? "sched" : ""}`} title={sch?.next_run_at ? `next scheduled run ${sch.next_run_at} UTC` : "no automatic schedule active"}>
                <span className="dot" />{live ? "Monitoring job running" : sch?.active_schedules ? `${sch.active_schedules} schedule${sch.active_schedules > 1 ? "s" : ""} active` : "Monitoring idle"}
              </span>
            </div>
          </header>
          <main>
            {problem && !modes && <div className="problem" role="alert">{problem}</div>}
            {modes ? <Page key={page[0]} /> : !problem && <div className="status"><span className="spinner" /> Connecting to the backend…</div>}
          </main>
        </div>
      </div>
    </AppCtx.Provider>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
