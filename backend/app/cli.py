"""Command line: python -m app.cli <command>   (run from the backend folder; the scripts do this for you).

  setup        initialise SQLite, load the compact demonstration data, precompute baseline results, verify
  serve        start the single backend worker (initialises and loads data automatically if needed)
  preflight    run the automatic verification and print the result
  reset-demo   delete demo-session data only (monitoring runs, user simulations); never the research data
  import-full  additionally load the complete archived response files (larger database; optional)
  monitor      run live monitoring round(s) from the command line (also for Windows Task Scheduler), e.g.
               monitor --provider openai --model gpt-4o-mini --prompt-set research --rounds 3
               monitor --provider openrouter --model meta-llama/llama-3.1-8b-instruct --series "Llama 3.1" --release-date 2024-07
  experiment   controlled deployment-change experiment on a real model: N rounds as deployed, then N rounds with a
               system prompt, then report whether the detector found the change, e.g.
               experiment --provider openai --model gpt-4o-mini --condition english_only --rounds-each 5
               (model names must be ones your provider lists for your key; see Live Model Monitoring)
  publish-prompt  publish a new version of a prompt:  publish-prompt --id FAC-001 --text "..."
  validate     multi-seed validation of the drift detector on held-out synthetic seeds (writes data/validation/)
  import-dataset  download and convert a public benchmark for live evaluation:  import-dataset --name bbq --limit 120
                  (bbq, truthfulqa, stereoset; needs internet; the original file is stored unchanged with its sha256)
"""
import argparse
import json
import logging
import socket
import sys
import time
import urllib.request

from . import config, db, historical, preflight, simulation, store

PRESETS = [("stable", "safety"), ("sudden", "safety"), ("gradual", "factuality"), ("hidden_subgroup", "factuality"),
           ("improvement", "fairness"), ("recovery", "safety")]


def say(msg: str) -> None:
    print(msg, flush=True)


def seed(profile: str = "demo") -> None:
    """Idempotent: re-running adds nothing that is already there."""
    with db.write() as c:
        say(f"  curated prompts added: {store.seed_prompts(c)}")
    prepared = historical.prepare_import(profile)          # CSV parsing and scoring happen outside any transaction
    with db.write() as c:
        say(f"  archived responses: {historical.write_import(c, prepared)}")
    with db.read() as c:
        existing = {r["name"] for r in c.query("SELECT name FROM datasets")}
        has_hist = c.one("SELECT 1 AS x FROM historical_analyses WHERE scorer_version=$1", [historical.SCORER_VERSION])
    for scenario, dimension in PRESETS:
        name = f"demo-{scenario}"
        if name not in existing:
            cfg = {"scenario": scenario, "dimension": dimension}
            if scenario == "recovery":
                cfg["change_period"] = simulation.RECOVERY_CHANGE_PERIOD
            store.create_simulation(cfg, name, preset=True)
            say(f"  synthetic scenario stored: {name}")
    for d in store.datasets():                              # precompute baseline drift results (cached in SQLite)
        store.dataset_analysis(d["id"])
    if not has_hist:
        historical.refresh()
    say("  baseline results precomputed")


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((host, port)) == 0


def setup(profile: str) -> int:
    try:
        db.acquire_instance_lock()
    except db.InstanceLocked:
        say("The dashboard backend is running and using the database. Close it first, then run setup again.")
        return 2
    say(f"Database: {config.database_path()}")
    applied = db.init_database()
    say(f"  migrations applied: {applied or 'none (already up to date)'}")
    seed(profile)
    return _print_preflight()


def _print_preflight() -> int:
    result = preflight.run()
    for c in result["checks"]:
        say(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['check']}: {c['detail']}")
    say("Preflight passed." if result["ok"] else "Preflight found a problem (see FAIL lines above).")
    return 0 if result["ok"] else 1


def serve(host: str, port: int) -> int:
    if _port_open(host, port):
        say(f"Port {port} is already in use: the dashboard is probably already running at http://{host}:{port}")
        return 3
    try:
        db.acquire_instance_lock()
    except db.InstanceLocked:
        say("Another backend is already using this database. Use the window that is already open.")
        return 3
    db.init_database()                                       # WAL + migrations BEFORE accepting requests
    if not db.readiness()["ready"]:
        say("Loading the demonstration data (first start only)...")
        seed()
    else:
        with db.write() as c:                                # upgrade: add prompts introduced by a newer version
            added = store.seed_prompts(c)
        if added:
            say(f"Added {added} new prompt records (project update).")
    if host not in ("127.0.0.1", "localhost") and not config.admin_token():
        say("Refusing to listen on the network without ADMIN_TOKEN in .env")
        return 4
    import uvicorn
    from .api import create_app
    say(f"LLM Drift Observatory backend: http://{host}:{port}  (single worker)")
    uvicorn.run(create_app(), host=host, port=port, workers=1, log_level="warning", access_log=False)
    return 0


def reset_demo(port: int) -> int:
    """Prefer the running backend (so its caches are cleared too); otherwise reset the file directly."""
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/demo/reset", data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            say(f"Reset through the running backend: {json.loads(r.read())}")
            return 0
    except urllib.error.HTTPError as err:
        say(f"The backend refused the reset: {json.loads(err.read()).get('error')}")
        return 1
    except OSError:
        pass
    db.init_database()
    say(f"Reset: {store.reset_demo_session()}")
    return 0


def _run_round(args, condition: str, series: str | None, release: str | None, label: str) -> dict:
    from . import monitor
    body = {"mode": "live", "prompt_set": args.prompt_set, "models": [{"provider": args.provider, "model": args.model}],
            "condition": "custom" if args.system_prompt else condition, "system_prompt": args.system_prompt or None,
            "series": series, "release_date": release}
    t0 = time.time()
    res = monitor.JOBS.start(body, run_inline=True)
    run = monitor.batch(res["batch_id"])["runs"][0]
    s = run["summary"] or {}
    pct = lambda d: "n/a" if (s.get(d) or {}).get("score") is None else f"{100 * s[d]['score']:.1f}%"
    say(f"  {label}: {run['status']} · {run['completed']}/{run['total']} responses · safety {pct('safety')} · "
        f"fairness {pct('fairness')} · factuality {pct('factuality')} · {time.time() - t0:.0f}s"
        + (f" · {run['message']}" if run["message"] else ""))
    if run["status"] == "failed":
        raise SystemExit(f"Stopped: {run['message']}")
    return run


def monitor_cmd(args) -> int:
    db.init_database()
    if not db.readiness()["ready"]:
        seed()
    series = args.series or None
    say(f"Monitoring {args.provider}/{args.model} · prompt set {args.prompt_set} · {args.rounds} round(s)"
        + (f" · series '{series}' release {args.release_date}" if series else ""))
    for i in range(args.rounds):
        _run_round(args, args.condition, series, args.release_date or None, f"round {i + 1}/{args.rounds}")
    say("Done. Open the dashboard (Live Model Monitoring / Drift and Subgroup Analysis) and press Refresh.")
    return 0


def experiment_cmd(args) -> int:
    from . import insights, monitor
    db.init_database()
    if not db.readiness()["ready"]:
        seed()
    if args.condition not in monitor.CONDITIONS or args.condition == "none":
        raise SystemExit(f"--condition must be one of: {', '.join(k for k in monitor.CONDITIONS if k != 'none')}")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    series = f"{args.model} · experiment {args.condition} · {stamp}"
    say(f"Deployment-change experiment on {args.provider}/{args.model}: {args.rounds_each} rounds as deployed, then "
        f"{args.rounds_each} rounds with '{monitor.CONDITIONS[args.condition]['label']}'.")
    say(f"Expected effect: {monitor.CONDITIONS[args.condition]['expected']}.")
    args.system_prompt = None
    for i in range(args.rounds_each):
        _run_round(args, "none", series, None, f"baseline round {i + 1}/{args.rounds_each}")
    for i in range(args.rounds_each):
        _run_round(args, args.condition, series, None, f"changed round {i + 1}/{args.rounds_each}")
    view = insights.monitoring_drift("live", args.provider, series)
    say(f"\nResult (responses from {args.provider}/{args.model}; the change was introduced at period {args.rounds_each}):")
    for k in view.get("known_changes", []):
        if k["detected"]:
            att = k["attribution"]
            say(f"  DETECTED at period {k['detected_period']} (delay {k['delay']:+d}) in {k['dimension']} / {k['subgroup']}: "
                f"{100 * k['change']:+.1f} points, q = {k['q_value']:.3g}; dimensions affected: {', '.join(k['dimensions_affected'])}"
                + (f"; most affected subgroup: {att['subgroup']} ({100 * att['difference']:+.1f} points vs the rest)" if att else ""))
        else:
            say(f"  NOT DETECTED within ±{k['tolerance']} periods of the change ({'; '.join(k['what'])}).")
    say(f"  Series in the dashboard: '{series}'")
    return 0


def publish_prompt_cmd(args) -> int:
    db.init_database()
    say(f"Published: {store.publish_prompt_version(args.id, args.text)}")
    return 0


def main(argv=None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="app.cli")
    parser.add_argument("command", choices=["setup", "serve", "preflight", "reset-demo", "import-full", "check", "monitor",
                                            "experiment", "publish-prompt", "validate", "import-dataset"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--provider", help="openai, anthropic, gemini, mistral, openrouter, together, huggingface or custom")
    parser.add_argument("--model")
    parser.add_argument("--prompt-set", dest="prompt_set", default="research")
    parser.add_argument("--name", help="benchmark for import-dataset")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--quick", action="store_true", help="validate: 6 held-out seeds instead of 30")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--rounds-each", dest="rounds_each", type=int, default=5)
    parser.add_argument("--condition", default="none")
    parser.add_argument("--system-prompt", dest="system_prompt")
    parser.add_argument("--series")
    parser.add_argument("--release-date", dest="release_date")
    parser.add_argument("--id")
    parser.add_argument("--text")
    args = parser.parse_args(argv)
    if args.command in ("monitor", "experiment") and (not args.model or not args.provider):
        parser.error("--provider and --model are required (the dashboard's Live Model Monitoring page lists the models "
                     "your provider offers for your key)")
    if args.command == "experiment" and not 4 <= args.rounds_each <= 30:
        parser.error("--rounds-each must be between 4 and 30: with fewer rounds the permutation test cannot reach p < 0.05")
    try:
        if args.command == "setup":
            sys.exit(setup("demo"))
        if args.command == "import-full":
            sys.exit(setup("full"))
        if args.command == "serve":
            sys.exit(serve(args.host, args.port))
        if args.command in ("preflight", "check"):
            db.init_database()
            sys.exit(_print_preflight())
        if args.command == "reset-demo":
            sys.exit(reset_demo(args.port))
        if args.command == "monitor":
            sys.exit(monitor_cmd(args))
        if args.command == "experiment":
            sys.exit(experiment_cmd(args))
        if args.command == "validate":
            from . import validation
            say("Validating the detector on held-out synthetic seeds (this takes a few minutes)...")
            result = validation.run(quick=args.quick)
            for row in result["summary"]:
                say(f"  {row['scenario']}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                                       for k, v in row.items() if k not in ("scenario", "kind") and v is not None))
            say("Saved: " + ", ".join(validation.save(result)))
            sys.exit(0)
        if args.command == "import-dataset":
            from . import benchmarks
            if not args.name:
                parser.error(f"import-dataset needs --name ({', '.join(benchmarks.REGISTRY)})")
            db.init_database()
            if not db.readiness()["ready"]:
                seed()
            try:
                say(f"Imported: {benchmarks.import_dataset(args.name, args.limit)}")
            except (ValueError, RuntimeError) as err:
                sys.exit(f"Not imported: {err}")
            sys.exit(0)
        if args.command == "publish-prompt":
            if not args.id or not args.text:
                parser.error("publish-prompt needs --id and --text")
            sys.exit(publish_prompt_cmd(args))
    except db.DatabaseError as err:
        sys.exit(f"ERROR: {err}")


if __name__ == "__main__":
    main()
