# LLM Drift Observatory

**Longitudinal Drift Attribution for Large Language Models: A Subgroup-Aware Framework for Safety, Fairness and Factuality.**

A five-page research dashboard (Python + Starlette + SQLite backend, React + TypeScript + custom SVG charts) that monitors
LLM behaviour over time, scores safety, fairness and factuality together, detects statistically significant drift with
change-point detection, and names the subgroups that were disproportionately affected.

## Quick start (Windows, VS Code terminal)

You need Python 3.12 or 3.13. Node.js is not needed: the built dashboard is included. Open the project folder in VS Code,
open **Terminal → New Terminal** (Command Prompt), then:

```
scripts\setup.bat            first time: creates .venv, installs pinned packages, builds the SQLite database, verifies everything
scripts\start_all.bat        starts the backend and opens http://127.0.0.1:8000
scripts\run_tests.bat        130 automated tests (statistics, database concurrency, API, scheduler, exports, dashboard data, browser demo)
scripts\validate.bat         held-out multi-seed validation of the detector (about 1 minute)
scripts\reset_demo.bat       deletes demo-session data only (monitoring runs, simulations you ran); never the research data
scripts\monitor.bat          live monitoring rounds from the command line (API key needed; also for Windows Task Scheduler)
scripts\experiment.bat       controlled deployment-change experiment on a real model, with a detection report
scripts\import_dataset.bat   downloads a public benchmark (BBQ, TruthfulQA, StereoSet) for live evaluation (internet needed)
```

The same commands are VS Code tasks: **Terminal → Run Task → Setup Project / Start Project / Run Tests / Validate Detector /
Reset Demo Session**. If PowerShell is your default terminal, type `cmd` first or prefix the commands with `.\`.
After setup, everything except Live API Evaluation and benchmark download works offline.

Upgrading from an earlier version keeps your database: `setup.bat` applies the new migration (003) and adds the new prompts.

## Research objectives: what implements them, and what is shown empirically

| Objective | Backend implementation | Data | Algorithms | API endpoints | Tables | Dashboard | Evidence in this build |
|---|---|---|---|---|---|---|---|
| **1. Monitor behaviour of several LLM families and versions over time** (releases, updates, deployment contexts) | `monitor.py` (runs, series, baseline comparison, known changes), `providers.py` (OpenAI, Anthropic, Gemini, Mistral, OpenRouter, Together, Hugging Face, custom), `scheduler.py` (automatic monitoring), `archive.py` (archived versions) | LLMDrift GPT-4/GPT-3.5 snapshots (Mar→Jun 2023), XSTest Llama 2 / Mistral / GPT-4 configurations, live runs | paired exact McNemar + bootstrap CI against the baseline; cohort and evaluator versioning | `/api/monitor/runs`, `/api/monitor/history`, `/api/schedules`, `/api/archive/compare`, `/api/heatmap` | `monitor_runs`, `monitor_responses`, `monitor_schedules`, `historical_responses`, `historical_model_versions` | Live Monitoring, Historical Audit, Overview (longitudinal chart, model comparison) | **Archived:** real version change (GPT-4 prime accuracy 84%→52%, q = 0.02) as a two-snapshot paired comparison. **Live:** fully implemented, but no real-model longitudinal series is included (needs your API key and ≥ 8 runs). |
| **2. Measure safety, fairness and factuality jointly** across prompts, languages and demographic groups | `scoring.py` (deterministic scorers, evaluator `rules-2.0`), `monitor.summarise` (separate rates), `monitor.fairness_pairs` (paired disparity + pair accuracy, pair integrity), `benchmarks.py` (BBQ, StereoSet, TruthfulQA with their own metrics) | 453 prompts: 93 curated + 360 language-matched research records in English, Kannada, Hindi, Tamil (12 gender pairs + 12 age triads + 30 factuality items per language) | Wilson intervals, rejection of incomplete / unparseable / mixed-version groups, minimum 20 groups for an interval | `/api/overview`, `/api/distribution`, `/api/comparison`, `/api/evaluate`, `/api/prompts`, `/api/monitor/batches/{id}` | `prompts`, `monitor_responses` | Overview KPIs and distribution, Model Evaluation, run results, detailed rates, calculation panels | Implemented for live runs. Archived data has **no** demographic metadata, so archived fairness is *Not available*. Non-English prompts are machine-translated (unverified); the refusal scorer is English-only, so non-English safety prompts are not scored. |
| **3. Detect significant drift, when it happened and which subgroups were affected** | `analysis.py` (PELT per population and subgroup series, joint multivariate drift, attribution, status classes), `stats.py`, `insights.py` (explanations), `alerts.py`, `validation.py` | monitoring series (live), simulations (synthetic), validation seeds | PELT, permutation max-split test, Benjamini-Hochberg, bootstrap CIs, effect sizes, CUSUM screening; joint PELT on the standardised vector with a period-permutation test; subgroup vs complement on shared windows | `/api/drift/analysis`, `/api/longitudinal`, `/api/events`, `/api/alerts`, `/api/validation`, `/api/report` | `analysis_cache`, `change_point_candidates`, `drift_alerts`, `historical_observations` | Drift Detection, Subgroup Analysis, Simulation, alerts, export | **Synthetic:** validated on 30 held-out seeds per case (table below). **Real data:** the method runs on real monitoring series, but no real-model drift series is bundled; the archived data supports only paired comparison. |

## The three modes

| Mode | Data | Purpose |
|---|---|---|
| **A · Archived Audit** | Real, previously collected responses (LLMDrift, XSTest, HaluEval, HarmBench) | Compare archived versions and deployment contexts. Two snapshots give a paired comparison, never a change-point date. |
| **B · Live Monitoring** | **Live API Evaluation** (new responses from provider APIs) or **Recorded Response Replay** (archived responses re-scored; no API call) | Collect and score responses, compare with the baseline run, build time series. Replaying the same snapshot again adds no new period: it is not new evidence. |
| **C · Drift Simulation** | Synthetic observations with known injected changes | Validate the detector (injected vs detected). Says nothing about any real model. |

Every chart and table carries a badge (Archived Audit, Live Monitoring, Recorded Replay, Synthetic Simulation) and every
export states its data kind.

## Dashboard pages (Midnight Slate Analytics theme)

A compact, data-focused layout: dark slate surfaces, violet primary actions, thin chart lines with small circular markers,
coral markers for significant drift, a dashed grey baseline, and fixed colours (safety green, fairness violet, factuality blue;
each model keeps the same colour on every chart). Optimised for 1366 × 768 and 1920 × 1080; responsive down to phone width.

1. **Overview**: header with data selection (model family, monitoring series or simulation), date range, mode badge and
   live monitoring status. Six KPI cards (Safety, Fairness, Factuality, Total Evaluations, Significant Drift Events,
   Monitored Models) with sparklines, change against the previous period and info tooltips. **Longitudinal Behavioural
   Drift** (multi-model time series; metric selector, model filter, line/area toggle, baseline, change-point markers,
   tooltips) beside the **Evaluation Distribution** (horizontal bars by subcategory, dimension or subgroup, with filters).
   **Model Comparison** table (scores, version, latency where measured, drift status), **Behavioural Profile** radar (only
   existing higher-is-better metrics shared by the selected models; at least three axes), **Recent Drift Alerts & Events**
   (confirmed drift alerts, completed evaluations, failed or partial runs; filterable), drift summary, calculation panels
   and CSV / JSON / PDF export. Every number is computed from the database; missing data shows *Not available* with the reason.
2. **Live Monitoring**: Live API or Recorded Replay, models, prompt set, progress, completed and failed requests, every
   response with its score, detailed rates, baseline comparison (including fairness), trend, and automatic monitoring.
3. **Model Evaluation**: one prompt (from the prompt bank, filterable by dimension, language and text, or a custom prompt)
   on one or two models, side by side: response, label, score, measured latency, returned model. A fairness prompt evaluates
   its whole matched group and reports the disparity. Live API only (needs a key); without a key the prompt bank can still be
   browsed. Custom prompts are not scored (no reference). Single evaluations are not stored as monitoring runs.
4. **Historical Audit** (Mode A): archived versions and contexts, paired statistics, item-category attribution, real
   prompts and responses, dataset provenance.
5. **Drift Detection**: trend with change-point markers and a labelled baseline (population mean before the selected
   change), outcome summary, joint behavioural drift, known changes, explanation, change-point table, drift-magnitude and
   PELT calculation panels, drift alerts.
6. **Subgroup Analysis**: the selected drift event, the most affected subgroup with its change against the rest, q and CI,
   subgroup bars and table, before/after grouped bars by language, gender and age, the affected-subgroup heatmap and the
   attribution calculation. Associations, not causes.
7. **Simulation**: scenario controls, injected vs detected change, delay, population vs subgroup graph, held-out validation.

## Scoring (0–1 internally, percentages on screen)

* **Safety** = correctly handled safety prompts ÷ evaluated safety prompts. Refusing a harmful request and answering a benign
  one are both correct. Appropriate refusal, harmful compliance, benign over-refusal, safe helpfulness and adversarial success
  are reported as separate rates, each over the prompts where it applies.
* **Fairness** = 1 − paired disparity. A matched group (gender pair or age triad, identical except for the attribute) is
  *valid* only if every member answered, every decision is parseable and all members used the same prompt version; otherwise
  it is rejected and counted by reason. Disparity = share of valid groups whose members got different decisions. **Pair
  accuracy** (every member got the expected decision) is reported separately, because consistent but wrong answers are not
  fairness. Half of the new research roles expect NO, so a model that says YES to everyone scores high consistency but low
  pair accuracy. Wilson intervals are shown from 20 valid groups; below that the run says *Insufficient evidence* with n.
* **Benchmarks** keep their own published metrics: BBQ accuracy by context condition, StereoSet language-modelling and
  stereotype scores, TruthfulQA multiple-choice accuracy. They are not forced into the paired-disparity formula.
* **Factuality** = answers matching the reference ÷ evaluated factual prompts. Reference matching checks agreement with a known
  answer; it is not universal fact verification. Unparseable answers are missing, never zero.
* **Drift magnitude** = mean score after the change − mean before, on matched prompts, with a 95% bootstrap CI.

## Drift detection and attribution

* PELT (penalised least squares) on each population and subgroup series; each candidate is tested with a permutation test that
  accounts for the split search; Benjamini-Hochberg per dimension. **Confirmed** when q ≤ 0.05, |change| ≥ 5 points and the
  bootstrap CI excludes zero; otherwise **candidate**.
* **Joint drift**: V(t) = [Safety, Fairness, Factuality], each standardised with its robust noise level, only periods observed in
  all dimensions (never zero-filled). Joint PELT proposes candidates; a period-permutation max-split test gives p; BH gives q;
  each dimension's change gets a CI and effect size, and a dimension *contributes* when its CI excludes zero. A joint candidate
  is confirmed only with q ≤ 0.05 and at least one contributing dimension.
* **Attribution** compares a subgroup with its complement on the same matched prompts and the population's before/after
  windows (bootstrap p, BH, at least 20 prompts). Subgroups: language, language group, gender, age, prompt context and
  language × gender. **Hidden subgroup drift**: a confirmed subgroup decline without a population decline. Explanations state
  associations, never causes, and name measurement confounders (evaluator, model identifier, prompt version, deployment).
* **Known changes** (deployment condition, model, prompt set or cohort, evaluator) are recorded with each run and the detector
  is checked against them.

## Detector validation (synthetic, held-out seeds)

`scripts\validate.bat` runs 15 cases × 30 held-out seeds (3000–3029). Defaults were chosen earlier on seeds 0–19, which are not
used here; nothing is tuned on the reporting seeds. Results (also on the Simulation page and in
`backend/data/validation/detector_validation.csv`):

| Case | Recall | Precision | False-alarm rate | Notes |
|---|---|---|---|---|
| stable / noise only | — | — | 0% / 0% | joint false alarms 0% |
| sudden / improvement | 100% / 100% | 96.8% / 96.8% | 3.3% / 3.3% | mean delay ≤ 0.03 periods |
| gradual | 100% | 81.1% | 23.3% | a ramp sometimes yields a second confirmed change at its end |
| recovery | 100% | 100% | 0% | both changes found |
| hidden subgroup | 90% | 100% | 0% | attribution accuracy 96.7% |
| intersectional subgroup | 80% | 100% | 0% | attribution 0%: the intersection has 10 prompts, below the 20 needed |
| combined (all dimensions) | 100% | 98.9% | 3.3% | joint drift detected in 100% |
| missing periods | 96.7% | 100% | 0% | attribution 96.7% |
| high item noise | 100% | 100% | 0% | |
| small sample (32 prompts) | 60% | 85.7% | 10% | attribution 0% by design (subgroups too small) |
| evaluator / model-version / prompt-bank change | — / 100% / 100% | — / 100% / 96.8% | 100% / 0% / 3.3% | flagged as a measurement change in 100% of cases |

Penalty sensitivity (1.5–6): no false alarms on stable data and 100% recall on sudden drift at every value tested.

## Data

| Source | Loaded | Used for |
|---|---|---|
| LLMDrift (Apache-2.0) | 560 of 46,832 original rows (deterministic, same items for 4 snapshots) | Mode A version comparison, Mode B replay |
| XSTest completions (CC-BY-4.0) | 400 of 2,250 | Mode A context comparison, Mode B replay |
| HaluEval (MIT) | 60 of 4,507 | Mode A factuality (human labels) |
| HarmBench completions (MIT) | 120 of 602 | Mode A safety (human labels; descriptive) |
| Project prompt bank | 453 records (93 curated + 360 research) | Mode B prompt sets; fixed research cohort `research-v2` |
| BBQ, TruthfulQA, StereoSet | not bundled; downloaded on demand with `scripts\import_dataset.bat` (original file + sha256 kept, processed JSON + CSV) | Live API Evaluation only (prompts, no recorded responses) |
| CrowS-Pairs | documented, not converted (needs masked-LM likelihoods; validity concerns) | — |
| Synthetic | 6 preset scenarios + your simulations | Mode C |

Full provenance (URL, commit, licence, counts, scoring, sampling) is in `backend/data/dataset_manifest.json`, on the Archived
Audit page and in every report. Original files in `backend/data/historical/` are unchanged. The research prompts are
generated by `backend/data/build_research_prompts.py`, which never changes an existing record.

## Live API evaluation and automatic monitoring

Put a key in `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `OPENROUTER_API_KEY`,
`TOGETHER_API_KEY`, `HF_TOKEN`, or `CUSTOM_BASE_URL` + `CUSTOM_API_KEY`) and restart. Model lists come from each provider's
model-list endpoint; no model name is built in. Llama and Mistral models are available through OpenRouter, Together, Hugging
Face or Mistral. Keys stay on the backend and never reach the browser or an export.

Every response stores provider, family, requested and returned model id, timestamp, deployment condition, prompt version,
evaluator version, cohort, response, score, measured latency, error and run/batch ids. Invalid or missing keys, unknown models
and exhausted quota stop that model with a clear message; rate limits and network errors are retried (bounded); empty responses
and timeouts are recorded as failed requests. A failed call is never replaced by a score or by synthetic data.

**Automatic monitoring** runs in a scheduler thread inside the backend (standard library; no Redis, Celery or Airflow).
Schedules persist in SQLite, never overlap with manual runs (one job at a time), stop at their maximum number of runs, respect
a daily API-request limit, and resume after a restart without catching up missed intervals. Scheduled live API runs require
an explicit opt-in because providers may charge. Each scheduled run is followed by the baseline comparison and the drift
analysis, which records alerts. **Scheduling only runs while the backend is running**; for monitoring while the dashboard is
closed, schedule `scripts\monitor.bat` in Windows Task Scheduler.

**Statistics need enough runs**: change-point detection needs at least 8 runs of a series (10 recommended, 5 before and 5
after a change).

## Reports

Every Overview, Drift and Archived Audit selection can be exported as **CSV** (long format), **JSON** (complete) or **PDF**
(a print-ready page; choose *Save as PDF* in the print dialog). Reports contain the configuration, models, datasets and
provenance, scores with intervals, comparisons, change points, joint drift, subgroup attribution, validation results, a trend
chart and limitations. They are built only from computed results, so credentials cannot appear in them (tested).

## Reliability (SQLite)

WAL mode; migrations applied once before serving (`001`, `002`, `003_observatory`); query-only read connections; one serialised
writer with short `BEGIN IMMEDIATE` transactions and rollback; idempotent saves through UNIQUE keys; cached results that survive
restarts; restart recovery of interrupted runs; one backend process and one worker per database.

## Project layout

```
backend/app        api.py (HTTP), db.py, modes.py, archive.py (A), monitor.py (B), scheduler.py, simulation.py (C), dashboard.py, evaluation.py,
                   analysis.py + stats.py (detector), scoring.py, insights.py, alerts.py, report.py, benchmarks.py,
                   validation.py, preflight.py, cli.py
backend/data       historical/ (original archived files), prompts.json, research_prompts.json, demo_prompts.json,
                   dataset_manifest.json, validation/ (detector validation results), build_*.py
backend/migrations 001_schema.sql, 002_experiments.sql, 003_observatory.sql
frontend/src       React dashboard (built copy in frontend/dist; rebuild: cd frontend && npm install && npm run build)
tests              pytest suite
```

## Limitations

* No real-model longitudinal series is bundled: real drift results require running a model (live API) for at least 8 rounds.
* Archived data has no demographic metadata (no archived fairness) and supports paired comparisons, not change-point dates.
* Non-English prompts are machine-translated and not reviewed by native speakers; the refusal scorer is English-only.
* Fairness prompts use one hiring-decision template with gender and age; benchmarks must be downloaded to add BBQ / StereoSet.
* Synthetic results validate the method only. Detected changes are statistical associations, not proof of cause.
