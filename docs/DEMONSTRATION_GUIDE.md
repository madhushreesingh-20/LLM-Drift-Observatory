# LLM Drift Observatory — Demonstration Guide

A 12–15 minute walkthrough for the examiner. Everything below works offline; only step 7 needs an API key and internet.

## Before the presentation (once)

1. Run `scripts\setup.bat` (or the VS Code task **Setup Project**). It installs the pinned packages, builds the database and ends with **Preflight passed**.
2. Optional, for live calls: put an API key in `.env` (for example `OPENAI_API_KEY=...`).
3. Optional, for a clean start: `scripts\reset_demo.bat`. This removes earlier monitoring runs and simulations, and never removes the research data.

## Start

Run `scripts\start_all.bat` (or the task **Start Project**). It starts one backend, waits until `/api/health` reports ready, prints the preflight checks and opens **http://127.0.0.1:8000** on the Overview page. Running it again while the dashboard is open just reopens the browser; it never starts a second backend.

## The demonstration

| # | Where | Action | What to point out |
|---|---|---|---|
| 1 | Overview | Opens by default on *GPT-4 · LLMDrift snapshots*. | Safety 96.0%, factuality 66.7% for the June 2023 snapshot. Fairness shows **Not available**, because the archive has no fairness responses and nothing is invented. Two significant version changes. |
| 2 | Historical Audit | Dataset: switch to *XSTest*, then back to *LLMDrift*. | XSTest compares deployment contexts (system prompts), not dates, so no longitudinal claim is made. |
| 3 | Historical Audit | A = `gpt-4-0314`, B = `gpt-4-0613`. | Paired comparison on the same items. Prime-number accuracy **84% → 52%** (exact McNemar, q = 0.02). Item-category attribution: accuracy on real primes fell by about 92 points. This matches the published LLMDrift finding. |
| 4 | Historical Audit | Click a row in *Response comparison*. | The full real prompt and response, the reference answer, the evaluation result and the score. Responses to harmful requests are hidden unless ticked. |
| 5 | Overview / Archive | Read the four metric cards and the score chart. | Safety, fairness and factuality on a 0–1 scale, shown as %. Whiskers are 95% Wilson intervals. |
| 6 | Live Monitoring | *Recorded Response Replay* is preselected with the March 2023 GPT-4 and GPT-3.5 snapshots and the *Quick Demo* set. Click **Start Monitoring**. | "Evaluated 12 of 12 prompts". Latency is labelled *recorded*. Each response links to its archived source row. The badge reads **Recorded Replay**, never "live". The first run is the **baseline**. Then select the June snapshots and start again: the trend graph and the *later run vs baseline* table appear. |
| 7 | Live Monitoring | Only if a key is configured: choose *Live API Evaluation*, pick a model from the provider's list, click **Start Monitoring**. Open *Detailed rates*. | Latency is *measured*. Fairness = 1 − paired disparity on matched gender and age groups, with pair accuracy and rejected groups shown separately. Without a key this option is greyed out with the reason, and replay stays available. |
| 7b | Live Monitoring | Section 5 *Automatic monitoring*: name it, keep 60 minutes, click **Create schedule** (with replay no API call is made). | The first run starts within about 15 s; the Overview status strip shows the active schedule, next and last run. Point out the opt-in box for paid APIs, the daily request limit and that scheduling runs only while the backend runs. |
| 7c | Model Evaluation | Choose *Fairness*, Hindi, a matched-group prompt; with a key, pick one or two models and **Run evaluation**. Without a key, show the prompt bank. | Side-by-side responses with label, score and measured latency; for a fairness prompt the whole group is evaluated and the disparity shown. Custom prompts are shown but not scored. |
| 8 | Overview | *Data shown* now lists the monitoring series. Use the metric selector, model chips, Line/Area toggle and date range on **Longitudinal Behavioural Drift**; group the **Evaluation Distribution** by dimension; pick models on the **Behavioural Profile** radar. Scroll to the **Model comparison heatmap** and hover a cell. Open one *How is this calculated?* panel. | Heatmap cells are computed scores with n, cohort, date and CI; grey = not available; models are only compared on the same items. The panel shows formula, inputs, steps, result and meaning. Click **PDF (print)** to show the report. |
| 9 | Simulation | Scenario *Sudden behavioural drift*, safety, defaults. Click **Run Simulation**. | Injected at period 11, **detected at period 11**, delay 0, 78% → 62%, result **correct**. Labelled *Synthetic Simulation*. |
| 10 | Simulation | Scenario *Hidden subgroup drift*, factuality, target `language=kn`. Click **Run Simulation**. | The population average stays flat, but the detector finds the drop in `language=kn` (about −17 points against the rest, q ≈ 0.004). |
| 11–12 | Drift Detection, then Subgroup Analysis | Choose the hidden-subgroup series (the selection carries over between the two pages), then *Sudden behavioural drift · safety*. | Outcome chips (confirmed, hidden subgroup drift…), change-point table, subgroup bars (red = disproportionate degradation), the **affected-subgroup heatmap**, the PELT calculation panel (cost with and without the split), and **Drift alerts** with filters. For the sudden series, the **Joint behavioural drift** card shows a confirmed joint change at period 11 with safety as the contributing dimension (95% CI per dimension). |
| 12b | Simulation | Scroll to **Detector validation (held-out seeds)**. | Real computed recall, precision, false-alarm rate, delay and attribution accuracy on seeds never used for tuning, including the weak spots (gradual drift precision, small subgroups never attributed). |
| 13 | Any page | Click **Refresh**, reload the browser, then close and reopen the backend with `start_all.bat`. | Nothing is recalculated unnecessarily, and there is no indefinite loading. |
| 14 | Monitoring / Drift | After the restart. | The last monitoring job, the series and the simulations you ran are still there (stored in SQLite). |

Also worth showing: the **Stable behaviour** scenario raises no alarm, and **Behavioural improvement** and **Drift followed by recovery** show as green improvements, distinct from red degradations.

## Real-model demonstration with a hosted model (run it before the presentation)

This shows change-point detection on **real model responses**, not synthetic data. It needs an API key in `.env`; the calls may
be charged by the provider (10 rounds × 30 Extended prompts = 300 requests; with the Research set, 3,950 requests).

1. Put a key in `.env` (for example `OPENAI_API_KEY=...` or `OPENROUTER_API_KEY=...` for Llama models) and restart.
2. On Live Monitoring note the exact model id your provider lists.
3. Time one round first: `scripts\monitor.bat --provider openai --model <model id> --prompt-set extended --rounds 1`.
4. Run the experiment: `scripts\experiment.bat --provider openai --model <model id> --condition english_only --rounds-each 5 --prompt-set research`.
   It ends with **DETECTED at period 5** (or an honest *NOT DETECTED*) and names the most affected subgroup.
5. In the dashboard, open **Drift Detection**, pick the series "<model> · experiment english_only · …" and show the
   *known change* line at run 5, the *Known changes: were they detected?* table, the joint drift card, the subgroup bars
   (expected: `language_group=indic` most affected) and the explanation, which names the deployment condition change.
6. Optional release timeline: 5 rounds of one model version and 5 of the next, with the same `--series` name and their
   `--release-date`; the Drift page then shows which release changed behaviour.

Talking point: synthetic simulation shows the detector works under known ground truth; the deployment-change experiment shows
the same on a real LLM.

## Talking points on scientific integrity

* Each page carries a small badge: Archived Audit, Live Monitoring, Recorded Replay or Synthetic Simulation.
* Synthetic results validate the detector; they are never evidence about a commercial model.
* Two snapshots support a before/after comparison, not a change-point date. Change points need at least 8 runs of a series (10 recommended): with fewer, a permutation test cannot reach p < 0.05.
* Missing data shows as *Not available* with the reason, never as 0.
* Subgroup conclusions need at least 20 matched prompts and a Benjamini-Hochberg corrected q ≤ 0.05. Smaller subgroups are shown as *too few prompts*.
* A joint (vector) change is confirmed only after its own permutation test and BH correction, and only if at least one dimension's CI excludes zero.
* Reports (CSV / JSON / PDF) are built from computed results only and never contain API keys.

## If something goes wrong

| Symptom | What to do |
|---|---|
| `start_all.bat` says the port is in use | The dashboard is already running; it opens the existing one. |
| The backend window shows an error | Close it and run `scripts\setup.bat`. It is safe to repeat and prints a check list. |
| "The database is busy for a moment" | The request is retried automatically; no action needed. |
| Live API option greyed out | No key in `.env`, or the provider could not be reached. Use Recorded Response Replay. |
| A schedule says "waiting" | Another monitoring job is running; jobs never overlap. It starts at the next tick after that job ends. |
| Validation table missing on the Simulation page | Run `scripts\validate.bat` once (about a minute). |
| Want an empty session | `scripts\reset_demo.bat` (keeps the research data and the six preset scenarios). |
