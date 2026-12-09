# LLM Drift Observatory 4.0 (Midnight Slate redesign) — Test Report

Test environment: Linux, Python 3.13.18 with the versions pinned in `requirements.txt`, SQLite 3 (Python built-in), headless
Chromium through Playwright 1.63, dashboard built with esbuild 0.28.2 and React 19.2.8. The sandbox had **no internet access**
and **no provider API keys**: every result below was obtained offline, and the limits of that are listed in section 7.

## Summary

| Area | Result |
|---|---|
| Automated test suite | **130 passed, 0 failed** (about 80 s): the 98 earlier tests (adapted where Ollama was removed), 23 observatory tests and 9 dashboard-data tests |
| Detector validation (15 cases × 30 held-out seeds) | computed results in section 3; stable data: 0% false alarms, joint false alarms 0% |
| Browser workflows (7 pages at 1366 × 768, 1920 × 1080 and 390 px) | all passed, no console errors, no horizontal page scrolling |
| Preflight (6 checks) on a fresh setup | all passed |
| Upgrade of a version-3.1 database | migration `003_observatory` applied, 213 new prompts added, nothing lost, preflight passed |

## 1. What changed and how each change was tested

| Change | Tests |
|---|---|
| Fairness pair integrity: groups with a failed member, an unparseable decision or mixed prompt versions are rejected and counted by reason (a triad with one failed member was previously counted as a valid two-member group in the drift series: fixed) | `test_fairness_groups_reject_incomplete_unparseable_and_mixed_version_groups` |
| Fairness evidence: Wilson intervals from 20 valid groups, *Insufficient evidence* below; consistent-but-wrong answers give high fairness and 0% pair accuracy | `test_equal_wrong_decisions_are_consistent_but_not_accurate_and_small_samples_are_flagged` |
| Fairness in the baseline comparison (paired by matched group) and enough fairness items per attribute for attribution (≥ 20 for gender and for age) | `test_fairness_is_in_baseline_comparison_and_the_drift_series` |
| Research cohort `research-v2`: 395 prompts, 30 factuality items and 24 complete matched groups per language | `test_research_set_is_language_matched_and_labelled` |
| Separate safety and factuality rates per run; failed-request counts | `test_run_summary_reports_safety_and_factuality_rates_separately` |
| Joint multivariate drift: permutation test, BH, per-dimension CIs, contributing dimensions; no confirmation on stable data; insufficient evidence with one dimension | `test_joint_drift_is_tested_corrected_and_names_contributing_dimensions`, `test_joint_drift_never_confirms_on_stable_data_and_needs_two_dimensions` |
| Outcome classes (hidden subgroup, recovery) and the PELT calculation detail | `test_status_summary_distinguishes_hidden_subgroup_and_recovery`, `test_pelt_calculation_detail_is_consistent` |
| Automatic monitoring: start, no overlap with a manual run, post-run analysis, maximum runs, pause / stop / resume, restart without catching up, opt-in for paid APIs, daily request limit, API | `test_schedule_lifecycle_no_overlap_limits_and_post_analysis`, `test_schedule_pause_stop_resume_and_restart`, `test_live_schedules_need_explicit_opt_in_and_respect_request_limits`, `test_paid_api_schedule_without_opt_in_is_refused`, `test_schedule_api_requires_local_json` |
| Drift alerts: only confirmed events, idempotent, filterable | `test_alerts_are_recorded_once_for_confirmed_events_and_filterable` |
| Model heatmap: computed scores only, neutral missing cells, incomparable cohorts marked | `test_heatmap_uses_computed_scores_and_marks_incomparable_cohorts` |
| Report export (CSV, JSON, print-ready HTML) with no credentials, even with an API key and admin token set | `test_reports_contain_results_but_never_credentials` |
| Replaying the same archived snapshot twice adds no period | `test_replaying_the_same_snapshot_twice_adds_no_period` |
| Benchmark converters (BBQ, TruthfulQA, StereoSet) keep the published answer keys; offline import stores the original with sha256, processed JSON + CSV and a prompt set; CrowS-Pairs refused with the reason; a failed download imports nothing | `test_benchmark_converters_keep_published_answer_keys`, `test_benchmark_import_stores_original_processed_and_prompt_set` |
| Provider failures: exhausted quota is fatal, rate limits are retried then reported, empty responses fail (never scored) | `test_quota_exhaustion_is_fatal_and_empty_responses_fail` |
| Ollama removed; custom OpenAI-compatible endpoint used by the local test stand-in | `test_ollama_is_not_a_provider`, `test_custom_endpoint_lists_models_and_never_sends_temperature`, `test_unreachable_endpoint_is_reported_plainly` |
| Simulation parameters (prompts per dimension, noise, seed) with validation | `test_simulation_api_accepts_noise_seed_and_prompt_count` |
| Held-out validation seeds disjoint from development seeds | `test_validation_uses_held_out_seeds_and_reports_computed_results` |

## 1b. Dashboard redesign (Midnight Slate Analytics)

New read-only data endpoints and their tests (`tests/test_dashboard.py`, 9 tests): `/api/longitudinal` (real snapshot / run
scores, baselines, significant changes, no invented fairness, no time axis for undated data), `/api/distribution` (counts equal
the database), `/api/comparison` (drift status per model, validated radar metrics only), `/api/events` (genuine, typed events;
replay labelled), `/api/prompts` (newest versions, filters, 453 prompts) and `/api/evaluate` (single-prompt live evaluation:
whole fairness group scored, custom prompts not scored, failed calls shown as failed, unconfigured models refused).

Interactive browser checks at 1366 × 768: metric selector, model filter, line/area toggle, tooltip with the significant-change
label, date range (empty state for "last 30 days" on 2023 snapshots), distribution grouping, cohort switch (XSTest correctly
reports that a radar needs three shared metrics), event filter, replay selection, subgroup event selection and prompt-bank
filtering. No console errors. The 14-step browser demonstration passes against the redesigned pages.

## 2. Test suite by file

| File | Tests | Covers |
|---|---|---|
| `test_statistics_and_scoring.py` | 19 | PELT vs exhaustive search, permutation test, BH, Wilson, scorers, missing ≠ 0 |
| `test_simulation.py` | 29 | six scenarios × three dimensions, edge cases (missing rounds, noise, evaluator drift, intersections) |
| `test_database_concurrency.py` | 9 | the `database is locked` regression and its fix, restart protection |
| `test_api_and_modes.py` | 31 | every original endpoint, mode metadata, input validation, keys never reach the browser, replay, live path |
| `test_research_extensions.py` | 10 | research cohort, custom endpoint, deployment-change experiment, release timeline, prompt versioning |
| `test_observatory.py` | 22 | all new features (section 1) |
| `test_dashboard.py` | 9 | redesigned dashboard data and single-prompt evaluation |
| `test_browser_demo.py` | 1 | the full 14-step demonstration in Chromium, including a backend restart |

## 3. Detector validation (synthetic data, held-out seeds)

Command: `scripts\validate.bat` (`python -m app.cli validate`). Held-out seeds 3000–3029, 30 per case, never used during
development (the defaults were chosen on seeds 0–19). Settings fixed in advance: penalty 3, minimum segment 3, α 0.05,
minimum effect 5 points, BH per dimension; 20 periods, 80 prompts per dimension, magnitude 0.15 at period 11; tolerance
±2 periods. Run time: 60 s.

| Case | Recall | Precision | False-alarm rate | Mean abs. delay | Attribution accuracy | Other |
|---|---|---|---|---|---|---|
| stable | — | — | 0.0% | — | — | joint false alarms 0.0% |
| noise only (high noise) | — | — | 0.0% | — | — | joint false alarms 0.0% |
| sudden | 100% | 96.8% | 3.3% | 0.03 | — | |
| gradual | 100% | 81.1% | 23.3% | 2.0 | — | |
| improvement | 100% | 96.8% | 3.3% | 0.0 | — | |
| recovery | 100% (60/60) | 100% | 0.0% | 0.0 | — | |
| hidden subgroup | 90% | 100% | 0.0% | 0.07 | 96.7% | |
| intersectional subgroup | 80% | 100% | 0.0% | 0.29 | 0.0% | |
| combined (all three dimensions) | 100% (90/90) | 98.9% | 3.3% | 0.01 | — | joint drift detected 100% |
| missing evaluation periods | 96.7% | 100% | 0.0% | 0.17 | 96.7% | |
| sudden, high item noise | 100% | 100% | 0.0% | 0.0 | — | |
| hidden subgroup, 32 prompts | 60% | 85.7% | 10.0% | 0.39 | 0.0% | |
| evaluator change (model unchanged) | — | — | 100% | — | — | flagged as measurement change 100% |
| model-version change | 100% | 100% | 0.0% | 0.07 | — | flagged 100% |
| prompt-bank change | 100% | 96.8% | 3.3% | 0.03 | — | flagged 100% |

Penalty sensitivity (15 seeds each): penalties 1.5, 2, 3, 4 and 6 all gave 0% false alarms on stable data and 100% recall and
precision on sudden drift.

How to read the weak spots honestly:

* **Gradual drift** has lower precision: a ramp is sometimes split into two confirmed changes (start and end of the ramp).
* **Intersectional and small-sample subgroups** are never *attributed*: they have fewer than 20 prompts, which is the
  attribution minimum. The change itself is still found in most runs. This is the intended conservative behaviour.
* **Evaluator change**: the scores really change, so a change is detected in every run, and every time it is flagged as
  "evaluator version changed", i.e. reported as a measurement change, not as model drift.

## 4. Browser checks

All five pages were opened in Chromium at 1440 px, 1280 px and 390 px. Exercised: archived dataset and model switching,
response row expansion, provenance panel, recorded replay run (12 of 12), detailed rates, creating a replay schedule (the
first scheduled run started at the next scheduler tick and the Overview status strip showed it), heatmap tooltips, CSV and
JSON downloads, the print-ready report page, a new hidden-subgroup simulation with a custom seed (detected and attributed to
`language=kn`), the Drift page with calculation panels and 25 alerts. Results: no console errors, no page-level horizontal
scrolling at any width (wide tables scroll inside their cards on a phone).

## 5. Database

Migration `003_observatory.sql` is additive (new columns on `monitor_runs`; new tables `monitor_schedules` and
`drift_alerts`). The earlier reliability design is unchanged: WAL, query-only reads, one serialised writer with short
`BEGIN IMMEDIATE` transactions, idempotent UNIQUE saves, cached results, restart recovery, one worker. The scheduler writes
through the same short transactions and never holds a transaction while a job or an analysis runs. The analysis cache key
was bumped (`analysis-4.0`) so older cached results are recomputed with the joint analysis.

## 6. Scientific-integrity checks

* Replay responses equal the archived text; replay latency is *recorded*, live latency *measured*; replaying the same snapshot
  adds no new period.
* Archived fairness is *Not available*; no demographic attribute is assigned to archived responses.
* Missing dimensions are never zero-filled; joint analysis uses only periods observed in every dimension.
* Candidates are never labelled confirmed; alerts are created only for confirmed events.
* Benchmarks without recorded responses are used only for live evaluation; nothing is generated in their place.
* Explanations state statistical associations, not causes, and name coinciding measurement changes.

## 7. Not verifiable here

* **Windows `.bat` files and VS Code tasks** could not be executed in this Linux sandbox. They call the same commands that were
  tested here (`python -m app.cli setup / serve / validate / import-dataset`, `pytest`). New scripts (`validate.bat`,
  `import_dataset.bat`) follow the existing scripts' pattern and use CRLF line endings.
* **Real provider APIs** were not called (no key, no network). The live pipeline was tested end to end against local test
  doubles, including rate limits, bad keys, unknown models, exhausted quota and empty responses.
* **Benchmark downloads** (BBQ, TruthfulQA, StereoSet) could not run offline. The converters and the import path were tested with
  small format-identical fixtures; the real files are downloaded only on your computer.
* **`npm install` and `pip install`** could not reach the registries. The dashboard was built with the exact pinned versions
  (esbuild 0.28.2, React 19.2.8) that were available locally.
* **No real-model longitudinal series** exists in this build. Objectives 1 and 3 are shown on real archived data as paired
  comparisons and on synthetic data with ground truth; real drift detection needs ≥ 8 live runs on your computer.
