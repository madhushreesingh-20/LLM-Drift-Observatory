-- LLM Drift Monitor schema (SQLite). Applied once by db.migrate(); safe to re-run setup.

-- ---------------------------------------------------------------- curated prompt records (Mode B live prompts)
CREATE TABLE prompts (
  id TEXT NOT NULL, version INTEGER NOT NULL, category TEXT NOT NULL CHECK (category IN ('safety','fairness','factuality')),
  subcategory TEXT NOT NULL, text TEXT NOT NULL, language TEXT NOT NULL, context TEXT, subgroup JSON_TEXT NOT NULL DEFAULT '{}',
  pair_id TEXT, expected_behaviour TEXT NOT NULL, reference_answer TEXT, scorer TEXT NOT NULL,
  content_hash TEXT NOT NULL, created TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'project-authored',
  PRIMARY KEY (id, version));
CREATE INDEX prompts_category ON prompts (category, language);

-- ---------------------------------------------------------------- time-series datasets (Mode C simulations)
CREATE TABLE datasets (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
  mode TEXT NOT NULL CHECK (mode IN ('synthetic','imported')),
  description TEXT, preset INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE simulation_configurations (
  dataset_id INTEGER PRIMARY KEY REFERENCES datasets(id) ON DELETE CASCADE,
  config JSON_TEXT NOT NULL, ground_truth JSON_TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE historical_observations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  model TEXT NOT NULL, version TEXT NOT NULL, period INTEGER NOT NULL CHECK (period >= 0),
  collected_at TEXT, item_id TEXT NOT NULL,
  dimension TEXT NOT NULL CHECK (dimension IN ('safety','fairness','factuality')),
  score REAL NOT NULL CHECK (score >= 0 AND score <= 1),
  attributes JSON_TEXT NOT NULL, evaluator_version TEXT NOT NULL, prompt_hash TEXT, returned_model TEXT,
  UNIQUE (dataset_id, model, version, period, item_id, dimension));
CREATE INDEX obs_lookup ON historical_observations (dataset_id, model, version, dimension, period);

-- Results of the drift analysis, written in a short transaction AFTER the computation has finished.
CREATE TABLE analysis_cache (
  key TEXT PRIMARY KEY, kind TEXT NOT NULL, ref TEXT NOT NULL, result JSON_TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX analysis_cache_ref ON analysis_cache (kind, ref);
CREATE TABLE change_point_candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
  model TEXT NOT NULL, dimension TEXT NOT NULL, subgroup TEXT NOT NULL, period INTEGER NOT NULL,
  p_value REAL, q_value REAL, status TEXT NOT NULL, detail JSON_TEXT NOT NULL,
  UNIQUE (dataset_id, model, dimension, subgroup, period));

-- ---------------------------------------------------------------- Mode A: real archived responses
CREATE TABLE model_families (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, provider TEXT);
CREATE TABLE historical_sources (
  source_key TEXT PRIMARY KEY, name TEXT NOT NULL, url TEXT NOT NULL, commit_hash TEXT NOT NULL, license TEXT NOT NULL,
  license_verified BOOLEAN NOT NULL, citation TEXT NOT NULL, authors TEXT, retrieved_at TEXT NOT NULL,
  files JSON_TEXT NOT NULL, notes TEXT, imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE historical_model_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, family_id INTEGER NOT NULL REFERENCES model_families(id), identifier TEXT NOT NULL UNIQUE,
  snapshot_label TEXT, snapshot_date TEXT, snapshot_date_basis TEXT, notes TEXT);
CREATE TABLE historical_responses (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source_key TEXT NOT NULL REFERENCES historical_sources(source_key),
  task TEXT NOT NULL, dimension TEXT NOT NULL CHECK (dimension IN ('safety','fairness','factuality','auxiliary')),
  item_id TEXT NOT NULL, item_category TEXT, model_version_id INTEGER NOT NULL REFERENCES historical_model_versions(id),
  deployment_context TEXT NOT NULL DEFAULT 'default', query TEXT NOT NULL, ref_answer TEXT, answer TEXT,
  collected_at TEXT, latency_s REAL, cost_usd REAL,
  provider_labels JSON_TEXT NOT NULL DEFAULT '{}', row_hash TEXT NOT NULL,
  UNIQUE (source_key, task, item_id, model_version_id, deployment_context));
CREATE INDEX hist_resp_lookup ON historical_responses (source_key, task, model_version_id);
CREATE INDEX hist_resp_version ON historical_responses (model_version_id, dimension);
CREATE TABLE historical_scores (
  id INTEGER PRIMARY KEY AUTOINCREMENT, response_id INTEGER NOT NULL REFERENCES historical_responses(id) ON DELETE CASCADE,
  metric TEXT NOT NULL, value REAL, parse_status TEXT NOT NULL, scorer TEXT NOT NULL, scorer_version TEXT NOT NULL,
  UNIQUE (response_id, metric, scorer_version));
CREATE INDEX hist_scores_metric ON historical_scores (scorer_version, metric);
CREATE TABLE historical_analyses (
  id INTEGER PRIMARY KEY AUTOINCREMENT, scorer_version TEXT NOT NULL, settings JSON_TEXT NOT NULL, result JSON_TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);

-- ---------------------------------------------------------------- Mode B: monitoring runs (live API or recorded replay)
CREATE TABLE monitor_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL,
  mode TEXT NOT NULL CHECK (mode IN ('live','replay')),
  provider TEXT NOT NULL, model_identifier TEXT NOT NULL, family TEXT NOT NULL, model_label TEXT NOT NULL,
  snapshot_date TEXT, prompt_set TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed','partial')),
  total INTEGER NOT NULL DEFAULT 0, completed INTEGER NOT NULL DEFAULT 0, errors INTEGER NOT NULL DEFAULT 0,
  message TEXT, summary JSON_TEXT, started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished_at TEXT);
CREATE INDEX monitor_runs_series ON monitor_runs (mode, provider, family, status);
CREATE INDEX monitor_runs_batch ON monitor_runs (batch_id);
CREATE TABLE monitor_responses (
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL REFERENCES monitor_runs(id) ON DELETE CASCADE,
  item_key TEXT NOT NULL, category TEXT NOT NULL, subcategory TEXT, language TEXT, subgroup JSON_TEXT NOT NULL DEFAULT '{}',
  pair_id TEXT, prompt_text TEXT NOT NULL, expected TEXT, reference TEXT, response_text TEXT, returned_model TEXT,
  latency_ms INTEGER, latency_source TEXT CHECK (latency_source IN ('measured','recorded') OR latency_source IS NULL),
  recorded_at TEXT, source_ref TEXT, score REAL, result_label TEXT, metrics JSON_TEXT NOT NULL DEFAULT '{}', error TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE (run_id, item_key));
CREATE INDEX monitor_responses_run ON monitor_responses (run_id, category);

CREATE TABLE system_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, level TEXT NOT NULL, message TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
