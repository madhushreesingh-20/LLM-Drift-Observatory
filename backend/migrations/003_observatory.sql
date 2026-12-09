-- LLM Drift Observatory extensions: run provenance, automatic monitoring schedules, drift alerts.
-- Additive only: no existing table or column is changed.

-- ---------------------------------------------------------------- run provenance
-- evaluator_version: scorer version used for the run; cohort: version of the prompt cohort (a change of cohort is a
-- known measurement change, never reported as drift); trigger: manual or scheduled; schedule_id: the schedule, if any.
ALTER TABLE monitor_runs ADD COLUMN evaluator_version TEXT;
ALTER TABLE monitor_runs ADD COLUMN cohort TEXT;
ALTER TABLE monitor_runs ADD COLUMN trigger TEXT NOT NULL DEFAULT 'manual';
ALTER TABLE monitor_runs ADD COLUMN schedule_id INTEGER;

-- ---------------------------------------------------------------- automatic periodic monitoring
CREATE TABLE monitor_schedules (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
  mode TEXT NOT NULL CHECK (mode IN ('live','replay')),
  models JSON_TEXT NOT NULL, prompt_set TEXT NOT NULL,
  interval_minutes INTEGER NOT NULL CHECK (interval_minutes >= 5 AND interval_minutes <= 10080),
  status TEXT NOT NULL CHECK (status IN ('active','paused','stopped','completed')),
  max_runs INTEGER NOT NULL CHECK (max_runs >= 1 AND max_runs <= 500), runs_started INTEGER NOT NULL DEFAULT 0,
  max_requests_per_day INTEGER NOT NULL CHECK (max_requests_per_day >= 1),
  requests_day TEXT, requests_today INTEGER NOT NULL DEFAULT 0,
  paid_api_opt_in INTEGER NOT NULL DEFAULT 0,
  next_run_at TEXT, last_run_at TEXT, last_completed_at TEXT, last_batch_id TEXT, last_analysed_batch TEXT,
  last_message TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX monitor_schedules_status ON monitor_schedules (status, next_run_at);

-- ---------------------------------------------------------------- dashboard drift alerts (no external notifications)
CREATE TABLE drift_alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT NOT NULL CHECK (source IN ('monitoring','synthetic')), series_key TEXT NOT NULL,
  model TEXT NOT NULL, model_version TEXT, dimension TEXT NOT NULL, subgroup TEXT NOT NULL, period INTEGER NOT NULL,
  period_label TEXT, magnitude REAL NOT NULL, q_value REAL, ci_low REAL, ci_high REAL,
  severity TEXT NOT NULL, direction TEXT NOT NULL, explanation TEXT NOT NULL,
  detected_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE (series_key, dimension, subgroup, period));
CREATE INDEX drift_alerts_lookup ON drift_alerts (source, model, dimension, severity);
