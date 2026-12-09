-- Research extensions: deployment-condition experiments, release timelines, prompt provenance.
ALTER TABLE monitor_runs ADD COLUMN condition TEXT NOT NULL DEFAULT 'none';
ALTER TABLE monitor_runs ADD COLUMN system_prompt TEXT;
ALTER TABLE monitor_runs ADD COLUMN series_kind TEXT NOT NULL DEFAULT 'model';
ALTER TABLE prompts ADD COLUMN translation_status TEXT NOT NULL DEFAULT 'source';
ALTER TABLE prompts ADD COLUMN translation_of TEXT;
ALTER TABLE prompts ADD COLUMN tolerance REAL;
