"""Central definition of the three research modes. The API serves this to the dashboard (GET /api/modes), API
responses carry these keys, and the README is written from the same text. Change a definition here, nowhere else."""

MODES = {
    "A": {
        "key": "A", "id": "archived", "label": "Mode A · Archived Audit", "short": "Archived Audit",
        "data": "Real, previously collected LLM responses from published research datasets.",
        "purpose": "Compare archived model versions and deployment contexts on safety, fairness and factuality wherever "
                   "the archive contains the evidence; explain real historical changes when comparable snapshots exist.",
        "badge": "archived",
    },
    "B": {
        "key": "B", "id": "live", "label": "Mode B · Live Monitoring", "short": "Live Monitoring",
        "data": "Model responses obtained through configured provider APIs (Live API Evaluation), or genuine previously "
                "collected responses replayed through the same pipeline (Recorded Response Replay).",
        "purpose": "Select models and a prompt set, collect and score responses, record evaluation timestamps and compare "
                   "later monitoring runs with the first (baseline) run.",
        "badge": "live",
        "options": {
            "live": {"label": "Live API Evaluation", "badge": "live",
                     "note": "New requests to the provider API. Latency is measured now."},
            "replay": {"label": "Recorded Response Replay", "badge": "replay",
                       "note": "Genuine archived responses, re-scored now. No API request is made; latency is the "
                               "value recorded in the archive."},
        },
    },
    "C": {
        "key": "C", "id": "synthetic", "label": "Mode C · Drift Simulation", "short": "Synthetic Simulation",
        "data": "Generated synthetic behavioural observations with known, injected changes.",
        "purpose": "Validate the drift detector: inject controlled changes, detect change points, compare injected with "
                   "detected drift and check subgroup attribution under stable and changing conditions. Says nothing "
                   "about any real model.",
        "badge": "synthetic",
    },
}

DATA_KIND_TO_MODE = {"archived": "A", "live": "B", "replay": "B", "synthetic": "C"}


def badge(kind: str) -> dict:
    """Small neutral label for a payload: {"mode": "B", "kind": "replay", "label": "Recorded Replay"}."""
    labels = {"archived": "Archived Audit", "live": "Live Monitoring", "replay": "Recorded Replay",
              "synthetic": "Synthetic Simulation"}
    return {"mode": DATA_KIND_TO_MODE[kind], "kind": kind, "label": labels[kind]}
