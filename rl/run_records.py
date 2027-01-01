from datetime import datetime
import json
from pathlib import Path


def create_run_folder(settings):
    project_root = Path(__file__).resolve().parent.parent
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    run_folder = project_root / "runs" / run_name
    run_folder.mkdir(parents=True)

    config_path = run_folder / "config.json"

    config_path.write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )

    return run_folder

def append_event(run_folder, event):
    event_path = Path(run_folder) / "events.jsonl"

    with event_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(event) + "\n")

def save_summary(run_folder, summary):
    summary_path = Path(run_folder) / "summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )