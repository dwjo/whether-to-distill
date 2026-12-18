import json
from pathlib import Path

GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
TEACHER_PENALTY = 100.0


def save(path, experiment, config, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(experiment=experiment, config=config, rows=rows), indent=1))
    print(f"{len(rows)} cells -> {path}")
