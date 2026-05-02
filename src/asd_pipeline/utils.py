from pathlib import Path
from typing import Any, Dict, Iterable, List
import json


def minmax_scale(values: Iterable[float]) -> List[float]:
    values_list = [float(value) for value in values]
    if not values_list:
        return []
    minimum = min(values_list)
    maximum = max(values_list)
    if maximum == minimum:
        return [1.0 if maximum > 0 else 0.0 for _ in values_list]
    scale = maximum - minimum
    return [(value - minimum) / scale for value in values_list]


def dump_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
