import json
import os
import uuid
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_FILE = os.path.join(BASE_DIR, "history.json")


def _load() -> list:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(records: list) -> None:
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def add_record(filename: str, predicted_class: str, confidence: float,
               recyclable: bool, weight: float, volume: float) -> dict:
    record = {
        "id": str(uuid.uuid4()),
        "filename": filename,
        "class": predicted_class,
        "confidence": confidence,
        "recyclable": recyclable,
        "final_label": "recyclable" if recyclable else "trash",
        "weight": weight,
        "volume": volume,
        "timestamp": datetime.now().isoformat(),
    }
    records = _load()
    records.insert(0, record)
    _save(records)
    return record


def get_all() -> list:
    return _load()


def clear() -> None:
    _save([])
