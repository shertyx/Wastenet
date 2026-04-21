import random

RECYCLABLE_CLASSES = {"cardboard", "glass", "metal", "paper", "plastic"}

TYPE_PROPERTIES = {
    "cardboard": {"volume_range": (200, 800), "density": 0.2},
    "glass":     {"volume_range": (50, 300),  "density": 2.5},
    "metal":     {"volume_range": (50, 200),  "density": 7.8},
    "paper":     {"volume_range": (10, 200),  "density": 0.1},
    "plastic":   {"volume_range": (50, 500),  "density": 0.9},
    "trash":     {"volume_range": (50, 1000), "density": 1.0},
}

ANOMALY_FACTOR = 1.8


def estimate_weight_volume(material: str) -> tuple:
    props = TYPE_PROPERTIES.get(material, {"volume_range": (100, 300), "density": 1.0})
    v = random.uniform(*props["volume_range"])
    w = props["density"] * v
    return round(v, 2), round(w, 2)


def is_recyclable(predicted_class: str, weight: float, volume: float) -> bool:
    if predicted_class not in RECYCLABLE_CLASSES:
        return False
    props = TYPE_PROPERTIES.get(predicted_class, {"volume_range": (100, 300), "density": 1.0})
    max_volume = props["volume_range"][1]
    max_weight = props["density"] * max_volume
    if weight > max_weight * ANOMALY_FACTOR or volume > max_volume * ANOMALY_FACTOR:
        return False
    return True


def sort_item(predicted_class: str, weight: float = None, volume: float = None) -> dict:
    if weight is None or volume is None:
        volume, weight = estimate_weight_volume(predicted_class)
    recyclable = is_recyclable(predicted_class, weight, volume)
    return {
        "recyclable": recyclable,
        "final_label": "recyclable" if recyclable else "trash",
        "weight": weight,
        "volume": volume,
    }
