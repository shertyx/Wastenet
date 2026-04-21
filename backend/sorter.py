RECYCLABLE_CLASSES = {"cardboard", "glass", "metal", "paper", "plastic"}


def sort_item(predicted_class: str) -> dict:
    recyclable = predicted_class in RECYCLABLE_CLASSES
    return {
        "recyclable": recyclable,
        "final_label": "recyclable" if recyclable else "trash",
    }
