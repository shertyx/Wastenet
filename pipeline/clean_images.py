import os
from PIL import Image, UnidentifiedImageError

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIRS = [
    os.path.join(BASE_DIR, "data", "clean"),
    os.path.join(BASE_DIR, "data", "unclean"),
]


def is_image_corrupted(filepath: str) -> bool:
    try:
        with Image.open(filepath) as img:
            img.verify()
        return False
    except (UnidentifiedImageError, IOError, OSError):
        return True


def clean_folder(folder: str) -> list:
    removed = []
    for root, _, files in os.walk(folder):
        for filename in files:
            filepath = os.path.join(root, filename)
            if is_image_corrupted(filepath):
                print(f"[SUPPRIMÉ] Image corrompue : {filepath}")
                os.remove(filepath)
                removed.append(filepath)
    return removed


if __name__ == "__main__":
    total_removed = []
    print("Démarrage du nettoyage des images corrompues...\n")
    for data_dir in DATA_DIRS:
        print(f"Vérification : {data_dir}")
        removed = clean_folder(data_dir)
        total_removed.extend(removed)
        print(f" {len(removed)} image(s) supprimée(s)\n")

    if total_removed:
        log_path = os.path.join(BASE_DIR, "removed_images.log")
        with open(log_path, "w", encoding="utf-8") as log:
            for path in total_removed:
                log.write(path + "\n")
        print(f"Liste enregistrée dans {log_path}")

    print(f"Nettoyage terminé : {len(total_removed)} image(s) supprimée(s) au total.")
