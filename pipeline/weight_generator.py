import os
import random
from PIL import Image
import piexif

TYPE_PROPERTIES = {
    "cardboard": {"volume_range": (200, 800), "density": 0.2},
    "glass":     {"volume_range": (50, 300),  "density": 2.5},
    "metal":     {"volume_range": (50, 200),  "density": 7.8},
    "paper":     {"volume_range": (10, 200),  "density": 0.1},
    "plastic":   {"volume_range": (50, 500),  "density": 0.9},
    "trash":     {"volume_range": (50, 1000), "density": 1.0},
}

ANOMALY_PROBA = 0.05
ANOMALY_FACTOR = 1.5


def assign_volume_and_weight(material: str, add_anomaly: bool = False) -> tuple:
    props = TYPE_PROPERTIES.get(material.lower(), {"volume_range": (100, 300), "density": 1.0})
    v = random.uniform(*props["volume_range"])
    d = props["density"]
    if add_anomaly and random.random() < ANOMALY_PROBA:
        d *= ANOMALY_FACTOR
    return round(v, 2), round(d * v, 2)


def write_exif(img_path: str, material: str, vol: float, wei: float) -> None:
    with Image.open(img_path) as img:
        exif_data = img.info.get("exif")
        exif_dict = piexif.load(exif_data) if exif_data else {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}
        exif_dict["0th"][piexif.ImageIFD.ImageDescription] = f"Volume={vol}cm3 / Poids={wei}g".encode("utf-8")
        exif_dict["Exif"][piexif.ExifIFD.UserComment] = f"volume:{vol},weight:{wei}".encode("utf-8")
        img.save(img_path, "jpeg", exif=piexif.dump(exif_dict))


def process_directory(directory: str, use_subfolders: bool = True, add_anomaly: bool = False) -> None:
    if use_subfolders:
        for subfolder in os.listdir(directory):
            sub_path = os.path.join(directory, subfolder)
            if not os.path.isdir(sub_path):
                continue
            for fname in os.listdir(sub_path):
                if fname.lower().endswith((".jpg", ".jpeg")):
                    try:
                        vol, wei = assign_volume_and_weight(subfolder, add_anomaly)
                        write_exif(os.path.join(sub_path, fname), subfolder, vol, wei)
                        print(f"[OK] {subfolder}/{fname}")
                    except Exception as e:
                        print(f"[Erreur] {fname}: {e}")
    else:
        for fname in os.listdir(directory):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                material = next((t for t in TYPE_PROPERTIES if t in fname.lower()), "trash")
                try:
                    vol, wei = assign_volume_and_weight(material, add_anomaly)
                    write_exif(os.path.join(directory, fname), material, vol, wei)
                    print(f"[OK] {fname}")
                except Exception as e:
                    print(f"[Erreur] {fname}: {e}")


if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("=== data/clean ===")
    process_directory(os.path.join(BASE_DIR, "data", "clean"), use_subfolders=True, add_anomaly=False)
    print("=== data/unclean ===")
    process_directory(os.path.join(BASE_DIR, "data", "unclean"), use_subfolders=False, add_anomaly=True)
