# Sorted Waste Web App — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganiser le pipeline ML, corriger les bugs, et ajouter une interface web Flask + React/Tailwind pour classifier et trier les déchets.

**Architecture:** Flask REST API (port 5000) sert les prédictions WasteNet CNN ; frontend React + Vite (port 5173 en dev) gère l'upload, les résultats, les stats et l'historique.

**Tech Stack:** Python 3.10+, Flask, PyTorch, torchvision, Pillow, piexif (backend) — React 18, TypeScript, Vite, Tailwind CSS 3, Recharts, Axios, React Router 6 (frontend) — pytest (tests)

---

## Carte des fichiers

### Créés
- `backend/app.py` — Flask app factory + enregistrement des routes
- `backend/model.py` — classe WasteNet + fonction d'inférence
- `backend/sorter.py` — logique recyclable/trash
- `backend/history.py` — lecture/écriture/suppression history.json
- `history.json` — persistance historique
- `pipeline/train.py` — split_and_train.py corrigé
- `pipeline/evaluate.py` — evaluate_cnn.py corrigé
- `pipeline/clean_images.py` — déplacé depuis la racine
- `pipeline/weight_generator.py` — fusion des deux weightgenerator
- `pipeline/infer.py` — infer_and_label.py déplacé
- `pipeline/sort.py` — sort_recyclable.py déplacé
- `pipeline/run_pipeline.py` — run_pipeline.py mis à jour
- `tests/__init__.py`
- `tests/test_api.py` — tests pytest pour l'API Flask
- `frontend/` — projet Vite + React + Tailwind
- `requirements.txt`
- `.gitignore`

### Déplacés
- `dataclean/` → `data/clean/`
- `dataunclean/` → `data/unclean/`
- `results/wastenet.pth` → `models/wastenet.pth`
- `results/class_to_idx.pth` + `class_to_idx.pth` (racine) → `models/class_to_idx.pth`

### Supprimés après migration
- `split_and_train.py`, `infer_and_label.py`, `sort_recyclable.py`, `evaluate_cnn.py`, `clean_images.py`, `clean_results.py`, `weightgenerator-clean.py`, `weightgenerator-unclean.py`, `run_pipeline.py` (racine)

---

## Task 1 : Réorganisation de la structure du projet

**Files:**
- Create: `data/clean/`, `data/unclean/`, `models/`, `pipeline/`, `backend/`, `tests/`, `frontend/`
- Delete: fichiers racine listés ci-dessus

- [ ] **Step 1.1 : Créer les dossiers cibles**

```bash
mkdir -p "data/clean" "data/unclean" "models" "pipeline" "backend" "tests" "frontend"
```

- [ ] **Step 1.2 : Déplacer les datasets**

```bash
# Déplace le contenu de dataclean/ vers data/clean/
cp -r dataclean/. data/clean/
cp -r dataunclean/. data/unclean/
```

- [ ] **Step 1.3 : Déplacer les poids du modèle**

```bash
# Copier depuis results/ si existants, sinon depuis la racine
cp results/wastenet.pth models/wastenet.pth 2>/dev/null || true
cp results/class_to_idx.pth models/class_to_idx.pth 2>/dev/null || true
cp class_to_idx.pth models/class_to_idx.pth 2>/dev/null || true
```

- [ ] **Step 1.4 : Créer requirements.txt**

```
flask>=3.0.0
flask-cors>=4.0.0
torch>=2.0.0
torchvision>=0.15.0
Pillow>=10.0.0
piexif>=1.1.3
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
numpy>=1.24.0
pytest>=7.4.0
```

- [ ] **Step 1.5 : Créer .gitignore**

```gitignore
.venv/
__pycache__/
*.pyc
data/
models/
results/
history.json
frontend/node_modules/
frontend/dist/
.superpowers/
*.pth
*.log
*.zip
```

- [ ] **Step 1.6 : Commit**

```bash
git add data/ models/ pipeline/ backend/ tests/ frontend/ requirements.txt .gitignore
git commit -m "chore: reorganize project structure"
```

---

## Task 2 : Corriger les bugs du pipeline — pipeline/train.py

**Files:**
- Create: `pipeline/train.py`

Note: 3 bugs critiques à corriger :
1. Double instanciation des datasets avec `transforms` (le module) au lieu des objets transform
2. `IMG_HEIGHT/WIDTH = 128` mais le modèle attend 150×150 (fc1 = 128 × 17 × 17 correspond à 150×150)
3. `EPOCHS = 1` trop bas, early stopping inutilisable

- [ ] **Step 2.1 : Créer pipeline/train.py**

```python
import os
import random
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "clean")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

SPLIT_TRAIN = os.path.join(RESULTS_DIR, "data", "train")
SPLIT_VAL = os.path.join(RESULTS_DIR, "data", "val")
IMG_SIZE = 150  # CORRIGÉ: 150 pour correspondre à fc1=128*17*17
BATCH_SIZE = 32
EPOCHS = 15    # CORRIGÉ: était 1
NUM_CLASSES = 6
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_dataset():
    if os.path.exists(SPLIT_TRAIN):
        shutil.rmtree(SPLIT_TRAIN)
    if os.path.exists(SPLIT_VAL):
        shutil.rmtree(SPLIT_VAL)
    for class_name in os.listdir(DATA_DIR):
        class_dir = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        images = [f for f in os.listdir(class_dir) if f.lower().endswith((".jpg", ".jpeg"))]
        random.shuffle(images)
        split_idx = int(0.8 * len(images))
        for img in images[:split_idx]:
            dest = os.path.join(SPLIT_TRAIN, class_name)
            os.makedirs(dest, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, img), dest)
        for img in images[split_idx:]:
            dest = os.path.join(SPLIT_VAL, class_name)
            os.makedirs(dest, exist_ok=True)
            shutil.copy2(os.path.join(class_dir, img), dest)


class WasteNet(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3)
        self.pool3 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 17 * 17, 128)  # 150x150 → 17x17 après 3 conv+pool
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


if __name__ == "__main__":
    split_dataset()

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
    ])

    # CORRIGÉ: utilise train_transform/val_transform, pas le module transforms
    train_set = datasets.ImageFolder(SPLIT_TRAIN, transform=train_transform)
    val_set = datasets.ImageFolder(SPLIT_VAL, transform=val_transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    model = WasteNet(NUM_CLASSES).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    patience_counter = 0
    early_stop_patience = 5
    all_preds, all_labels = [], []

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader.dataset)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss/len(train_loader.dataset):.4f} | Val Loss: {avg_val_loss:.4f} | Acc: {correct/total:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "wastenet.pth"))
            torch.save(train_set.class_to_idx, os.path.join(MODELS_DIR, "class_to_idx.pth"))
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print("Early stopping.")
                break

    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns

    conf_mat = confusion_matrix(all_labels, all_preds)
    class_names = list(train_set.class_to_idx.keys())
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_mat, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plt.close()
    print("Modèle sauvegardé dans models/")
```

- [ ] **Step 2.2 : Créer pipeline/evaluate.py**

```python
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VAL_DIR = os.path.join(RESULTS_DIR, "data", "val")

IMG_SIZE = 150  # CORRIGÉ: était 150 dans evaluate mais 128 dans train — uniformisé à 150
BATCH_SIZE = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class WasteNet(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3)
        self.pool3 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 17 * 17, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    val_set = datasets.ImageFolder(VAL_DIR, transform=transform)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
    class_names = val_set.classes

    model = WasteNet(num_classes=len(class_names)).to(device)
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "wastenet.pth"), map_location=device))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = torch.argmax(model(imgs), 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    report_path = os.path.join(RESULTS_DIR, "cnn_evaluation.txt")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title("Matrice de confusion - CNN")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "cnn_confusion_matrix.png"))
    plt.close()
    print(f"Evaluation terminée. Rapport : {report_path}")
```

- [ ] **Step 2.3 : Déplacer les autres scripts pipeline**

```bash
cp infer_and_label.py pipeline/infer.py
cp sort_recyclable.py pipeline/sort.py
cp clean_images.py pipeline/clean_images.py
cp clean_results.py pipeline/clean_results.py
```

Puis dans `pipeline/infer.py` et `pipeline/sort.py`, mettre à jour les chemins :
- `"dataclean"` → `os.path.join(BASE_DIR, "data", "clean")`
- `"dataunclean"` → `os.path.join(BASE_DIR, "data", "unclean")`
- `"results"` → `os.path.join(BASE_DIR, "results")`
- import de `WasteNet` → `from pipeline.train import WasteNet` (ou redéfinir localement)
- Charger le modèle depuis `models/wastenet.pth`

- [ ] **Step 2.4 : Créer pipeline/weight_generator.py (fusion)**

```python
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


def assign_volume_and_weight(material: str, add_anomaly: bool = False) -> tuple[float, float]:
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
```

- [ ] **Step 2.5 : Commit**

```bash
git add pipeline/
git commit -m "feat: reorganize pipeline scripts and fix training bugs"
```

---

## Task 3 : Backend — model.py

**Files:**
- Create: `backend/model.py`

- [ ] **Step 3.1 : Créer backend/model.py**

```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
IMG_SIZE = 150

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])


class WasteNet(nn.Module):
    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(64, 128, 3)
        self.pool3 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 17 * 17, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_to_idx: dict[str, int] = torch.load(
            os.path.join(MODELS_DIR, "class_to_idx.pth"), map_location="cpu"
        )
        self.idx_to_class: dict[int, str] = {v: k for k, v in self.class_to_idx.items()}
        self.model = WasteNet(num_classes=len(self.class_to_idx)).to(self.device)
        self.model.load_state_dict(
            torch.load(os.path.join(MODELS_DIR, "wastenet.pth"), map_location=self.device)
        )
        self.model.eval()

    def predict(self, image: Image.Image) -> dict:
        x = _transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = probs.argmax().item()
        return {
            "class": self.idx_to_class[pred_idx],
            "confidence": round(probs[pred_idx].item(), 4),
            "all_probs": {self.idx_to_class[i]: round(p.item(), 4) for i, p in enumerate(probs)},
        }


_classifier: Classifier | None = None


def get_classifier() -> Classifier:
    global _classifier
    if _classifier is None:
        _classifier = Classifier()
    return _classifier
```

- [ ] **Step 3.2 : Commit**

```bash
git add backend/model.py
git commit -m "feat: add WasteNet classifier backend module"
```

---

## Task 4 : Backend — sorter.py + history.py

**Files:**
- Create: `backend/sorter.py`
- Create: `backend/history.py`

- [ ] **Step 4.1 : Créer backend/sorter.py**

```python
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


def estimate_weight_volume(material: str) -> tuple[float, float]:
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


def sort_item(predicted_class: str, weight: float | None = None, volume: float | None = None) -> dict:
    if weight is None or volume is None:
        volume, weight = estimate_weight_volume(predicted_class)
    recyclable = is_recyclable(predicted_class, weight, volume)
    return {
        "recyclable": recyclable,
        "final_label": "recyclable" if recyclable else "trash",
        "weight": weight,
        "volume": volume,
    }
```

- [ ] **Step 4.2 : Créer backend/history.py**

```python
import json
import os
import uuid
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_FILE = os.path.join(BASE_DIR, "history.json")


def _load() -> list[dict]:
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(records: list[dict]) -> None:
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


def get_all() -> list[dict]:
    return _load()


def clear() -> None:
    _save([])
```

- [ ] **Step 4.3 : Commit**

```bash
git add backend/sorter.py backend/history.py
git commit -m "feat: add sorter and history modules"
```

---

## Task 5 : Backend — app.py (Flask API)

**Files:**
- Create: `backend/app.py`

- [ ] **Step 5.1 : Créer backend/app.py**

```python
import os
import json
from io import BytesIO
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
DATA_UNCLEAN_DIR = os.path.join(BASE_DIR, "data", "unclean")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def create_app(testing: bool = False) -> Flask:
    app = Flask(__name__)
    app.config["TESTING"] = testing
    CORS(app)

    if not testing:
        from backend.model import get_classifier
        from backend.sorter import sort_item
        from backend.history import add_record, get_all, clear

        @app.route("/api/predict", methods=["POST"])
        def predict():
            if "file" not in request.files and "path" not in request.json.get("path", "") if request.is_json else True:
                # Handle both file upload and path-based prediction
                pass

            if "file" in request.files:
                file = request.files["file"]
                if file.filename == "":
                    return jsonify({"error": "No file selected"}), 400
                img = Image.open(BytesIO(file.read()))
                filename = file.filename
            elif request.is_json and "path" in request.json:
                img_path = request.json["path"]
                if not os.path.isabs(img_path):
                    img_path = os.path.join(BASE_DIR, img_path)
                if not os.path.exists(img_path):
                    return jsonify({"error": "File not found"}), 404
                img = Image.open(img_path)
                filename = os.path.basename(img_path)
            else:
                return jsonify({"error": "Provide a file or a path"}), 400

            clf = get_classifier()
            result = clf.predict(img)
            sort_result = sort_item(result["class"])

            record = add_record(
                filename=filename,
                predicted_class=result["class"],
                confidence=result["confidence"],
                recyclable=sort_result["recyclable"],
                weight=sort_result["weight"],
                volume=sort_result["volume"],
            )

            return jsonify({
                "id": record["id"],
                "filename": filename,
                "class": result["class"],
                "confidence": result["confidence"],
                "all_probs": result["all_probs"],
                "recyclable": sort_result["recyclable"],
                "final_label": sort_result["final_label"],
                "weight": sort_result["weight"],
                "volume": sort_result["volume"],
            })

    else:
        # Routes légères pour les tests (pas de modèle)
        @app.route("/api/predict", methods=["POST"])
        def predict():
            if "file" not in request.files:
                return jsonify({"error": "No file provided"}), 400
            return jsonify({"class": "plastic", "confidence": 0.9, "recyclable": True})

    @app.route("/api/dataset-images", methods=["GET"])
    def dataset_images():
        def list_images(directory: str, prefix: str) -> list[dict]:
            items = []
            if not os.path.exists(directory):
                return items
            if os.path.isdir(directory) and any(
                os.path.isdir(os.path.join(directory, d)) for d in os.listdir(directory)
            ):
                for subfolder in sorted(os.listdir(directory)):
                    sub_path = os.path.join(directory, subfolder)
                    if not os.path.isdir(sub_path):
                        continue
                    for fname in sorted(os.listdir(sub_path)):
                        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                            items.append({
                                "path": os.path.join(prefix, subfolder, fname),
                                "filename": fname,
                                "folder": subfolder,
                                "dataset": prefix,
                            })
            else:
                for fname in sorted(os.listdir(directory)):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        items.append({
                            "path": os.path.join(prefix, fname),
                            "filename": fname,
                            "folder": "",
                            "dataset": prefix,
                        })
            return items

        return jsonify({
            "clean": list_images(DATA_CLEAN_DIR, "data/clean"),
            "unclean": list_images(DATA_UNCLEAN_DIR, "data/unclean"),
        })

    @app.route("/api/image", methods=["GET"])
    def serve_image():
        rel_path = request.args.get("path", "")
        abs_path = os.path.join(BASE_DIR, rel_path)
        if not os.path.exists(abs_path):
            return jsonify({"error": "Not found"}), 404
        return send_from_directory(os.path.dirname(abs_path), os.path.basename(abs_path))

    @app.route("/api/stats", methods=["GET"])
    def stats():
        eval_path = os.path.join(RESULTS_DIR, "cnn_evaluation.txt")
        if not os.path.exists(eval_path):
            return jsonify({"error": "Run pipeline/evaluate.py first"}), 404
        with open(eval_path, "r") as f:
            report_text = f.read()
        lines = report_text.strip().split("\n")
        accuracy_line = next((l for l in lines if "accuracy" in l.lower()), "")
        accuracy = float(accuracy_line.split()[-2]) if accuracy_line else None
        return jsonify({"report": report_text, "accuracy": accuracy})

    @app.route("/api/history", methods=["GET"])
    def history_get():
        from backend.history import get_all
        return jsonify(get_all())

    @app.route("/api/history", methods=["DELETE"])
    def history_clear():
        from backend.history import clear
        clear()
        return jsonify({"message": "History cleared"})

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000)
```

- [ ] **Step 5.2 : Créer backend/__init__.py**

```python
```
(fichier vide)

- [ ] **Step 5.3 : Commit**

```bash
git add backend/app.py backend/__init__.py
git commit -m "feat: add Flask API with predict, dataset-images, stats, history endpoints"
```

---

## Task 6 : Tests backend

**Files:**
- Create: `tests/__init__.py`
- Create: `tests/test_api.py`

- [ ] **Step 6.1 : Écrire les tests**

```python
# tests/test_api.py
import io
import json
import os
import pytest
from PIL import Image
from backend.app import create_app


@pytest.fixture
def client():
    app = create_app(testing=True)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def make_fake_image() -> io.BytesIO:
    img = Image.new("RGB", (150, 150), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_predict_no_file(client):
    response = client.post("/api/predict")
    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data


def test_predict_with_file(client):
    buf = make_fake_image()
    response = client.post(
        "/api/predict",
        data={"file": (buf, "test.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    data = response.get_json()
    assert "class" in data
    assert "confidence" in data
    assert "recyclable" in data


def test_dataset_images(client):
    response = client.get("/api/dataset-images")
    assert response.status_code == 200
    data = response.get_json()
    assert "clean" in data
    assert "unclean" in data
    assert isinstance(data["clean"], list)
    assert isinstance(data["unclean"], list)


def test_history_get(client):
    response = client.get("/api/history")
    assert response.status_code == 200
    assert isinstance(response.get_json(), list)


def test_history_clear(client):
    response = client.delete("/api/history")
    assert response.status_code == 200
    assert response.get_json()["message"] == "History cleared"
```

- [ ] **Step 6.2 : Lancer les tests**

```bash
python -m pytest tests/test_api.py -v
```

Résultat attendu : 5 tests PASSED

- [ ] **Step 6.3 : Commit**

```bash
git add tests/
git commit -m "test: add backend API tests"
```

---

## Task 7 : Frontend — Scaffold Vite + React + Tailwind

**Files:**
- Create: `frontend/` (projet Vite)

- [ ] **Step 7.1 : Initialiser le projet**

```bash
cd frontend
npm create vite@latest . -- --template react-ts
npm install
npm install -D tailwindcss@3 postcss autoprefixer
npm install react-router-dom axios recharts
npm install -D @types/recharts
npx tailwindcss init -p
```

- [ ] **Step 7.2 : Configurer tailwind.config.js**

```js
/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: { extend: {} },
  plugins: [],
}
```

- [ ] **Step 7.3 : Remplacer src/index.css**

```css
@tailwind base;
@tailwind components;
@tailwind utilities;
```

- [ ] **Step 7.4 : Configurer le proxy Vite vers Flask (vite.config.ts)**

```ts
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://localhost:5000',
    },
  },
})
```

- [ ] **Step 7.5 : Créer src/App.tsx avec la navigation**

```tsx
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import Analyze from './pages/Analyze'
import Stats from './pages/Stats'
import History from './pages/History'

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-gray-950 text-gray-100">
        <nav className="bg-gray-900 border-b border-gray-800 px-6 py-3 flex gap-6 items-center">
          <span className="text-green-400 font-bold text-lg mr-4">♻ SortedWaste</span>
          {['Analyze', 'Stats', 'History'].map((page) => (
            <NavLink
              key={page}
              to={`/${page.toLowerCase()}`}
              className={({ isActive }) =>
                `text-sm font-medium transition-colors ${isActive ? 'text-green-400' : 'text-gray-400 hover:text-white'}`
              }
            >
              {page}
            </NavLink>
          ))}
        </nav>
        <main className="max-w-5xl mx-auto px-6 py-8">
          <Routes>
            <Route path="/" element={<Analyze />} />
            <Route path="/analyze" element={<Analyze />} />
            <Route path="/stats" element={<Stats />} />
            <Route path="/history" element={<History />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  )
}
```

- [ ] **Step 7.6 : Lancer le frontend pour vérifier que ça compile**

```bash
cd frontend && npm run dev
```

Attendu : `http://localhost:5173` accessible, navigation visible.

- [ ] **Step 7.7 : Commit**

```bash
git add frontend/
git commit -m "feat: scaffold React + Vite + Tailwind frontend"
```

---

## Task 8 : Frontend — Page Analyze

**Files:**
- Create: `frontend/src/pages/Analyze.tsx`
- Create: `frontend/src/components/PredictionCard.tsx`

- [ ] **Step 8.1 : Créer frontend/src/components/PredictionCard.tsx**

```tsx
interface Props {
  result: {
    filename: string
    class: string
    confidence: number
    recyclable: boolean
    final_label: string
    weight: number
    volume: number
    all_probs: Record<string, number>
  }
}

const CLASS_COLORS: Record<string, string> = {
  cardboard: 'bg-yellow-800',
  glass: 'bg-blue-600',
  metal: 'bg-gray-500',
  paper: 'bg-yellow-500',
  plastic: 'bg-red-500',
  trash: 'bg-gray-700',
}

export default function PredictionCard({ result }: Props) {
  return (
    <div className="bg-gray-900 rounded-xl border border-gray-800 p-6 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-gray-400 text-sm">{result.filename}</p>
          <h2 className="text-2xl font-bold capitalize">{result.class}</h2>
          <p className="text-gray-400 text-sm">Confidence: {(result.confidence * 100).toFixed(1)}%</p>
        </div>
        <span className={`px-4 py-2 rounded-full text-white font-semibold text-sm ${result.recyclable ? 'bg-green-600' : 'bg-red-600'}`}>
          {result.recyclable ? '♻ Recyclable' : '🗑 Trash'}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div className="bg-gray-800 rounded-lg p-3 text-center">
          <p className="text-gray-400 text-xs uppercase tracking-wide">Poids estimé</p>
          <p className="text-xl font-semibold">{result.weight.toFixed(1)} g</p>
        </div>
        <div className="bg-gray-800 rounded-lg p-3 text-center">
          <p className="text-gray-400 text-xs uppercase tracking-wide">Volume estimé</p>
          <p className="text-xl font-semibold">{result.volume.toFixed(1)} cm³</p>
        </div>
      </div>

      <div>
        <p className="text-gray-400 text-xs uppercase tracking-wide mb-2">Probabilités par classe</p>
        <div className="space-y-1">
          {Object.entries(result.all_probs)
            .sort(([, a], [, b]) => b - a)
            .map(([cls, prob]) => (
              <div key={cls} className="flex items-center gap-2">
                <span className="text-xs w-20 capitalize text-gray-400">{cls}</span>
                <div className="flex-1 bg-gray-800 rounded-full h-2">
                  <div
                    className={`h-2 rounded-full ${CLASS_COLORS[cls] ?? 'bg-gray-500'}`}
                    style={{ width: `${(prob * 100).toFixed(1)}%` }}
                  />
                </div>
                <span className="text-xs text-gray-400 w-12 text-right">{(prob * 100).toFixed(1)}%</span>
              </div>
            ))}
        </div>
      </div>
    </div>
  )
}
```

- [ ] **Step 8.2 : Créer frontend/src/pages/Analyze.tsx**

```tsx
import { useState, useRef } from 'react'
import axios from 'axios'
import PredictionCard from '../components/PredictionCard'

type Mode = 'upload' | 'dataset'
type DatasetImages = { clean: DatasetItem[]; unclean: DatasetItem[] }
interface DatasetItem { path: string; filename: string; folder: string; dataset: string }

export default function Analyze() {
  const [mode, setMode] = useState<Mode>('upload')
  const [preview, setPreview] = useState<string | null>(null)
  const [result, setResult] = useState<any>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [datasetImages, setDatasetImages] = useState<DatasetImages | null>(null)
  const [datasetFilter, setDatasetFilter] = useState<'clean' | 'unclean'>('clean')
  const fileRef = useRef<HTMLInputElement>(null)

  async function loadDatasetImages() {
    const { data } = await axios.get<DatasetImages>('/api/dataset-images')
    setDatasetImages(data)
  }

  function handleModeChange(newMode: Mode) {
    setMode(newMode)
    setResult(null)
    setError(null)
    setPreview(null)
    if (newMode === 'dataset' && !datasetImages) loadDatasetImages()
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    setPreview(URL.createObjectURL(file))
    setResult(null)
    setError(null)
    setLoading(true)
    try {
      const form = new FormData()
      form.append('file', file)
      const { data } = await axios.post('/api/predict', form)
      setResult(data)
    } catch (err: any) {
      setError(err.response?.data?.error ?? 'Erreur serveur')
    } finally {
      setLoading(false)
    }
  }

  async function handleDatasetSelect(item: DatasetItem) {
    setPreview(`/api/image?path=${encodeURIComponent(item.path)}`)
    setResult(null)
    setError(null)
    setLoading(true)
    try {
      const { data } = await axios.post('/api/predict', { path: item.path }, { headers: { 'Content-Type': 'application/json' } })
      setResult(data)
    } catch (err: any) {
      setError(err.response?.data?.error ?? 'Erreur serveur')
    } finally {
      setLoading(false)
    }
  }

  const currentDataset = datasetImages?.[datasetFilter] ?? []

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Analyser un déchet</h1>

      {/* Toggle mode */}
      <div className="flex bg-gray-900 rounded-lg p-1 w-fit">
        {(['upload', 'dataset'] as Mode[]).map((m) => (
          <button
            key={m}
            onClick={() => handleModeChange(m)}
            className={`px-4 py-2 rounded-md text-sm font-medium transition-colors ${mode === m ? 'bg-green-600 text-white' : 'text-gray-400 hover:text-white'}`}
          >
            {m === 'upload' ? '📤 Upload' : '🗂 Dataset'}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <div>
          {mode === 'upload' ? (
            <div
              onClick={() => fileRef.current?.click()}
              className="border-2 border-dashed border-gray-700 hover:border-green-500 rounded-xl p-8 text-center cursor-pointer transition-colors"
            >
              <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={handleFileUpload} />
              {preview ? (
                <img src={preview} alt="preview" className="max-h-64 mx-auto rounded-lg object-contain" />
              ) : (
                <>
                  <p className="text-4xl mb-2">📷</p>
                  <p className="text-gray-400">Cliquez pour sélectionner une image</p>
                  <p className="text-gray-600 text-sm mt-1">JPG, PNG acceptés</p>
                </>
              )}
            </div>
          ) : (
            <div className="space-y-3">
              <div className="flex gap-2">
                {(['clean', 'unclean'] as const).map((d) => (
                  <button
                    key={d}
                    onClick={() => setDatasetFilter(d)}
                    className={`px-3 py-1 rounded text-sm ${datasetFilter === d ? 'bg-green-600 text-white' : 'bg-gray-800 text-gray-400'}`}
                  >
                    {d === 'clean' ? 'data/clean' : 'data/unclean'} ({datasetImages?.[d].length ?? '…'})
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-3 gap-2 max-h-80 overflow-y-auto pr-1">
                {currentDataset.slice(0, 60).map((item) => (
                  <button
                    key={item.path}
                    onClick={() => handleDatasetSelect(item)}
                    className="aspect-square rounded-lg overflow-hidden border-2 border-transparent hover:border-green-500 transition-colors"
                  >
                    <img
                      src={`/api/image?path=${encodeURIComponent(item.path)}`}
                      alt={item.filename}
                      className="w-full h-full object-cover"
                    />
                  </button>
                ))}
              </div>
              {preview && <img src={preview} alt="selected" className="max-h-48 rounded-lg object-contain mt-2" />}
            </div>
          )}
        </div>

        {/* Result panel */}
        <div>
          {loading && (
            <div className="flex items-center justify-center h-40 text-green-400">
              <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-green-400" />
            </div>
          )}
          {error && <p className="text-red-400 bg-red-950 border border-red-800 rounded-lg p-4">{error}</p>}
          {result && !loading && <PredictionCard result={result} />}
          {!result && !loading && !error && (
            <div className="flex items-center justify-center h-40 text-gray-600 border-2 border-dashed border-gray-800 rounded-xl">
              <p>Le résultat apparaîtra ici</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
```

- [ ] **Step 8.3 : Commit**

```bash
git add frontend/src/pages/Analyze.tsx frontend/src/components/PredictionCard.tsx
git commit -m "feat: add Analyze page with upload and dataset browser"
```

---

## Task 9 : Frontend — Page Stats

**Files:**
- Create: `frontend/src/pages/Stats.tsx`

- [ ] **Step 9.1 : Créer frontend/src/pages/Stats.tsx**

```tsx
import { useEffect, useState } from 'react'
import axios from 'axios'
import { PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer } from 'recharts'

const COLORS = ['#22c55e', '#3b82f6', '#a3a3a3', '#eab308', '#ef4444', '#6b7280']

interface StatsData {
  report: string
  accuracy: number | null
}

function parseReportRows(report: string): { class: string; precision: string; recall: string; f1: string; support: string }[] {
  const lines = report.split('\n').filter(l => l.trim() && !l.includes('accuracy') && !l.includes('avg') && !l.includes('precision'))
  return lines.map(l => {
    const parts = l.trim().split(/\s+/)
    if (parts.length < 5) return null
    return { class: parts[0], precision: parts[1], recall: parts[2], f1: parts[3], support: parts[4] }
  }).filter(Boolean) as any[]
}

export default function Stats() {
  const [stats, setStats] = useState<StatsData | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    axios.get<StatsData>('/api/stats')
      .then(r => setStats(r.data))
      .catch(e => setError(e.response?.data?.error ?? 'Erreur'))
  }, [])

  if (error) return <p className="text-red-400 bg-red-950 border border-red-800 rounded-lg p-4">{error}</p>
  if (!stats) return <p className="text-gray-400 animate-pulse">Chargement…</p>

  const rows = parseReportRows(stats.report)
  const pieData = rows.map((r, i) => ({ name: r.class, value: parseFloat(r.f1) }))

  return (
    <div className="space-y-8">
      <h1 className="text-2xl font-bold">Statistiques du modèle</h1>

      {stats.accuracy !== null && (
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-6 text-center">
          <p className="text-gray-400 text-sm uppercase tracking-wide">Accuracy globale</p>
          <p className="text-5xl font-bold text-green-400 mt-2">{(stats.accuracy * 100).toFixed(1)}%</p>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
          <h2 className="text-lg font-semibold mb-4">F1-Score par classe</h2>
          <ResponsiveContainer width="100%" height={260}>
            <PieChart>
              <Pie data={pieData} cx="50%" cy="50%" outerRadius={90} dataKey="value" label={({ name, value }) => `${name} ${(value*100).toFixed(0)}%`}>
                {pieData.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
              </Pie>
              <Tooltip formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="bg-gray-900 border border-gray-800 rounded-xl p-6">
          <h2 className="text-lg font-semibold mb-4">Rapport de classification</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-gray-500 text-xs uppercase">
                  <th className="text-left pb-2">Classe</th>
                  <th className="text-right pb-2">Precision</th>
                  <th className="text-right pb-2">Recall</th>
                  <th className="text-right pb-2">F1</th>
                  <th className="text-right pb-2">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800">
                {rows.map(r => (
                  <tr key={r.class}>
                    <td className="py-2 capitalize">{r.class}</td>
                    <td className="text-right text-gray-300">{r.precision}</td>
                    <td className="text-right text-gray-300">{r.recall}</td>
                    <td className="text-right text-green-400 font-medium">{r.f1}</td>
                    <td className="text-right text-gray-500">{r.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}
```

- [ ] **Step 9.2 : Commit**

```bash
git add frontend/src/pages/Stats.tsx
git commit -m "feat: add Stats page with accuracy and classification report"
```

---

## Task 10 : Frontend — Page History

**Files:**
- Create: `frontend/src/pages/History.tsx`

- [ ] **Step 10.1 : Créer frontend/src/pages/History.tsx**

```tsx
import { useEffect, useState } from 'react'
import axios from 'axios'

interface HistoryRecord {
  id: string
  filename: string
  class: string
  confidence: number
  recyclable: boolean
  final_label: string
  weight: number
  volume: number
  timestamp: string
}

export default function History() {
  const [records, setRecords] = useState<HistoryRecord[]>([])
  const [loading, setLoading] = useState(true)

  async function load() {
    setLoading(true)
    const { data } = await axios.get<HistoryRecord[]>('/api/history')
    setRecords(data)
    setLoading(false)
  }

  async function clearHistory() {
    await axios.delete('/api/history')
    setRecords([])
  }

  useEffect(() => { load() }, [])

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-bold">Historique</h1>
        {records.length > 0 && (
          <button
            onClick={clearHistory}
            className="px-4 py-2 bg-red-600 hover:bg-red-700 text-white rounded-lg text-sm font-medium transition-colors"
          >
            🗑 Vider l'historique
          </button>
        )}
      </div>

      {loading && <p className="text-gray-400 animate-pulse">Chargement…</p>}

      {!loading && records.length === 0 && (
        <div className="text-center py-16 text-gray-600 border-2 border-dashed border-gray-800 rounded-xl">
          <p className="text-4xl mb-2">📭</p>
          <p>Aucune analyse enregistrée</p>
        </div>
      )}

      {records.length > 0 && (
        <div className="bg-gray-900 border border-gray-800 rounded-xl overflow-hidden">
          <table className="w-full text-sm">
            <thead className="bg-gray-800 text-gray-400 text-xs uppercase">
              <tr>
                <th className="text-left px-4 py-3">Fichier</th>
                <th className="text-left px-4 py-3">Classe</th>
                <th className="text-right px-4 py-3">Confiance</th>
                <th className="text-center px-4 py-3">Résultat</th>
                <th className="text-right px-4 py-3">Poids</th>
                <th className="text-right px-4 py-3">Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800">
              {records.map(r => (
                <tr key={r.id} className="hover:bg-gray-800/50 transition-colors">
                  <td className="px-4 py-3 text-gray-300 max-w-32 truncate">{r.filename}</td>
                  <td className="px-4 py-3 capitalize font-medium">{r.class}</td>
                  <td className="px-4 py-3 text-right text-gray-400">{(r.confidence * 100).toFixed(1)}%</td>
                  <td className="px-4 py-3 text-center">
                    <span className={`px-2 py-1 rounded-full text-xs font-semibold ${r.recyclable ? 'bg-green-900 text-green-300' : 'bg-red-900 text-red-300'}`}>
                      {r.recyclable ? '♻ Recyclable' : '🗑 Trash'}
                    </span>
                  </td>
                  <td className="px-4 py-3 text-right text-gray-400">{r.weight.toFixed(1)} g</td>
                  <td className="px-4 py-3 text-right text-gray-500 text-xs">
                    {new Date(r.timestamp).toLocaleString('fr-FR')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
```

- [ ] **Step 10.2 : Commit**

```bash
git add frontend/src/pages/History.tsx
git commit -m "feat: add History page with clear functionality"
```

---

## Task 11 : Test d'intégration final

- [ ] **Step 11.1 : Lancer le backend**

```bash
python -m backend.app
```

Attendu : `Running on http://127.0.0.1:5000`

- [ ] **Step 11.2 : Lancer le frontend**

```bash
cd frontend && npm run dev
```

Attendu : `http://localhost:5173` accessible

- [ ] **Step 11.3 : Tests manuels golden path**

1. **Analyze > Upload** : uploader une image JPEG → vérifier classe + recyclable affiché
2. **Analyze > Dataset** : switcher vers dataset, cliquer une image → vérifier prédiction
3. **Stats** : vérifier que la page charge (ou affiche le message si evaluate.py pas encore lancé)
4. **History** : vérifier que les 2 analyses précédentes apparaissent
5. **History > Vider** : cliquer "Vider l'historique" → tableau vide

- [ ] **Step 11.4 : Lancer les tests backend une dernière fois**

```bash
python -m pytest tests/ -v
```

Attendu : tous PASSED

- [ ] **Step 11.5 : Supprimer les anciens fichiers racine**

```bash
rm split_and_train.py infer_and_label.py sort_recyclable.py evaluate_cnn.py
rm clean_images.py clean_results.py weightgenerator-clean.py weightgenerator-unclean.py
rm run_pipeline.py class_to_idx.pth
```

- [ ] **Step 11.6 : Commit final**

```bash
git add -A
git commit -m "chore: remove legacy root scripts, finalize project structure"
```
