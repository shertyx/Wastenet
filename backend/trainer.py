import os
import threading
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

IMG_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASSES = 6

_state: dict = {
    "status": "idle",   # idle | training | done | error
    "epoch": 0,
    "total_epochs": EPOCHS,
    "train_loss": None,
    "val_loss": None,
    "accuracy": None,
    "best_accuracy": None,
    "message": "",
    "log": [],
}
_lock = threading.Lock()


def get_state() -> dict:
    with _lock:
        return dict(_state)


def _update(**kwargs) -> None:
    with _lock:
        _state.update(kwargs)


def _log(msg: str) -> None:
    with _lock:
        _state["log"] = (_state["log"] + [msg])[-30:]
        _state["message"] = msg


def model_exists() -> bool:
    return os.path.exists(os.path.join(MODELS_DIR, "wastenet.pth"))


def start_training() -> bool:
    with _lock:
        if _state["status"] == "training":
            return False
        _state.update(status="training", epoch=0, train_loss=None, val_loss=None,
                       accuracy=None, best_accuracy=None, log=[], message="Démarrage…")
    t = threading.Thread(target=_run_training, daemon=True)
    t.start()
    return True


class _WasteNet(nn.Module):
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


def _run_training() -> None:
    try:
        import shutil, random
        os.makedirs(MODELS_DIR, exist_ok=True)
        os.makedirs(RESULTS_DIR, exist_ok=True)

        # --- Split dataset ---
        _log("Préparation du dataset (split 80/20)…")
        split_train = os.path.join(RESULTS_DIR, "data", "train")
        split_val   = os.path.join(RESULTS_DIR, "data", "val")
        if os.path.exists(split_train): shutil.rmtree(split_train)
        if os.path.exists(split_val):   shutil.rmtree(split_val)

        for cls in os.listdir(DATA_DIR):
            cls_dir = os.path.join(DATA_DIR, cls)
            if not os.path.isdir(cls_dir): continue
            imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg"))]
            random.shuffle(imgs)
            idx = int(0.8 * len(imgs))
            for f in imgs[:idx]:
                d = os.path.join(split_train, cls); os.makedirs(d, exist_ok=True)
                shutil.copy2(os.path.join(cls_dir, f), d)
            for f in imgs[idx:]:
                d = os.path.join(split_val, cls); os.makedirs(d, exist_ok=True)
                shutil.copy2(os.path.join(cls_dir, f), d)

        train_tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        val_tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])

        train_set = datasets.ImageFolder(split_train, transform=train_tf)
        val_set   = datasets.ImageFolder(split_val,   transform=val_tf)
        train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, num_workers=0)

        n_classes = len(train_set.classes)
        _log(f"Dataset prêt : {len(train_set)} train, {len(val_set)} val — {n_classes} classes")
        _update(total_epochs=EPOCHS)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log(f"Device : {device}")

        model     = _WasteNet(n_classes).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        best_val_loss = float("inf")
        patience_counter = 0
        best_acc = 0.0

        for epoch in range(EPOCHS):
            _update(epoch=epoch + 1)
            _log(f"Epoch {epoch+1}/{EPOCHS} — entraînement…")

            model.train()
            train_loss = 0.0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * imgs.size(0)

            model.eval()
            val_loss, correct, total = 0.0, 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    out  = model(imgs)
                    val_loss += criterion(out, labels).item() * imgs.size(0)
                    correct  += (out.argmax(1) == labels).sum().item()
                    total    += labels.size(0)

            tl  = train_loss / len(train_set)
            vl  = val_loss   / len(val_set)
            acc = correct / total
            if acc > best_acc: best_acc = acc

            _update(train_loss=round(tl, 4), val_loss=round(vl, 4),
                    accuracy=round(acc, 4), best_accuracy=round(best_acc, 4))
            _log(f"Epoch {epoch+1}/{EPOCHS} | train={tl:.4f} | val={vl:.4f} | acc={acc:.1%}")

            if vl < best_val_loss:
                best_val_loss = vl
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(MODELS_DIR, "wastenet.pth"))
                torch.save(train_set.class_to_idx, os.path.join(MODELS_DIR, "class_to_idx.pth"))
                _log(f"  ✓ Meilleur modèle sauvegardé (acc={acc:.1%})")
            else:
                patience_counter += 1
                if patience_counter >= 5:
                    _log("Early stopping déclenché.")
                    break

        # reset cached classifier so next predict reloads fresh weights
        from backend import model as model_module
        model_module._classifier = None

        # --- Auto-evaluate on val set ---
        _log("Évaluation en cours…")
        try:
            from sklearn.metrics import classification_report, confusion_matrix
            best_model = _WasteNet(n_classes).to(device)
            best_model.load_state_dict(torch.load(
                os.path.join(MODELS_DIR, "wastenet.pth"), map_location=device, weights_only=True))
            best_model.eval()
            y_true, y_pred = [], []
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    preds = torch.argmax(best_model(imgs), 1)
                    y_true.extend(labels.cpu().numpy())
                    y_pred.extend(preds.cpu().numpy())

            report = classification_report(y_true, y_pred, target_names=val_set.classes, digits=3)
            with open(os.path.join(RESULTS_DIR, "cnn_evaluation.txt"), "w") as fp:
                fp.write(report)

            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.metrics import ConfusionMatrixDisplay
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(7, 6))
            fig.patch.set_facecolor("#111827")
            ax.set_facecolor("#111827")
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=val_set.classes)
            disp.plot(ax=ax, cmap="Greens", colorbar=False)
            ax.set_title("Matrice de confusion", color="white", pad=12, fontsize=13)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_color("white")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#374151")
            plt.tight_layout()
            plt.savefig(os.path.join(RESULTS_DIR, "cnn_confusion_matrix.png"),
                        dpi=150, bbox_inches="tight", facecolor="#111827")
            plt.close(fig)
            _log("✅ Rapport + matrice de confusion générés.")
        except Exception as eval_err:
            _log(f"⚠ Évaluation échouée : {eval_err}")

        # Save training metadata + append to history
        import json as _json
        from datetime import datetime
        meta = {
            "trained_at": datetime.now().isoformat(),
            "epochs_run": _state["epoch"],
            "best_accuracy": round(best_acc, 4),
        }
        with open(os.path.join(MODELS_DIR, "training_meta.json"), "w") as fp:
            _json.dump(meta, fp)

        hist_path = os.path.join(MODELS_DIR, "training_history.json")
        history = []
        if os.path.exists(hist_path):
            with open(hist_path, "r") as fp:
                history = _json.load(fp)
        history.append({**meta, "run": len(history) + 1})
        with open(hist_path, "w") as fp:
            _json.dump(history, fp)

        _update(status="done", message=f"Entraînement terminé ! Meilleure accuracy : {best_acc:.1%}")
        _log(f"✅ Terminé. Modèle sauvegardé dans models/")

    except Exception as e:
        _update(status="error", message=str(e))
        _log(f"❌ Erreur : {e}")
