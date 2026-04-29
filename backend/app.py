import os
import base64
from io import BytesIO
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
from PIL import Image


def _thumbnail_b64(img: Image.Image) -> str:
    thumb = img.convert("RGB").resize((80, 80), Image.Resampling.LANCZOS)
    buf = BytesIO()
    thumb.save(buf, format="JPEG", quality=60)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
DATA_UNCLEAN_DIR = os.path.join(BASE_DIR, "data", "unclean")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def create_app(testing: bool = False) -> Flask:
    app = Flask(__name__)
    app.config["TESTING"] = testing
    CORS(app)

    @app.route("/api/predict", methods=["POST"])
    def predict():
        img = None
        filename = "unknown.jpg"

        if "file" in request.files:
            file = request.files["file"]
            if file.filename == "":
                return jsonify({"error": "No file selected"}), 400
            img = Image.open(BytesIO(file.read()))
            filename = file.filename
        elif request.is_json and request.json and "path" in request.json:
            rel_path = request.json["path"]
            abs_path = os.path.join(BASE_DIR, rel_path) if not os.path.isabs(rel_path) else rel_path
            if not os.path.exists(abs_path):
                return jsonify({"error": "File not found"}), 404
            img = Image.open(abs_path)
            filename = os.path.basename(abs_path)
        else:
            return jsonify({"error": "Provide a file or a path"}), 400

        if testing:
            return jsonify({
                "id": "test-id",
                "filename": filename,
                "class": "plastic",
                "confidence": 0.9,
                "all_probs": {"plastic": 0.9, "glass": 0.05, "metal": 0.02, "paper": 0.01, "cardboard": 0.01, "trash": 0.01},
                "recyclable": True,
                "final_label": "recyclable",
            })

        from backend.model import get_classifier
        from backend.sorter import sort_item
        from backend.history import add_record

        try:
            clf = get_classifier()
        except FileNotFoundError:
            return jsonify({"error": "Modèle non trouvé. Lance d'abord : python pipeline/train.py"}), 503
        result = clf.predict(img)
        sort_result = sort_item(result["class"])

        record = add_record(
            filename=filename,
            predicted_class=result["class"],
            confidence=result["confidence"],
            recyclable=sort_result["recyclable"],
            thumbnail=_thumbnail_b64(img),
        )

        return jsonify({
            "id": record["id"],
            "filename": filename,
            "class": result["class"],
            "confidence": result["confidence"],
            "all_probs": result["all_probs"],
            "recyclable": sort_result["recyclable"],
            "final_label": sort_result["final_label"],
        })

    @app.route("/api/dataset-images", methods=["GET"])
    def dataset_images():
        def list_images(directory: str, prefix: str) -> list:
            items = []
            if not os.path.exists(directory):
                return items
            has_subfolders = any(
                os.path.isdir(os.path.join(directory, d)) for d in os.listdir(directory)
            )
            if has_subfolders:
                for subfolder in sorted(os.listdir(directory)):
                    sub_path = os.path.join(directory, subfolder)
                    if not os.path.isdir(sub_path):
                        continue
                    for fname in sorted(os.listdir(sub_path)):
                        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                            items.append({
                                "path": f"{prefix}/{subfolder}/{fname}",
                                "filename": fname,
                                "folder": subfolder,
                                "dataset": prefix,
                            })
            else:
                for fname in sorted(os.listdir(directory)):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                        items.append({
                            "path": f"{prefix}/{fname}",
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
        if not os.path.exists(abs_path) or not os.path.isfile(abs_path):
            return jsonify({"error": "Not found"}), 404
        return send_file(abs_path)

    @app.route("/api/stats", methods=["GET"])
    def stats():
        eval_path = os.path.join(RESULTS_DIR, "cnn_evaluation.txt")

        if not os.path.exists(eval_path):
            # Auto-generate if model + val split exist
            model_path = os.path.join(BASE_DIR, "models", "wastenet.pth")
            idx_path   = os.path.join(BASE_DIR, "models", "class_to_idx.pth")
            val_dir    = os.path.join(RESULTS_DIR, "data", "val")
            if not os.path.exists(model_path) or not os.path.exists(val_dir):
                return jsonify({"error": "Lance d'abord pipeline/evaluate.py"}), 404
            try:
                import torch, torch.nn as nn, torch.nn.functional as F
                from torchvision import datasets, transforms
                from torch.utils.data import DataLoader
                from sklearn.metrics import classification_report as clf_report

                IMG_SIZE, BATCH = 150, 32
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                val_tf = transforms.Compose([
                    transforms.Resize((IMG_SIZE, IMG_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5]*3, [0.5]*3),
                ])
                val_set    = datasets.ImageFolder(val_dir, transform=val_tf)
                val_loader = DataLoader(val_set, batch_size=BATCH, num_workers=0)

                from backend.model import WasteNet
                model = WasteNet(len(val_set.classes)).to(device)
                model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
                model.eval()

                y_true, y_pred = [], []
                with torch.no_grad():
                    for imgs, labels in val_loader:
                        imgs, labels = imgs.to(device), labels.to(device)
                        y_pred.extend(torch.argmax(model(imgs), 1).cpu().numpy())
                        y_true.extend(labels.cpu().numpy())

                report_text = clf_report(y_true, y_pred, target_names=val_set.classes, digits=3)
                os.makedirs(RESULTS_DIR, exist_ok=True)
                with open(eval_path, "w") as fp:
                    fp.write(report_text)
            except Exception as e:
                return jsonify({"error": f"Évaluation échouée : {e}"}), 500

        with open(eval_path, "r") as f:
            report_text = f.read()
        accuracy = None
        for line in report_text.split("\n"):
            if "accuracy" in line.lower():
                parts = line.split()
                for p in parts:
                    try:
                        v = float(p)
                        if 0.0 <= v <= 1.0:
                            accuracy = v
                            break
                    except ValueError:
                        continue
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

    @app.route("/api/gradcam", methods=["POST"])
    def gradcam():
        import torch
        import torch.nn.functional as F
        import numpy as np
        import traceback as _tb
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.cm as mpl_cm

        img = None
        if "file" in request.files:
            f = request.files["file"]
            img = Image.open(BytesIO(f.read())).convert("RGB")
        elif request.is_json and request.json and "path" in request.json:
            rel = request.json["path"]
            abs_p = os.path.join(BASE_DIR, rel) if not os.path.isabs(rel) else rel
            if not os.path.exists(abs_p):
                return jsonify({"error": "File not found"}), 404
            img = Image.open(abs_p).convert("RGB")
        else:
            return jsonify({"error": "Provide a file or path"}), 400

        try:
            from backend.model import get_classifier, _transform
            clf = get_classifier()
            model, device = clf.model, clf.device

            x = _transform(img).unsqueeze(0).to(device)

            # Split forward manually — no hooks, no retain_grad issues
            with torch.enable_grad():
                h = model.pool1(F.relu(model.conv1(x)))
                h = model.pool2(F.relu(model.conv2(h)))
                features = F.relu(model.conv3(h))   # [1, 128, H, W]
                features.retain_grad()
                logits = model.fc2(F.relu(model.fc1(
                    model.pool3(features).view(x.size(0), -1)
                )))
                model.zero_grad()
                logits[0, int(logits.argmax(1).item())].backward()

            grads = features.grad                                    # [1, 128, H, W]
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * features).sum(dim=1))           # [1, H, W]
            cam = cam.squeeze().detach().cpu().numpy()               # [H, W]
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

            cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize(
                (150, 150), Image.Resampling.BILINEAR)
            heatmap = (mpl_cm.jet(np.array(cam_pil) / 255.0)[:, :, :3] * 255).astype(np.uint8)
            orig    = np.array(img.resize((150, 150)))
            overlay = (0.55 * orig + 0.45 * heatmap).clip(0, 255).astype(np.uint8)

            buf = BytesIO()
            Image.fromarray(overlay).save(buf, format="PNG")
            buf.seek(0)
            return send_file(buf, mimetype="image/png")

        except FileNotFoundError:
            return jsonify({"error": "Modèle non trouvé"}), 503
        except Exception as e:
            return jsonify({"error": str(e), "detail": _tb.format_exc()}), 500

    @app.route("/api/augmentation-preview", methods=["GET"])
    def augmentation_preview():
        import random
        from torchvision.transforms import functional as TF

        all_imgs = []
        for cls in os.listdir(DATA_CLEAN_DIR):
            cls_p = os.path.join(DATA_CLEAN_DIR, cls)
            if os.path.isdir(cls_p):
                for f in os.listdir(cls_p):
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        all_imgs.append(os.path.join(cls_p, f))
        if not all_imgs:
            return jsonify({"error": "Aucune image trouvée"}), 404

        img = Image.open(random.choice(all_imgs)).convert("RGB").resize((150, 150), Image.Resampling.LANCZOS)

        variants = [
            ("Original",           img),
            ("Flip horizontal",    TF.hflip(img)),
            ("Rotation +15°",      TF.rotate(img, 15)),
            ("Rotation −15°",      TF.rotate(img, -15)),
            ("Crop centré",        TF.resize(TF.center_crop(img, (120, 120)), (150, 150))),
            ("Mixte",              TF.hflip(TF.rotate(img, 10))),
        ]

        results = []
        for label, pil in variants:
            buf = BytesIO()
            pil.save(buf, format="JPEG", quality=85)
            results.append({
                "label": label,
                "image": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            })
        return jsonify(results)

    @app.route("/api/training-history", methods=["GET"])
    def training_history():
        import json as _json
        hist_path = os.path.join(BASE_DIR, "models", "training_history.json")
        if not os.path.exists(hist_path):
            return jsonify([])
        with open(hist_path, "r") as f:
            return jsonify(_json.load(f))

    @app.route("/api/model/status", methods=["GET"])
    def model_status():
        from backend.trainer import model_exists
        return jsonify({"trained": model_exists()})

    @app.route("/api/model/meta", methods=["GET"])
    def model_meta():
        import json as _json
        meta_path = os.path.join(BASE_DIR, "models", "training_meta.json")
        if not os.path.exists(meta_path):
            return jsonify(None)
        with open(meta_path, "r") as f:
            return jsonify(_json.load(f))

    @app.route("/api/confusion-matrix", methods=["GET"])
    def confusion_matrix_img():
        img_path = os.path.join(RESULTS_DIR, "cnn_confusion_matrix.png")
        if not os.path.exists(img_path):
            return jsonify({"error": "Pas encore générée"}), 404
        return send_file(img_path, mimetype="image/png")

    @app.route("/api/train", methods=["POST"])
    def train_start():
        from backend.trainer import start_training
        started = start_training()
        return jsonify({"started": started})

    @app.route("/api/train/status", methods=["GET"])
    def train_status():
        from backend.trainer import get_state
        return jsonify(get_state())

    @app.route("/api/dataset/upload", methods=["POST"])
    def dataset_upload():
        import zipfile, shutil, tempfile
        if "file" not in request.files:
            return jsonify({"error": "Fichier ZIP manquant"}), 400
        f = request.files["file"]
        if not f.filename.endswith(".zip"):
            return jsonify({"error": "Fichier ZIP requis (.zip)"}), 400

        REQUIRED_CLASSES = {"cardboard", "glass", "metal", "paper", "plastic", "trash"}
        MIN_IMAGES = 50
        VALID_EXT = {".jpg", ".jpeg", ".png"}

        with tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, "upload.zip")
            f.save(zip_path)
            try:
                with zipfile.ZipFile(zip_path, "r") as z:
                    z.extractall(tmp)
            except zipfile.BadZipFile:
                return jsonify({"error": "Fichier ZIP invalide ou corrompu"}), 400

            # Find the dataset root (may be nested one level)
            dataset_root = tmp
            entries = [e for e in os.listdir(tmp) if e != "upload.zip" and not e.startswith("__")]
            if len(entries) == 1 and os.path.isdir(os.path.join(tmp, entries[0])):
                candidate = os.path.join(tmp, entries[0])
                subdirs = [d for d in os.listdir(candidate) if os.path.isdir(os.path.join(candidate, d))]
                if any(d in REQUIRED_CLASSES for d in subdirs):
                    dataset_root = candidate

            # Validate class folders and image counts
            class_counts: dict[str, int] = {}
            for cls in REQUIRED_CLASSES:
                cls_path = os.path.join(dataset_root, cls)
                if not os.path.isdir(cls_path):
                    return jsonify({"error": f"Dossier manquant : '{cls}'. Structure attendue : un sous-dossier par classe."}), 400
                imgs = [ff for ff in os.listdir(cls_path) if os.path.splitext(ff)[1].lower() in VALID_EXT]
                if len(imgs) < MIN_IMAGES:
                    return jsonify({"error": f"Classe '{cls}' : {len(imgs)} images trouvées, minimum {MIN_IMAGES} requis."}), 400
                class_counts[cls] = len(imgs)

            # Replace data/clean with the new dataset
            if os.path.exists(DATA_CLEAN_DIR):
                shutil.rmtree(DATA_CLEAN_DIR)
            os.makedirs(DATA_CLEAN_DIR, exist_ok=True)
            for cls in REQUIRED_CLASSES:
                shutil.copytree(os.path.join(dataset_root, cls), os.path.join(DATA_CLEAN_DIR, cls))

        total = sum(class_counts.values())
        return jsonify({"success": True, "classes": class_counts, "total": total})

    @app.route("/api/shutdown", methods=["POST"])
    def shutdown():
        import threading, os
        def _stop():
            import time; time.sleep(0.3)
            os._exit(0)
        threading.Thread(target=_stop, daemon=True).start()
        return jsonify({"message": "Arrêt en cours…"})

    frontend_dist = os.path.join(BASE_DIR, "frontend", "dist")
    if os.path.exists(frontend_dist):
        @app.route("/", defaults={"path": ""})
        @app.route("/<path:path>")
        def serve_spa(path):
            full = os.path.join(frontend_dist, path)
            if path and os.path.exists(full):
                return send_from_directory(frontend_dist, path)
            return send_from_directory(frontend_dist, "index.html")

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000)
