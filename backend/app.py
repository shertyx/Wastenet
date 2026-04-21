import os
from io import BytesIO
from flask import Flask, request, jsonify, send_file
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
                "weight": 45.0,
                "volume": 320.0,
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
            return jsonify({"error": "Lance d'abord pipeline/evaluate.py"}), 404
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

    @app.route("/api/model/status", methods=["GET"])
    def model_status():
        from backend.trainer import model_exists
        return jsonify({"trained": model_exists()})

    @app.route("/api/train", methods=["POST"])
    def train_start():
        from backend.trainer import start_training
        started = start_training()
        return jsonify({"started": started})

    @app.route("/api/train/status", methods=["GET"])
    def train_status():
        from backend.trainer import get_state
        return jsonify(get_state())

    @app.route("/api/shutdown", methods=["POST"])
    def shutdown():
        import threading, os
        def _stop():
            import time; time.sleep(0.3)
            os._exit(0)
        threading.Thread(target=_stop, daemon=True).start()
        return jsonify({"message": "Arrêt en cours…"})

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000)
