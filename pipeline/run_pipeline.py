import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

scripts = [
    os.path.join(BASE_DIR, "pipeline", "clean_images.py"),
    os.path.join(BASE_DIR, "pipeline", "weight_generator.py"),
    os.path.join(BASE_DIR, "pipeline", "train.py"),
    os.path.join(BASE_DIR, "pipeline", "evaluate.py"),
]

for script in scripts:
    name = os.path.basename(script)
    print(f"\n=== Lancement : {name} ===\n")
    if not os.path.exists(script):
        print(f"Fichier introuvable : {script}")
        continue
    result = subprocess.run([sys.executable, script], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("--- ERREURS ---")
        print(result.stderr)
    print("=" * 40)
