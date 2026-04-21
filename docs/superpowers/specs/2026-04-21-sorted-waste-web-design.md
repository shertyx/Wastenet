# Sorted Waste — Web Interface Design
Date: 2026-04-21

## Objectif

Transformer le pipeline ML de tri de déchets en une application web locale avec :
- Upload d'images ou sélection depuis les datasets existants
- Prédiction CNN (classe + confiance + recyclable/trash)
- Dashboard de statistiques et historique

## Architecture

### Stack
- **Backend:** Flask (Python) — port 5000
- **Frontend:** React + Vite + Tailwind CSS — port 5173 (dev), servi par Flask (prod)
- **Modèle:** WasteNet CNN (PyTorch) — 6 classes : cardboard, glass, metal, paper, plastic, trash

### Structure des fichiers

```
sorted-waste/
├── backend/
│   ├── app.py              # Flask app, routes
│   ├── model.py            # Chargement WasteNet, inférence
│   ├── sorter.py           # Logique recyclable/trash via EXIF poids/volume
│   └── history.json        # Persistance historique (fichier simple)
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── pages/
│   │   │   ├── Analyze.tsx
│   │   │   ├── Stats.tsx
│   │   │   └── History.tsx
│   │   └── components/
│   │       ├── ImageUploader.tsx
│   │       ├── DatasetBrowser.tsx
│   │       ├── PredictionCard.tsx
│   │       └── ConfusionMatrix.tsx
│   ├── package.json
│   └── vite.config.ts
├── pipeline/
│   ├── train.py            # ex split_and_train.py (bugs corrigés)
│   ├── evaluate.py         # ex evaluate_cnn.py (resize corrigé)
│   ├── clean_images.py     # inchangé
│   └── weight_generator.py # fusion des deux weightgenerator
├── data/
│   ├── clean/              # ex dataclean/
│   └── unclean/            # ex dataunclean/
├── models/
│   ├── wastenet.pth
│   └── class_to_idx.pth
├── results/
├── run_pipeline.py
└── requirements.txt
```

## API Flask

| Méthode | Route | Description |
|---------|-------|-------------|
| POST | `/api/predict` | Image → classe, confiance, recyclable/trash |
| GET | `/api/dataset-images` | Liste images dans data/clean et data/unclean |
| GET | `/api/stats` | Accuracy, distribution classes, confusion matrix |
| GET | `/api/history` | Historique des prédictions |
| DELETE | `/api/history` | Vider l'historique |

### Réponse `/api/predict`
```json
{
  "class": "plastic",
  "confidence": 0.94,
  "recyclable": true,
  "weight": 45.2,
  "volume": 320.0,
  "filename": "image.jpg"
}
```

## Pages Frontend

### Analyze
- Toggle : "Upload une image" / "Choisir depuis le dataset"
- Mode dataset : browser avec miniatures, filtrable par dossier (clean/unclean)
- Résultat : carte avec classe, badge confiance, badge Recyclable/Trash, poids et volume estimés

### Stats
- Accuracy globale (depuis evaluate_cnn)
- Camembert de distribution des classes prédites
- Matrice de confusion interactive

### History
- Tableau paginé : image thumbnail, classe, confiance, recyclable, date
- Bouton "Vider l'historique"

## Bugs corrigés dans le pipeline

1. `split_and_train.py` L75-78 : double instanciation dataset avec `transforms` (module) au lieu de `train_transform`/`val_transform`
2. `evaluate_cnn.py` L34 : IMG_HEIGHT/WIDTH = 150 → 128 (cohérence avec le modèle entraîné)
3. `split_and_train.py` L20 : `EPOCHS = 1` → 15 (avec early stopping patience=5)

## Lancement

```bash
# Terminal 1 — Backend
cd backend && python app.py

# Terminal 2 — Frontend (dev)
cd frontend && npm run dev
```
