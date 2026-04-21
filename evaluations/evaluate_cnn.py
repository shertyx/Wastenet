import os
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F

# === Modèle WasteNet ===
class WasteNet(nn.Module):
    def __init__(self, num_classes):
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

# === Config ===
RESULTS_DIR = "results"
VAL_DIR = os.path.join(RESULTS_DIR, "data/val")
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Data ===
transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor()
])
val_set = datasets.ImageFolder(VAL_DIR, transform=transform)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
class_names = val_set.classes

# === Modèle ===
model = WasteNet(num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, "wastenet.pth")))
model.eval()

# === Prédiction ===
y_true, y_pred = [], []
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        preds = torch.argmax(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# === Sauvegarde du rapport texte ===
report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
report_path = os.path.join(RESULTS_DIR, "cnn_evaluation.txt")
with open(report_path, "w") as f:
    f.write(report)

# === Matrice de confusion ===
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Matrice de confusion - CNN")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "cnn_confusion_matrix.png"))
plt.close()

print("Evaluation terminée. Fichiers générés :")
print(f"- Rapport texte : {report_path}")
print(f"- Image : cnn_confusion_matrix.png")
