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
        self.class_to_idx: dict = torch.load(
            os.path.join(MODELS_DIR, "class_to_idx.pth"), map_location="cpu", weights_only=True
        )
        self.idx_to_class: dict = {v: k for k, v in self.class_to_idx.items()}
        self.model = WasteNet(num_classes=len(self.class_to_idx)).to(self.device)
        self.model.load_state_dict(
            torch.load(os.path.join(MODELS_DIR, "wastenet.pth"), map_location=self.device, weights_only=True)
        )
        self.model.eval()

    def predict(self, image: Image.Image) -> dict:
        x = _transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(probs.argmax().item())
        return {
            "class": self.idx_to_class[pred_idx],
            "confidence": round(float(probs[pred_idx].item()), 4),
            "all_probs": {self.idx_to_class[i]: round(float(p.item()), 4) for i, p in enumerate(probs)},
        }


_classifier: "Classifier | None" = None


def get_classifier() -> Classifier:
    global _classifier
    if _classifier is None:
        _classifier = Classifier()
    return _classifier
