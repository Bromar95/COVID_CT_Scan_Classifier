"""
ct_engine.py
Loads the block-split MobileNetV3-Large model and, for one CT slice, returns the predicted class,
temperature-scaled probabilities and a Grad-CAM heatmap overlay.
"""
import base64
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

torch.set_num_threads(1)

BASE_DIR    = Path(__file__).resolve().parent
MODEL_PATH  = BASE_DIR / "outputs" / "checkpoints" / "mobilenet_v3_large_block.pth"
TEMPERATURE = 1.30     # fitted on the block-split validation set in the notebook
UNSURE_BELOW = 0.80    # flag predictions under 80% confidence as uncertain

CLASS_INFO = {
    "nCT":  ("Normal", "The lungs are visible and show no changes typical of COVID-19."),
    "pCT":  ("COVID-19 positive", "The lungs show changes typical of COVID-19 pneumonia."),
    "NiCT": ("Non-informative", "The slice does not show enough of the lungs to judge. "
                                "Try a slice through the middle of the chest."),
}

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
DISPLAY_CROP = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


class Classifier(nn.Module):
    """Same head as in the notebook: 960 -> 1,280 (ReLU, dropout) -> 3."""
    def __init__(self, input_size=960, hidden_size=1280, output_size=3, drop_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(p=drop_p),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        return self.net(x)


def load_model(path=MODEL_PATH):
    ckpt = torch.load(path, map_location="cpu")
    model = models.mobilenet_v3_large(weights=None)
    model.classifier = Classifier(output_size=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]


MODEL, CLASSES = load_model()


def _jet(x):
    """Blue (low) to red (high) colors for values between 0 and 1."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def _to_base64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze(image):
    """Classify one CT slice (a PIL image) and build its Grad-CAM overlay."""
    image = image.convert("RGB")
    x = PREPROCESS(image).unsqueeze(0)

    store = {}
    def save_activation(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))
    handle = MODEL.features[-1].register_forward_hook(save_activation)
    try:
        with torch.enable_grad():
            scores = MODEL(x)
            cls = scores.argmax(1).item()
            MODEL.zero_grad(set_to_none=True)
            scores[0, cls].backward()
    finally:
        handle.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = ((cam - cam.min()) / (cam.max() - cam.min() + 1e-8)).detach().numpy()

    probs = torch.softmax(scores.detach() / TEMPERATURE, dim=1)[0].numpy()

    shown = DISPLAY_CROP(image)
    base = np.asarray(shown, dtype=np.float32) / 255
    overlay = Image.fromarray((np.clip(0.55 * base + 0.45 * _jet(cam), 0, 1) * 255).astype(np.uint8))

    code = CLASSES[cls]
    label, description = CLASS_INFO[code]
    ranked = sorted(zip(CLASSES, probs), key=lambda t: -t[1])
    return {
        "code": code,
        "label": label,
        "description": description,
        "confidence": float(probs[cls]),
        "unsure": bool(probs[cls] < UNSURE_BELOW),
        "probabilities": [{"code": c, "label": CLASS_INFO[c][0], "p": float(p)} for c, p in ranked],
        "image": _to_base64(shown),
        "heatmap": _to_base64(overlay),
    }
