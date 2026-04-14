from pathlib import Path

import numpy as np
from flask import Flask, render_template, request
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
IMG_SIZE = (128, 128)
MAX_IMAGES_PER_CLASS = 700

DISPLAY_LABELS = {
    "wet_waste": "Wet Waste",
    "dry_waste": "Dry Waste",
    "e_waste": "E-Waste",
}

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not DATA_DIR.exists():
    raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")


app = Flask(__name__)


def extract_features_from_pil(image: Image.Image) -> np.ndarray:
    """Extract compact color+texture features for simple class matching."""
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32) / 255.0

    # Color stats (mean/std) and grayscale edge energy.
    means = arr.mean(axis=(0, 1))
    stds = arr.std(axis=(0, 1))

    gray = arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()

    # Coarse RGB histograms (8 bins per channel -> 24 dims).
    bins = 8
    hist_features = []
    for ch in range(3):
        hist, _ = np.histogram(arr[:, :, ch], bins=bins, range=(0.0, 1.0), density=True)
        hist_features.extend(hist.tolist())

    feat = np.array([
        means[0], means[1], means[2],
        stds[0], stds[1], stds[2],
        gx, gy,
        *hist_features,
    ], dtype=np.float32)
    return feat


def iter_class_images(class_dir: Path, limit: int):
    count = 0
    for p in class_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in VALID_EXT:
            yield p
            count += 1
            if count >= limit:
                break


def build_class_prototypes():
    class_names = [d.name for d in DATA_DIR.iterdir() if d.is_dir()]
    class_names.sort()

    prototypes = {}
    for cls in class_names:
        class_dir = DATA_DIR / cls
        feats = []
        for img_path in iter_class_images(class_dir, MAX_IMAGES_PER_CLASS):
            try:
                img = Image.open(img_path)
                feats.append(extract_features_from_pil(img))
            except Exception:
                continue

        if not feats:
            raise RuntimeError(f"No readable images found for class '{cls}'")

        stack = np.stack(feats, axis=0)
        prototypes[cls] = {
            "mean": stack.mean(axis=0),
            "std": stack.std(axis=0) + 1e-6,
        }

    return class_names, prototypes


CLASS_NAMES, PROTOTYPES = build_class_prototypes()


def predict_from_image(image: Image.Image):
    feat = extract_features_from_pil(image)

    distances = {}
    for cls in CLASS_NAMES:
        mu = PROTOTYPES[cls]["mean"]
        sigma = PROTOTYPES[cls]["std"]
        z = (feat - mu) / sigma
        distances[cls] = float(np.sqrt(np.mean(z ** 2)))

    # Convert distance to confidence-like score.
    # Smaller distance -> larger score.
    d_vals = np.array([distances[c] for c in CLASS_NAMES], dtype=np.float32)
    scaled = np.exp(-d_vals)
    probs = scaled / (scaled.sum() + 1e-8)

    best_idx = int(np.argmax(probs))
    best_cls = CLASS_NAMES[best_idx]

    result = {
        "label": DISPLAY_LABELS.get(best_cls, best_cls),
        "confidence": float(probs[best_idx]) * 100,
        "scores": [
            {
                "label": DISPLAY_LABELS.get(CLASS_NAMES[i], CLASS_NAMES[i]),
                "score": float(probs[i]) * 100,
            }
            for i in range(len(CLASS_NAMES))
        ],
    }
    result["scores"].sort(key=lambda x: x["score"], reverse=True)
    return result


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        if file is None or file.filename == "":
            error = "Please upload an image."
        else:
            try:
                image = Image.open(file).convert("RGB")
                result = predict_from_image(image)
            except Exception as exc:
                error = f"Prediction failed: {exc}"

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
