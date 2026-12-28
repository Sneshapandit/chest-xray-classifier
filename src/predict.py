"""Classify one X-ray or a folder of X-rays and save the results to a CSV.

Example: python -m src.predict path/to/images --model both
"""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import BACKBONES, IMAGE_EXTENSIONS, OUTPUT_DIR, load_image


class LungClassifier:
    def __init__(self, model_key):
        config = BACKBONES[model_key]
        artifact_dir = config["artifact_dir"]
        extractor_path = artifact_dir / f"{model_key}_feature_extractor.keras"
        if not extractor_path.exists():
            raise FileNotFoundError(f"{extractor_path} not found. Train the model first with src.train.")

        self.name = config["name"]
        self.preprocess = config["preprocess"]
        self.extractor = tf.keras.models.load_model(extractor_path)
        self.classifier = tf.keras.models.load_model(artifact_dir / "classifier_model.keras")
        with open(artifact_dir / "pca_model.pkl", "rb") as file:
            self.pca = pickle.load(file)
        label_to_index = np.load(artifact_dir / "label_to_index.npy", allow_pickle=True).item()
        self.labels = {index: label for label, index in label_to_index.items()}

    def predict(self, source):
        """Return the predicted label and its probability for an image path or file object."""
        batch = self.preprocess(load_image(source)[np.newaxis])
        features = self.extractor.predict(batch, verbose=0)
        reduced = (features - self.pca["mean"]) @ self.pca["components"].T
        probabilities = self.classifier.predict(reduced, verbose=0)[0]
        index = int(np.argmax(probabilities))
        return self.labels[index], float(probabilities[index])


def collect_images(path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def main():
    parser = argparse.ArgumentParser(description="Classify chest X-ray images.")
    parser.add_argument("input", type=Path, help="image or folder of images")
    parser.add_argument("--model", choices=[*BACKBONES, "both"], default="both")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "predictions.csv")
    args = parser.parse_args()

    images = collect_images(args.input)
    if not images:
        raise SystemExit(f"No images found in {args.input}")

    rows = []
    for model_key in BACKBONES if args.model == "both" else [args.model]:
        classifier = LungClassifier(model_key)
        for path in images:
            try:
                label, confidence = classifier.predict(path)
                rows.append([classifier.name, path, label, f"{confidence:.4f}", ""])
                print(f"{classifier.name}: {path.name} -> {label} ({confidence:.1%})")
            except OSError as error:
                rows.append([classifier.name, path, "", "", error])
                print(f"{classifier.name}: {path.name} failed: {error}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "image", "prediction", "confidence", "error"])
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
