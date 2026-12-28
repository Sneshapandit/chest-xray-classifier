"""Train a chest X-ray classifier: CNN features, PCA, then a small dense network.

Example: python -m src.train --model resnet
"""
import argparse
import hashlib
import logging
import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    BACKBONES, CLASSES, IMAGE_EXTENSIONS, IMAGE_SIZE, OUTPUT_DIR, RAW_DIR, SEED, load_image,
)

layers = tf.keras.layers


def source_id(path):
    """Identify the patient or original X-ray, so that copies of it stay in one split."""
    name = re.sub(r"_(preprocessed|\d+)$", "", path.stem)
    patient = re.match(r"(\d{8})_\d{3}_png", name)
    return patient.group(1) if patient else name


def load_dataset(data_dir):
    images, labels, groups = [], [], []
    seen = {}
    for index, class_name in enumerate(CLASSES):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise SystemExit(f"Missing class folder: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                images.append(load_image(path))
                labels.append(index)
                file_hash = hashlib.md5(path.read_bytes()).hexdigest()
                groups.append(seen.setdefault(file_hash, f"{class_name}/{source_id(path)}"))
            except OSError as error:
                logging.warning("Skipping %s: %s", path, error)
    if not images:
        raise SystemExit(f"No images found in {data_dir}")
    return np.array(images, dtype="float32"), np.array(labels), np.array(groups)


def split_by_source(labels, groups, folds):
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    return next(splitter.split(labels, labels, groups))


def class_weights(y):
    classes = np.unique(y)
    return dict(zip(classes.tolist(), compute_class_weight("balanced", classes=classes, y=y)))


def callbacks(patience):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
    ]


def fine_tune(base, preprocess, X_train, y_train, X_val, y_val, epochs):
    """Train a softmax head, then unfreeze the last 30 layers of the backbone."""
    x = layers.Dropout(0.3)(layers.GlobalAveragePooling2D()(base.output))
    model = tf.keras.Model(base.input, layers.Dense(len(CLASSES), activation="softmax")(x))

    generator = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=preprocess, rotation_range=12, width_shift_range=0.08,
        height_shift_range=0.08, zoom_range=0.12, horizontal_flip=True,
    )
    train_flow = generator.flow(X_train, y_train, batch_size=32, seed=SEED)
    validation = (preprocess(X_val.copy()), y_val)

    base.trainable = False
    stages = [(1e-3, epochs[0], 3), (1e-5, epochs[1], 4)]
    for stage, (learning_rate, stage_epochs, patience) in enumerate(stages):
        if stage == 1:
            base.trainable = True
            for layer in base.layers[:-30]:
                layer.trainable = False
        model.compile(tf.keras.optimizers.Adam(learning_rate), "sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_flow, epochs=stage_epochs, validation_data=validation,
                  class_weight=class_weights(y_train), callbacks=callbacks(patience))


def build_classifier(num_features):
    model = tf.keras.Sequential([
        layers.Input(shape=(num_features,)),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(len(CLASSES), activation="softmax"),
    ])
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def save_confusion_matrix(y_true, y_pred, name, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(confusion_matrix(y_true, y_pred, labels=range(len(CLASSES))), annot=True, fmt="d",
                cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"{name}: Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def train(model_key, images, labels, groups, weights="imagenet", tune_epochs=(8, 18), epochs=40):
    config = BACKBONES[model_key]
    preprocess = config["preprocess"]
    artifact_dir = config["artifact_dir"]
    artifact_dir.mkdir(parents=True, exist_ok=True)

    rest, test = split_by_source(labels, groups, folds=5)
    train_index, val_index = split_by_source(labels[rest], groups[rest], folds=10)
    train_index, val_index = rest[train_index], rest[val_index]
    X_train, y_train = images[train_index], labels[train_index]
    X_val, y_val = images[val_index], labels[val_index]
    X_test, y_test = images[test], labels[test]

    base = config["build"](weights=weights, include_top=False, input_shape=(*IMAGE_SIZE, 3))
    if config["fine_tune"]:
        fine_tune(base, preprocess, X_train, y_train, X_val, y_val, tune_epochs)

    extractor = tf.keras.Model(base.input, layers.GlobalAveragePooling2D()(base.output))
    features = {
        name: extractor.predict(preprocess(X.copy()))
        for name, X in (("train", X_train), ("val", X_val), ("test", X_test))
    }

    pca = PCA(n_components=min(100, len(X_train)), random_state=SEED).fit(features["train"])
    reduced = {name: pca.transform(values) for name, values in features.items()}

    classifier = build_classifier(pca.n_components_)
    classifier.fit(reduced["train"], y_train, epochs=epochs, batch_size=32,
                   validation_data=(reduced["val"], y_val),
                   class_weight=class_weights(y_train), callbacks=callbacks(6), verbose=2)

    extractor.save(artifact_dir / f"{model_key}_feature_extractor.keras")
    classifier.save(artifact_dir / "classifier_model.keras")
    np.save(artifact_dir / "label_to_index.npy", {name: i for i, name in enumerate(CLASSES)})
    with open(artifact_dir / "pca_model.pkl", "wb") as file:
        pickle.dump({"components": pca.components_, "explained_variance": pca.explained_variance_,
                     "mean": pca.mean_}, file)

    y_pred = np.argmax(classifier.predict(reduced["test"], verbose=0), axis=1)
    print(f"\n{config['name']} test accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
    save_confusion_matrix(y_test, y_pred, config["name"], OUTPUT_DIR / f"{model_key}_confusion_matrix.png")


def main():
    parser = argparse.ArgumentParser(description="Train a chest X-ray classifier.")
    parser.add_argument("--model", choices=[*BACKBONES, "both"], default="both")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    tf.keras.utils.set_random_seed(SEED)
    images, labels, groups = load_dataset(RAW_DIR)
    for model_key in BACKBONES if args.model == "both" else [args.model]:
        train(model_key, images, labels, groups)


if __name__ == "__main__":
    main()
