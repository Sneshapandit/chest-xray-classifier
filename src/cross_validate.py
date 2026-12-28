"""Check the DenseNet121 classifier on five different train and test splits.

Example: python -m src.cross_validate
"""
import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold

from src.config import BACKBONES, CLASSES, IMAGE_SIZE, RAW_DIR, SEED
from src.train import build_classifier, callbacks, class_weights, load_dataset, split_by_source


def main():
    config = BACKBONES["densenet"]
    images, labels, groups = load_dataset(RAW_DIR)
    extractor = config["build"](
        weights="imagenet", include_top=False, pooling="avg", input_shape=(*IMAGE_SIZE, 3)
    )
    features = extractor.predict(config["preprocess"](images))

    predictions = np.zeros_like(labels)
    scores = []
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for rest, test in folds.split(labels, labels, groups):
        tf.keras.utils.set_random_seed(SEED)
        train_index, val_index = split_by_source(labels[rest], groups[rest], folds=10)
        train_index, val_index = rest[train_index], rest[val_index]

        pca = PCA(n_components=100, random_state=SEED).fit(features[train_index])
        classifier = build_classifier(100)
        classifier.fit(
            pca.transform(features[train_index]), labels[train_index], epochs=40, batch_size=32,
            validation_data=(pca.transform(features[val_index]), labels[val_index]),
            class_weight=class_weights(labels[train_index]), callbacks=callbacks(6), verbose=0,
        )
        predictions[test] = classifier.predict(pca.transform(features[test]), verbose=0).argmax(axis=1)
        scores.append(np.mean(predictions[test] == labels[test]))
        print(f"Fold {len(scores)}: {scores[-1]:.1%}")

    print(f"\nMean accuracy: {np.mean(scores):.1%} (from {min(scores):.1%} to {max(scores):.1%})")
    print(classification_report(labels, predictions, target_names=CLASSES))


if __name__ == "__main__":
    main()
