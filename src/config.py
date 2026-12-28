from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "pre2kpro"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

CLASSES = ["covid19", "normal", "pleural_effusion", "pneumonia", "tuberculosis"]
IMAGE_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42

BACKBONES = {
    "resnet": {
        "name": "ResNet50",
        "build": tf.keras.applications.ResNet50,
        "preprocess": tf.keras.applications.resnet50.preprocess_input,
        "artifact_dir": PROCESSED_DIR,
        "fine_tune": True,
    },
    "densenet": {
        "name": "DenseNet121",
        "build": tf.keras.applications.DenseNet121,
        "preprocess": tf.keras.applications.densenet.preprocess_input,
        "artifact_dir": PROCESSED_DIR / "densenet",
        "fine_tune": False,
    },
}


def load_image(source):
    image = tf.keras.utils.load_img(source, target_size=IMAGE_SIZE, color_mode="rgb")
    return tf.keras.utils.img_to_array(image)
