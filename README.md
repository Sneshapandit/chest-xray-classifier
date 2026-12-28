# Chest X-Ray Lung Disease Classifier

Classifies chest X-rays as COVID-19, normal, pleural effusion, pneumonia or tuberculosis, using transfer learning with ResNet50 and DenseNet121.

This is the code for the research paper *Next-Generation Diagnosis: Using AI for Early Lung Disease Detection*.

> **Research use only.** This is not a medical device and must not be used for diagnosis.

## How it works

```text
X-ray -> CNN features -> PCA (100 components) -> Dense classifier -> Label and confidence
```

- **ResNet50:** trains a new head first, then fine-tunes the last 30 layers, with image augmentation.
- **DenseNet121:** used as a fixed feature extractor with ImageNet weights.
- **Evaluation:** 20% of images are held out for testing. A separate validation split controls early stopping.
- **Class imbalance:** handled with class weights.

## Structure

```text
app.py                Streamlit app for single images
src/config.py         Classes, paths and model settings
src/train.py          Training, evaluation and confusion matrix
src/predict.py        Prediction for one image or a folder
dataset_labels.csv    File list for the covid19, normal, pneumonia and tuberculosis classes
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

Put the images in one folder per class. The images and trained models are not stored in this repository.

```text
data/raw/pre2kpro/
  covid19/  normal/  pleural_effusion/  pneumonia/  tuberculosis/
```

## Usage

```bash
python -m src.train --model both
python -m src.predict path/to/images --model both --output outputs/predictions.csv
streamlit run app.py
```

Training prints a classification report and saves a confusion matrix to `outputs/`.

## Limitations

- The images come from different sources, so a model can learn differences between sources as well as signs of disease.
- The split is by image, not by patient.
- Results have not been checked on data from other hospitals.

## Tools

Python, TensorFlow/Keras, scikit-learn, Streamlit
