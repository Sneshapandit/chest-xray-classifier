# Chest X-Ray Lung Disease Classifier

Classifies chest X-rays as COVID-19, normal, pleural effusion, pneumonia or tuberculosis, using transfer learning with ResNet50 and DenseNet121.

This project builds on our paper [*Next-Generation Diagnosis: Using AI for Early Lung Disease Detection*](https://ges-coengg.org/wp-content/uploads/2025/04/Swayamprakash_126_papers-v2-1.pdf#page=224) (B. Mahale, A. Deshmukh, R. Dongare, S. Pandit and U. Rane), presented at the National Conference on Applications of Artificial Intelligence in Engineering, Nashik, in April 2025. It was published in the *Swayamprakash Journal of Research* special edition (ISSN 2249-9016), pages 208 to 212.

> **Research use only.** This is not a medical device and must not be used for diagnosis.

> **Newer version:** the results below come from one dataset, and scores like that can drop on X-rays from a new hospital. [TB X-ray Screening](https://github.com/Sneshapandit/tb-xray-screening) is a follow-up that focuses on tuberculosis and is tested on a hospital it had never seen.

## How it works

```text
X-ray -> CNN features -> PCA (100 components) -> Dense classifier -> Label and confidence
```

- **ResNet50:** trains a new head first, then fine-tunes the last 30 layers, with image augmentation.
- **DenseNet121:** used as a fixed feature extractor with ImageNet weights.
- **Evaluation:** 20% of images are held out for testing. A separate validation split controls early stopping. Known copies of an X-ray, and images from the same known patient, always stay in the same split.
- **Class imbalance:** handled with class weights.

## Results

Test results on 509 held-out images, from a dataset of 2,544:

| Model | Accuracy | Macro F1 |
|---|---|---|
| ResNet50 | 93.3% | 0.92 |
| DenseNet121 | 93.3% | 0.92 |

DenseNet121 was also tested on five different splits. Its **average accuracy was 91.6%**, ranging from 87.8% to 94.7%.

| ResNet50 | DenseNet121 |
|---|---|
| ![ResNet50 confusion matrix](docs/resnet_confusion_matrix.png) | ![DenseNet121 confusion matrix](docs/densenet_confusion_matrix.png) |

The paper reported 86.36% for ResNet50 and 89.64% for DenseNet121. Those figures aren't directly comparable, because this version uses a different dataset size, training code and split.

## Structure

```text
app.py                Streamlit app for single images
src/config.py         Classes, paths and model settings
src/train.py          Training, evaluation and confusion matrix
src/predict.py        Prediction for one image or a folder
src/cross_validate.py Five-split check of DenseNet121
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
python -m src.cross_validate
python -m src.predict path/to/images --model both --output outputs/predictions.csv
streamlit run app.py
```

Training prints a classification report and saves a confusion matrix to `outputs/`.

## Limitations

- The images come from different sources, so a model can learn differences between sources as well as signs of disease.
- The 696 pleural effusion files come from only 42 patients, and most are edited copies. Patient details are not available for the other classes.
- Results have not been checked on data from other hospitals.

## Tools

Python, TensorFlow/Keras, scikit-learn, Streamlit
