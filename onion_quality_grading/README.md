# Onion Quality Grading — INT395

A supervised image-classification prototype for three visual categories:
- `Acceptable`
- `Damaged`
- `Sprouted`

It trains and compares two approaches (a small CNN baseline and MobileNetV2 transfer learning), evaluates them on a held-out test set, saves confusion matrices and misclassified-image galleries, and provides a Streamlit upload demo.

## 1. Dataset: what is and is not provided

This starter project does **not** include onion photographs and does not claim that a specific public dataset with these exact three labels has been verified. You must source or collect and label images yourself.

### Suggested dataset collection plan
1. Collect images from multiple onions, batches, locations, lighting conditions, and phone cameras where possible.
2. Use one clear primary label per image:
   - **Acceptable:** visually sound, no obvious damage, and no visible sprout.
   - **Damaged:** visible physical damage, severe bruising, or rot. If it is also sprouted, choose a consistent priority rule and document it.
   - **Sprouted:** visible shoot/sprout emerging from the onion, with no severe damage under your chosen labeling rule.
3. Ask a second person to review labels; record disagreements and resolve them before training.
4. Aim for hundreds of varied images per class if feasible. This is a practical target, not a guarantee of accuracy. Start with at least 50–100 per class only for a pipeline smoke test, not a strong final evaluation.
5. Avoid many near-identical images of the same onion. If several photos show the same physical onion, keep them in the same split to prevent data leakage.
6. Make sure you have permission to use any images you download, and keep a note of each dataset/source URL and its license.

### Dataset folder layout
Put images into:
```
data/raw/
  Acceptable/
  Damaged/
  Sprouted/
```
JPG, JPEG, PNG, BMP, WEBP, and AVIF are supported. Remove any placeholder text files after adding images.

## 2. Install on Windows (VS Code)

Install Python 3.11 (recommended for compatibility with the TensorFlow range in `requirements.txt`) and VS Code. Open this project folder in VS Code.

In the VS Code terminal (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt terminal and run:
```bat
.venv\Scripts\activate.bat
```

## 3. Split the labeled dataset

After images have been added:
```powershell
python split_dataset.py
```
This deduplicates exact byte-identical files by SHA-256 hash, normalizes images to EXIF-oriented RGB JPEGs, and creates a seeded ~70% train / 15% validation / 15% test split in `data/split/` (guaranteeing at least 1 validation and 1 test image per class when `n >= 3`). If you add or change images, rerun the split script (pass `--force` / `-y` to overwrite without prompting).

**Important:** the simple splitter is file-based and cannot identify the same physical onion across multiple photos. Group images by onion before splitting if duplicates/near-duplicates exist.

## 4. Train and evaluate both models

```powershell
python train_and_evaluate.py
```

By default, each model trains for up to 8 epochs; early stopping can finish sooner. You can change this in PowerShell for a run:
```powershell
$env:EPOCHS=15
python train_and_evaluate.py
```
Training MobileNetV2 may download pretrained ImageNet weights on the first run, so internet access is needed then. If that fails, retry with internet or modify the code to use `weights=None` (but this changes the experiment substantially).

Outputs:
- `models/small_cnn.keras`, `models/mobilenetv2.keras`
- `models/class_names.json`
- `outputs/model_comparison.json`
- per-model classification report JSON
- per-model confusion matrix PNG
- training curves and misclassified-image gallery

Report test accuracy, per-class precision/recall/F1, macro-F1, class counts, and limitations. Do not make up scores. The comparison ranks by macro-F1 but inspect per-class recall and the error gallery before selecting a model. Keep the test set untouched until final evaluation.

## 5. Run the Streamlit web app

After at least one model is trained:
```powershell
streamlit run app.py
```
Open the local URL printed in the terminal, usually `http://localhost:8501`. You can upload an onion image (JPG/PNG/WEBP/BMP/AVIF) or pick a held-out test sample, compare predictions between models, and inspect the evaluation plots and dataset split summary generated in `outputs/`.

## 6. Suggested report structure

1. Problem statement and motivation
2. Dataset sources, license, collection process, class definitions and image counts
3. Preprocessing and augmentation
4. Model 1: small CNN baseline
5. Model 2: MobileNetV2 transfer learning
6. Experimental setup and split strategy
7. Results table using actual generated metrics
8. Confusion matrix and misclassification analysis
9. Streamlit demo screenshots
10. Limitations, ethics, and future improvements

## 7. Limitations to state honestly

- The three labels describe visible appearance, not internal quality, chemical safety, or shelf life.
- A photo model may learn background/lighting cues rather than onion defects if the dataset is poorly collected.
- Softmax confidence is not calibrated certainty.
- Real procurement grading should be validated on new images and with domain experts before operational use.
- Results from a small or biased dataset do not establish performance across all onion varieties, markets, or cameras.
