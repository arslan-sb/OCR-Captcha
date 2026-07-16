# OCR-Captcha

OCR-Captcha is an experimental OCR project for solving image CAPTCHAs using deep learning (PyTorch + CTC) and baseline OCR (Tesseract).

## Dataset

This project uses a custom dataset prepared/collected by the author:

- **Kaggle**: https://www.kaggle.com/datasets/arslanchaudhary/1240-recaptcha-dataset

## Repository Structure

- `/home/runner/work/OCR-Captcha/OCR-Captcha/captcha-recognition-pytorch/`
  - Main PyTorch training/inference code (`train.py`, `model.py`, `dataset.py`, `engine.py`, `config.py`)
  - Extra training script variants (`train2.py`, `train3.py`)
  - Saved model artifact (`ocr_model.pth`)
- `/home/runner/work/OCR-Captcha/OCR-Captcha/OCR.py`
  - Basic Tesseract-based OCR pipeline
- `/home/runner/work/OCR-Captcha/OCR-Captcha/resize.py` and `/home/runner/work/OCR-Captcha/OCR-Captcha/resizeall.py`
  - Image resizing utilities
- `/home/runner/work/OCR-Captcha/OCR-Captcha/MobileNet Fine-tuning/`
  - Older experiments and notebooks

## Environment Setup

Create and activate a Python virtual environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision albumentations scikit-learn numpy pillow tqdm opencv-python pytesseract
```

> If you want to use `OCR.py`, install the Tesseract binary in your system and verify the `pytesseract` command path.

## Data Preparation

1. Download the dataset from Kaggle.
2. Extract images to a local directory.
3. Update dataset paths in:
   - `/home/runner/work/OCR-Captcha/OCR-Captcha/captcha-recognition-pytorch/config.py` (`DATA_DIR`)
   - Any script that currently has hard-coded local paths.
4. Ensure file naming matches expected labels (the code reads CAPTCHA text from filename).

## Training (PyTorch)

From the repository root:

```bash
cd /home/runner/work/OCR-Captcha/OCR-Captcha/captcha-recognition-pytorch
python train.py
```

Notes:
- `train.py` expects image files from `config.DATA_DIR`.
- Character labels are encoded from filenames.
- The model uses CTC loss for sequence prediction.

## Inference / OCR

### Baseline Tesseract OCR

```bash
python /home/runner/work/OCR-Captcha/OCR-Captcha/OCR.py
```

Before running, set:
- `image_folder`
- `pytesseract.pytesseract.tesseract_cmd`

### PyTorch Model-Based OCR

Use or adapt scripts in `/home/runner/work/OCR-Captcha/OCR-Captcha/captcha-recognition-pytorch/` (for example `train.py` + saved checkpoints in that folder).

## Important Notes

- Several scripts contain machine-specific absolute paths from the original development environment.
- Update those paths before running locally.
- There is currently no centralized `requirements.txt`; dependency installation is shown above.

## License

No explicit license file is currently provided in this repository.