# Handwritten Digit-String OCR

Compare two ways to transcribe handwritten digit strings in cropped bank-check amount fields. The project implements a segmentation baseline and a CNN–BiLSTM sequence recognizer trained with Connectionist Temporal Classification (CTC).

**86.54% exact string match and 3.23% character error rate on 6,710 official ORAND-CAR test images.** The CRNN improved exact match by **69.58 percentage points** over the segmentation baseline. The paired 95% bootstrap interval was **68.45 to 70.72 points**.

[Research notebook](handwritten_digit_string_ocr.ipynb) · [Standalone Colab notebook](handwritten_digit_string_ocr_colab.ipynb) · [Technical report](REPORT.md) · [Aggregate benchmark data](benchmark-results.zip)

## Official test results

| Test set | Images | Segmentation exact | CRNN exact | Segmentation CER | CRNN CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAR-A | 3,784 | 19.32% | 85.60% | 43.08% | 3.64% |
| CAR-B | 2,926 | 13.91% | 87.76% | 46.52% | 2.79% |
| Pooled | 6,710 | 16.96% | **86.54%** | 44.76% | **3.23%** |

Exact match requires the entire digit string to be correct, including repeated digits and leading zeros. CER divides the total number of substitutions, insertions, and deletions by the number of reference digits.

The reported result uses a CPU checkpoint selected at epoch 11 from 12 completed CRNN epochs, with seed 41 and validation-selected beam decoding. This run uses the official test splits and 500 validation images reserved from the official training data. The technical report documents the split, generalization gap, and limits of the evaluation.

![Validation exact match rises to 85.4% at epoch 11 while validation CER declines](benchmark-validation.png)

## Approaches

| Model | How it reads a string |
| --- | --- |
| Segmentation + CNN | Adaptive thresholding and connected components propose digit crops. An MNIST-pretrained classifier adapts to weakly labeled ORAND crops. |
| CNN–BiLSTM + CTC | A CNN maps a variable-width image to features. A bidirectional LSTM and CTC jointly model the digit sequence. Greedy and beam decoding are compared on validation. |

## Run in Colab

1. Upload [the standalone notebook](handwritten_digit_string_ocr_colab.ipynb) in Colab and keep the hardware accelerator set to **None** for CPU.
2. Choose `smoke` for a short integration check or `benchmark` for a full run. Run the cells in order.
3. If the dataset server rejects the request from Colab, upload the original `ORAND-CAR-2014.tar.gz` through the **Files** sidebar and wait for the transfer. The notebook verifies the archive hash.
4. Download the result ZIP before ending the runtime. To continue after a runtime reset, download the `*-completed.pt` files as each stage finishes, or configure `OCR_RUN` to point to an available persistent directory.

## Run locally

Create and activate a Python 3.14 virtual environment, then install and launch the notebook.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m jupyterlab handwritten_digit_string_ocr.ipynb
```

Use the active environment's Python for installation and select its kernel in Jupyter. The notebook downloads ORAND-CAR and MNIST on first use. To provide the ORAND archive yourself, place it at `data/ORAND-CAR-2014.tar.gz`. Set `OCR_FAST=1` for smoke mode, `OCR_EPOCHS` to choose a training budget, and `OCR_RUN` to choose the output folder.

After training, transcribe a cropped image using the checkpoint and the decoder recorded in the run metadata.

```bash
python predict.py path/to/crop.png runs/benchmark/crnn.pt --decoder beam
```

## Data and citation

The repository contains code and aggregate benchmark results. Obtain ORAND-CAR-2014 from the publisher under CC BY-NC-ND 4.0 and cite Diem et al. (ICFHR 2014). The training images and model weights are excluded. [Official dataset and citation](https://www.orand.cl/icfhr2014-hdsr/)
