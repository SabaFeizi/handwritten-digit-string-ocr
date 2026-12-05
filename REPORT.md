# Evaluating Handwritten Digit-String OCR on ORAND-CAR

## Summary

A CNN–BiLSTM–CTC recognizer reached **86.54% exact string match** and **3.23% character error rate** across 6,710 official ORAND-CAR test images. The segmentation baseline reached **16.96% exact match** and **44.76% CER**. CTC provided the stronger portfolio result. Its training-to-validation gap suggests moderate fitting to the training data, while its held-out performance rules out the near-total underfitting observed in the two-epoch smoke run.

## Methods and protocol

The task is to transcribe a cropped courtesy amount field into a sequence of digits. The segmentation baseline applies adaptive thresholding and connected components, then classifies each proposed crop with a CNN pretrained on MNIST and adapted using weak labels. The end-to-end recognizer encodes horizontal image features with a CNN, models them with a bidirectional LSTM, and uses CTC to align the features with target strings. [Competition protocol](https://cvl.tuwien.ac.at/wp-content/uploads/2014/12/diem-icfhr14.pdf) · [CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf) · [CRNN](https://arxiv.org/abs/1507.05717)

| Data split | CAR-A | CAR-B | Total |
| --- | ---: | ---: | ---: |
| Training | 1,809 | 2,700 | 4,509 |
| Validation | 200 | 300 | 500 |
| Official test | 3,784 | 2,926 | 6,710 |

Validation was sampled from the official training partitions, stratified by digit-string length within each domain. Both models used the same evaluation examples. The CPU CRNN run completed 12 epochs, with a planned 35-epoch cosine schedule and a validation-selected checkpoint from epoch 11. On validation, greedy decoding scored 85.40% exact match and 3.13% CER, and beam decoding with width 8 scored 85.80% and 3.01%. Beam decoding was used for the official test.

## Generalization and fit

Both models were measured on a fixed 500-image sample of their training split, evaluated without augmentation, and on the 500-image validation split. The CRNN used beam decoding for both. The training sample measures in-sample fit, so its scores can exceed those on fresh data.

| Model | Split | Images | Exact match | CER |
| --- | --- | ---: | ---: | ---: |
| CNN–BiLSTM–CTC | Training probe | 500 | 92.60% | 1.69% |
| CNN–BiLSTM–CTC | Validation | 500 | 85.80% | 3.01% |
| CNN–BiLSTM–CTC | Official test | 6,710 | 86.54% | 3.23% |
| Segmentation + CNN | Training probe | 500 | 15.40% | 46.89% |
| Segmentation + CNN | Validation | 500 | 11.60% | 51.95% |
| Segmentation + CNN | Official test | 6,710 | 16.96% | 44.76% |

The CRNN's **6.80-point train–validation exact-match gap** and larger validation CER indicate some generalization loss. At epoch 12, training CTC loss decreased from 0.0922 to 0.0793 while greedy validation exact match fell from 85.40% to 81.00%. One such epoch suggests possible early overfitting or ordinary epoch-to-epoch variation. The available history cannot distinguish them. Validation checkpointing preserved the better epoch. Subsequent test results were close to validation, with 0.74 points higher exact match and 0.21 points higher CER.

![CPU training and validation curves through epoch 12](benchmark-validation.png)

The segmentation baseline performed poorly even on the training probe. On the official test, its crop count matched the reference length in 33.77% of CAR-A and 25.22% of CAR-B images. Because it emits one digit per crop, a wrong crop count makes exact match impossible for those inputs. These results point to a structural bottleneck and insufficient fit of the overall pipeline. They do not isolate the digit classifier's capacity.

## Held-out results and errors

The official test contained 33,506 reference digits. The CRNN made 1,081 edits (856 substitutions, 141 deletions, and 84 insertions). The baseline made 14,996 edits. CAR-A was more difficult for the CRNN by both exact match and CER, with 85.60% exact match and 3.64% CER versus 87.76% and 2.79% on CAR-B.

The pooled exact-match gain was 69.58 percentage points. The 95% paired bootstrap interval of 68.45 to 70.72 points describes resampling of the fixed test examples for these checkpoints. It does not include variability across model training seeds.

## Interpretation and next experiment

The benchmark supports publishing this project as a comparison of two digit recognition pipelines. A single seed and two subsets of the same benchmark limit claims about performance on unseen cheque scanners or unrelated document types. The model also received cropped amount fields, so the evaluation does not cover full-document localization or automatic acceptance of cheque amounts.

The next experiment should repeat the current CRNN across several seeds, retain checkpoints using validation, and report test metrics after settling the training configuration. A small residual CNN encoder is a useful controlled variant. Retain the recurrent layer, decoder, and split so any improvement can be attributed more clearly to the image encoder. [Residual network with RNN–CTC for handwritten digit strings](https://arxiv.org/abs/1710.03112)

The result archive contains metrics, split fingerprints, environment metadata, and the validation history. [Aggregate results and provenance](benchmark-results.zip)

