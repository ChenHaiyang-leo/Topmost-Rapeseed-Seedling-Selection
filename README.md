# Organ-Aware Occlusion Reasoning for Topmost Rapeseed Seedling Selection in Robotic Feeding

This repository contains the analysis workbooks and Python code accompanying the study. The workbooks cover stacks of two to seven rapeseed seedlings. To explore the results, download the [Excel files](data/) and open the workbook for the relevant manuscript section.

## Data guide

| Workbook | Manuscript | Contents |
| --- | --- | --- |
| [01 Junction Detection](data/01_Junction_Detection.xlsx) | 3.1.1 · Fig. 11 | Ground-truth counts, true positives, false positives, false negatives, precision, recall and F1 by stack size. Use Sheet1. |
| [02 Junction Classification](data/02_Junction_Classification.xlsx) | 3.1.2 · Figs. 13–14 | Group-level precision, recall and F1 for occlusion crossovers and anatomical junctions, plus confusion matrix summaries. |
| [03 Local Occlusion Ordering](data/03_Local_Occlusion_Ordering.xlsx) | 3.1.3 · Fig. 16 | Local occlusion-ordering success rates for ten batches at each stack size. |
| [04 Topmost Seedling Extraction](data/04_Topmost_Seedling_Extraction.xlsx) | 3.1.4 · Figs. 18 and 21 | Topmost selection records, visible-mask IoU, threshold sensitivity and simulated brightness results. |
| [05 Computational Efficiency](data/05_Computational_Efficiency.xlsx) | 3.1.5 · Fig. 22 | Per-image processing times, times by pipeline stage and post-processing time by junction count. |
| [06 Comparative Performance](data/06_Comparative_Performance.xlsx) | 3.2 · Table 3 and Fig. 23 | Stack-size summaries for eight methods across four metrics. |

Stack size is the number of seedlings in one image. In the original spreadsheet labels, `株` counts seedlings, `堆叠` means stacked, `交叉点` denotes an occlusion crossover and `连接点` denotes an anatomical junction. Rates are percentages, intersection over union (IoU) ranges from 0 to 1, and processing times are in milliseconds per image.

## How to check the results

### Topmost extraction

Workbook 04 contains 200 images per stack size, for 1,200 images in total. Within each stack size, match the records in `Selection_Success` and `IoU_Distribution` by their order after the headers. The first image appears in row 3 of the former and row 2 of the latter. Keep the two sheets in the same order.

Count an image as an end-to-end success when the selected seedling matches the ground truth **and** its visible-mask IoU is at least 0.75. Divide the count by all images in the group. For example, 185 of 200 two-seedling images meet both conditions, giving 92.5%.

### Method comparison

In workbook 06, columns B–I identify the eight methods. Each block lists stack sizes from two to seven in ascending order.

| Fig. 23 panel | Metric | Excel range |
| --- | --- | --- |
| (a) | Topmost selection success (%) | B2:I7 |
| (b) | Mean IoU | B10:I15 |
| (c) | End-to-end success (%) | B18:I23 |
| (d) | Total processing time (ms) | B26:I31 |

For Table 3, take the arithmetic mean of all six rows in each block for stacks of 2–7 seedlings and the first three rows for stacks of 2–4. For example, `=AVERAGE(I18:I23)` gives 46.92% for the proposed method when displayed to two decimal places.

Workbook 06 reports IoU to two decimal places and time to whole milliseconds per stack size. Averaging these rounded values can give slightly different results from averaging the individual records in workbooks 04 and 05. Workbook 06 provides aggregate comparisons only.

## Run the synthetic demo

From the repository root, run the following commands in a Python environment.

```bash
python -m pip install -r requirements.txt
python main.py --demo
python main.py --help
```

The demo generates a synthetic example. The Excel workbooks contain evaluation results. To run inference on experimental images, supply the inputs described by `python main.py --help`. The current release excludes the original image, annotation and mask archives and trained model weights.
