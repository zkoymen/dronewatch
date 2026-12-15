# dronewatch

Small-object maritime detection from UAV imagery, evaluated under a leakage-aware protocol.

## Overview

A controlled comparison of pretrained object detectors and a classical baseline on **SeaDronesSee
Object Detection v2**, a maritime search-and-rescue dataset of UAV footage over open water. The
objects are small: in a whole frame scaled to 640 pixels the median object is about 8 pixels across.

| Arm | Model | Family | Input |
| --- | --- | --- | --- |
| A | YOLO26n | CNN, one-stage, anchor-free | native-resolution 640-pixel tiles |
| B | YOLO26n | CNN, one-stage, anchor-free | whole frames at 640 |
| C | RF-DETR-Small | Transformer, DETR-family set prediction | whole frames at 640 |
| D | contrast proposals + HOG/colour/shape features, random forest and linear SVM | Classical | frames at 1280 |

The neural arms are fine-tuned from published pretrained weights. Nothing is trained from scratch.

## Evaluation protocol

The official validation split is not drawn from separate flights. Measured from the shipped
annotations, every one of the 1,288 validation images that carries a source-video field comes from a
video that also appears in training, and for 31 of the 32 shared videos the validation frames lie
strictly after the training frames in the same recording, separated by exactly 15 frames (half a
second at 30 fps). The remaining 259 validation images are stills with no video field.

Two protocols are therefore reported:

- **grouped**: a committed split in which no source video and no still session appears in more than
  one part. This is the estimate for an unseen flight.
- **official**: the organisers' validation split, comparable with published numbers.

Splits are committed as CSV files of file names, so every number traces to an exact set of images.
Every score below comes from one evaluator, `src/coco_eval.py`, in native image coordinates.

## Results

Grouped test split: 2,060 images, 7,913 ground-truth boxes.

| Arm | Trained on | Read as | AP | AP50 | AP75 |
| --- | --- | --- | --- | --- | --- |
| **A** | tiles | tiles | **0.2714** | **0.5710** | **0.2284** |
| A | tiles | whole frames | 0.0876 | 0.1980 | 0.0676 |
| **B** | whole frames | whole frames | 0.1660 | 0.3548 | 0.1297 |
| B | whole frames | tiles | 0.1187 | 0.2642 | 0.0919 |
| C | whole frames | whole frames | 0.0110 | 0.0164 | 0.0125 |
| D | random forest | — | 0.0418 | 0.1152 | 0.0184 |
| D | linear SVM | — | 0.0267 | 0.0745 | 0.0122 |

Per-class AP for the two YOLO arms:

| Arm | swimmer | boat | jetski | life-saving appliance | buoy |
| --- | --- | --- | --- | --- | --- |
| A tiles | 0.302 | 0.391 | 0.290 | 0.000 | 0.375 |
| B frames | 0.176 | 0.426 | 0.103 | 0.000 | 0.126 |
| test instances | 3,823 | 3,171 | 344 | 65 | 510 |

### Tiling helps when training and inference agree

The 2x2 over training and inference geometry is not symmetric. Training on native tiles and reading
tiles is the best configuration. Reading the tile-trained model on whole frames loses 68% of its
AP, while the whole-frame model loses 28% when read on tiles: a model trained only at native scale is
the more brittle one when the scale changes.

### Tile geometry sweep (arm A, inference only)

| Tile | Network input | AP |
| --- | --- | --- |
| 512 | 512 | 0.2781 |
| 512 | 640 | **0.2969** |
| 640 | 640 (trained) | 0.2714 |
| 896 | 640 | 0.2417 |
| 896 | 896 | 0.2838 |

Enlarging objects at inference helps (512-pixel tiles upsampled to 640) and shrinking them hurts
(896 downsampled to 640). The trained 640 geometry is not the best reading of its own checkpoint.

### The official split overstates performance

| Arm | Grouped test | Official validation | Difference |
| --- | --- | --- | --- |
| A | 0.2714 | 0.5063 | +87% |
| B | 0.1660 | 0.3555 | +114% |

The same checkpoints score roughly twice as high on frames from flights they were trained on. Numbers
reported on the official split describe near-duplicate frames, not a new flight.

### Arm C: a defect in its training data

Arm C was trained on the 1280-pixel copy of the frames with box coordinates left in native pixels.
For frames larger than 1280 pixels, which are 90% of the test split, every training box was three
times too large and clipped at the image border; frames already at or below 1280 pixels were labelled
correctly. Split along that line, the test reading is unambiguous:

| Frames | Images | AP (C) | AP (B, same frames) |
| --- | --- | --- | --- |
| native size up to 1280 px, labels correct | 209 | 0.2430 | 0.5334 |
| native size above 1280 px, labels wrong | 1,851 | 0.0000 | 0.1537 |

The headline 0.0110 is therefore a property of the training data, not of the architecture. Where its
labels were correct, the transformer learned; on those same frames it still trails the CNN. The YOLO
arms were unaffected, because their label files are normalised by image size.

### Arm D: the classical baseline

A sliding-window classifier emits a box the size of its window, so it cannot report how large an
object is, and on objects spanning 17 to 245 pixels its boxes almost never reach IoU 0.5 (AP 0.0000).
Arm D replaces the window with classical region proposals: regions that differ strongly from a
smoothed estimate of the surrounding water, at fixed and per-frame thresholds. The proposals recover
70% of the test objects at IoU 0.5, which is the ceiling on the baseline's recall, and the random
forest reaches AP 0.0418 on top of them.

## Repository layout

```
src/            source code
configs/        one JSON file per training run: the arms and the ablations
notebooks/      Colab entry points: smoke test, tile build, training, evaluation
splits/         committed split files (CSV of file names) and split metadata
```

## Reproducing

```bash
# the committed splits, with a check that no group key crosses a split boundary
python src/make_splits.py --dataset /path/to/seadronessee-odv2 --out splits

# the tiled export arm A trains on
python src/tile_dataset.py build --dataset /path/to/seadronessee-odv2 --out prepared_tiled

# one run per config file; the starting checkpoint is named, never guessed
python src/train.py --config configs/arm_a_yolo26_tiled.json

# score a checkpoint in either inference mode
python src/predict.py --model yolo26 --weights runs/arm_a_yolo26_tiled/train/weights/best.pt \
    --prepared prepared_tiled --dataset /path/to/seadronessee-odv2 --split test \
    --gt prepared/coco/test.json --inference tiled --out runs/arm_a_eval --evaluate

# the classical baseline
python src/classical_proposals.py --frames /path/to/seadronessee-odv2 \
    --annotations /path/to/seadronessee-odv2/annotations/instances_train.json \
    --train-list splits/grouped_train.csv --gt prepared/coco/test.json --out runs/arm_d
```

`notebooks/04_evaluate.ipynb` runs every reading above in one pass on a Colab GPU runtime.
Training refuses to start unless the export records the same split fingerprint as the files in
`splits/`, so a dataset exported from an older split cannot be used by accident.

## Limitations

- One training seed per arm.
- Arm A takes more optimiser steps per epoch than arm B (29,326 tiles against 5,668 frames), so at an
  equal epoch count it has seen more updates.
- `life_saving_appliances` has 65 test instances and scores 0.000 for every arm.
- Arm C would need retraining on correctly scaled labels before it says anything about transformers.

## Dataset

SeaDronesSee Object Detection v2, University of Tübingen. If you use this dataset, cite:

```
@inproceedings{varga2022seadronessee,
  title={SeaDronesSee: A maritime benchmark for detecting humans in open water},
  author={Varga, Leon Amadeus and Kiefer, Benjamin and Messmer, Martin and Zell, Andreas},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={2260--2270},
  year={2022}
}
```
