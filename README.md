# Dynamic Surface Defect Localization Pipeline

Research code for two surface-defect localization studies. The pipeline combines a physics-based saliency engine, high-resolution tiling, temporal feature fusion, and uncertainty-guided training.

## Studies

| Paper | Components | Main evaluation | Training Weights|
| --- | --- | --- | --- |
| Paper 1-Calibrated physics-based saliency and defect-size-aware tiling for high-resolution defect localization on moving lines | Dynamic Illumination- and Blur-Invariant Saliency Engine (DIBI-SE) and theorem-based tiling, evaluated with defect-size-aware overlap | GC10-DET and board-disjoint, full-resolution PKU-Market-PCB |In preperation|
| Paper 2-Uncertainty-propagating recurrent feature fusion for surface defect detection in degraded image sequences | Temporal recurrent feature fusion and Uncertainty-Guided Aleatoric Loss (UG-AL) | NEU-DET ablations, with dynamic and occlusion evaluations across NEU-DET, GC10-DET, and PKU-PCB | https://doi.org/10.5281/zenodo.25079493|

Paper 1's final measurements support high-resolution localization and the defect-size coverage guarantee. The measured gain is associated with the defect-size term; dropping the motion term did not measurably change results within the tested speed range. They do not support a real-time claim: the recorded full-resolution PKU run was about 0.31 frames per second on an RTX 4070 Laptop GPU. See the manuscript for the complete results and limitations.

## Repository contents

| File | Purpose |
| --- | --- |
| `phd_core.py` | Shared detector, saliency, tiling, temporal fusion, training, evaluation, and figure generation |
| `full_phd_pipeline_neu.py` | NEU-DET data reader and experiment entry point |
| `full_phd_pipeline_gc10.py` | GC10-DET data reader and experiment entry point |
| `full_phd_pipeline_pku.py` | PKU-Market-PCB reader for the original or VOC-cropped layouts |
| `full_phd_pipeline_pku_full.py` | Full-resolution PKU reader with board-disjoint splits, used for Paper 1 |
| `run_ablations.py` | Paper 1 and Paper 2 ablation-study runner and summary generator |
| `i1_study.py` | Training-free measurements of the saliency engine against standard methods |
| `verify_propositions.py` | Numerical checks of the mathematical propositions |
| `requirements.txt` | Python packages used by the scripts |

The source archive does not include datasets, trained model checkpoints, run outputs, result spreadsheets, or thesis proposal documents. Dataset access and use remain subject to each dataset's terms. Checkpoints are created under `runs/` during training; evaluation-only commands require the matching checkpoint files.

## Environment setup

Use Python 3.10 or newer. Install a matching PyTorch and Torchvision pair for your operating system and CPU/GPU setup, then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

`opencv-contrib-python` is used because `i1_study.py` calls OpenCV's saliency module. Do not install `opencv-python` alongside it in the same environment. The first training run may download the selected ImageNet-pretrained ResNet weights; use `--no-pretrained` only when intentionally training without those weights.

## Dataset layouts

The datasets are not included. Pass their local directory with `--root`; the scripts search recursively within it for the expected images and annotations.

### NEU-DET

The reader accepts either the original layout:

```text
NEU-DET/
├── IMAGES/*.jpg
└── ANNOTATIONS/*.xml
```

or the common split layout with `train/images`, `train/annotations`, and corresponding validation/test folders.

### GC10-DET

```text
GC10-DET/
├── 1/ ... 10/       # image folders by class
└── label/           # XML annotations (some copies use the name lable)
```

The script prints the class counts it parses. Review those counts before starting a run.

### Full-resolution PKU-Market-PCB (Paper 1)

```text
PKU-PCB-full/
├── images/*.jpg
├── annotations/*.xml
└── ImageSets/
    ├── train_board.txt
    └── val_board.txt
```

The corrected split is board-disjoint: boards 01 and 04–08 are used for training, board 09 for validation, and boards 10–12 for test. `full_phd_pipeline_pku_full.py` expects these board-list files.

### PKU-Market-PCB crops

`full_phd_pipeline_pku.py` also accepts the VOC crop layout:

```text
VOC_PCB/
├── JPEGImages/*.jpg
├── Annotations/*.xml
└── ImageSets/Main/{train,val,test}.txt
```

The crop data are not interchangeable with the full-resolution board data. Use `full_phd_pipeline_pku_full.py` for Paper 1.

The compatibility reader also accepts the original full-resolution `PCB_DATASET` layout (`images/<class>/*.jpg` and `Annotations/<class>/*.xml`). For the final Paper 1 experiments, use the corrected `PKU-PCB-full` release and its board-disjoint split instead.

## Running the code

Run the proposition checks and the synthetic saliency study from this directory:

```bash
python verify_propositions.py
python i1_study.py --synthetic
```

Example single-model training commands (adjust the roots to your dataset locations):

```bash
python full_phd_pipeline_neu.py --root ../datasets/NEU-DET --seeds 0 1 2
python full_phd_pipeline_gc10.py --root ../datasets/GC10-DET --seeds 0 1 2
python full_phd_pipeline_pku_full.py --root ../datasets/PKU-PCB-full --seeds 0 1 2
```

To run Paper 1's final PKU study, the runner trains any missing full-model checkpoints before evaluation:

```bash
python run_ablations.py paper1pkufinal --seeds 0 1 2 --root ../datasets/PKU-PCB-full
```

Paper 1's GC10 ablation runner re-evaluates trained checkpoints. Train the three full-model seeds first, then run the ablations:

```bash
python full_phd_pipeline_gc10.py --root ../datasets/GC10-DET --seeds 0 1 2
python run_ablations.py paper1gc10final --seeds 0 1 2 --root ../datasets/GC10-DET
```

For Paper 2, first train the full model and then train the ablated variants. The motion and persistent-occlusion follow-ups re-evaluate these checkpoints:

```bash
python full_phd_pipeline_neu.py --root ../datasets/NEU-DET --seeds 0 1 2
python run_ablations.py paper2 --seeds 0 1 2 --root ../datasets/NEU-DET
python run_ablations.py paper2motion --seeds 0 1 2 --root ../datasets/NEU-DET
python run_ablations.py paper2persist --seeds 0 1 2 --root ../datasets/NEU-DET
```

The `paper2fix` study is a separate UG-AL loss follow-up. It expects the baseline Paper 2 checkpoints and trains the beta-NLL variant:

```bash
python run_ablations.py paper2fix --seeds 0 1 2 --root ../datasets/NEU-DET
```

`run_ablations.py` passes additional options such as `--root` through to the dataset script. Use `python run_ablations.py --help` to see the available study names. Full runs can take hours; do not use `--test-images` subsets for reported paper metrics.

The real-image saliency study can be run per dataset, for example:

```bash
python i1_study.py --dataset neu --root ../datasets/NEU-DET
python i1_study.py --dataset gc10 --root ../datasets/GC10-DET
python i1_study.py --dataset pku --root ../datasets/PKU-PCB-full
```

The final detector configuration uses the default 24 px illumination low-pass. Changing it with `--illum-lp` is an optional sensitivity experiment, not a required run for the reported results. If exploring a different setting, select it using validation data before evaluating on the test split.

On Windows, if DataLoader workers fail, add `--workers 0`. If GPU memory is limited, reduce `--batch` or `--tile-batch`. Avoid changing these settings when reproducing the reported configuration unless you document the change.

## Outputs and checkpoints

Runs are written under `runs/`, with per-run configuration, logs, `results.json`, training history, figures, and `best.pt` checkpoints. The ablation runner writes summary CSV files there as well. These generated files are ignored by Git and are not part of this source archive.

For a clean reproduction from this repository, obtain the required datasets and train the models using the commands above. If you want readers to run evaluation without training, distribute the matching checkpoints separately (for example, as a versioned research-data release); the checkpoints are not bundled here.

## Reproducibility notes

- Use the same dataset release, annotations, board split, seed, and command-line settings stated in the paper.
- The scripts print per-class split counts before training; confirm them before accepting a run.
- `verify_propositions.py` checks numerical properties of the equations. It does not replace evaluation on the real datasets.
- The optional 96 px illumination-filter sensitivity run is not required for the final 24 px configuration.
- This repository contains the proposed pipeline and its ablations, not third-party baseline implementations or the datasets themselves.
