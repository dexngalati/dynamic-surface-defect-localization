# Dynamic Surface Defect Localization Pipeline

Research code for two studies on surface defect localization under simulated imaging conditions. The studies share a detector and use different evaluation protocols.

## Studies

| Paper | Components | Main evaluation | Model checkpoints |
| --- | --- | --- | --- |
| **Paper 1** — Calibrated physics-based saliency and defect-size-aware tiling for high-resolution defect localization under simulated line motion | Physics-based saliency (DIBI-SE), tile selection, overlap and blur-extended box containment | Training-free saliency on NEU-DET, GC10-DET and full-resolution PCB. Detector and containment tests on GC10-DET and board-disjoint PKU-PCB-full. | [Zenodo](https://https://doi.org/10.5281/zenodo.25189554) |
| **Paper 2** — Uncertainty-propagating recurrent feature fusion for surface defect detection in degraded image sequences | Temporal recurrent feature fusion and Uncertainty-Guided Aleatoric Loss (UG-AL) | NEU-DET ablations, with dynamic and occlusion evaluations across NEU-DET, GC10-DET and the augmented PKU-PCB crops | [Zenodo](https://doi.org/10.5281/zenodo.25079493) |

On full-resolution PCB images under random simulated displacement, size-plus-motion overlap reached 79.7% AP50, size-only overlap reached 81.1%, and fixed 64 px overlap reached 73.3%. The full policy ran at 0.31 frames/s on an RTX 4070 Laptop GPU. On GC10-DET, a global pass gave the highest dynamic AP50. The [paired containment experiment](#paper-1-blur-extended-box-containment) examines which annotated defects fit within a selected tile.

## Repository contents

| File | Purpose |
| --- | --- |
| `phd_core.py` | Shared detector, saliency, tiling, temporal fusion, training, evaluation, and figure generation |
| `full_phd_pipeline_neu.py` | NEU-DET data reader and experiment entry point |
| `full_phd_pipeline_gc10.py` | GC10-DET data reader and experiment entry point |
| `full_phd_pipeline_pku.py` | PKU-Market-PCB reader for the original or VOC-cropped layouts |
| `full_phd_pipeline_pku_full.py` | Full-resolution PKU reader with board-disjoint splits, used for Paper 1 |
| `run_ablations.py` | Paper 1 and Paper 2 ablation-study runner and summary generator |
| `blur_containment.py` | Paper 1 paired containment tests under random and fixed simulated displacement |
| `i1_study.py` | Training-free measurements of the saliency engine against standard methods |
| `verify_propositions.py` | Numerical checks of the mathematical propositions |
| `requirements.txt` | Python packages used by the scripts |

Obtain datasets separately under their respective terms. The two studies distribute checkpoints separately from the code. See [Outputs and checkpoints](#outputs-and-checkpoints) for the mapping between them.

## Environment setup

Use Python 3.10 or newer. Install a matching PyTorch and Torchvision pair for your operating system and CPU/GPU setup, then install the remaining packages:

```bash
python -m pip install -r requirements.txt
```

`opencv-contrib-python` is used because `i1_study.py` calls OpenCV's saliency module. Do not install `opencv-python` alongside it in the same environment. The first training run may download the selected ImageNet-pretrained ResNet weights; use `--no-pretrained` only when intentionally training without those weights.

## Dataset layouts

The dataset drivers accept `--root` and search for the expected images and annotations. For the containment commands, place the datasets directly in the pipeline root.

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

The [corrected release](https://huggingface.co/datasets/KeenForgeAI/PKU-Market-PCB-corrected) uses a board-disjoint split. Boards 01 and 04–08 are used for training, board 09 for validation, and boards 10–12 for test. `full_phd_pipeline_pku_full.py` expects these board-list files.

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

Use a separate checkout for new training. The ablation runner skips completed runs when it finds their `results.json` files. For containment with the archived weights, go directly to the [paired experiment](#paper-1-blur-extended-box-containment).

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

`run_ablations.py` passes additional options such as `--root` through to the dataset script. Use `python run_ablations.py --help` to see the available study names. Full runs can take hours. Use the complete test sets for the reported metrics.

The real-image saliency study can be run per dataset, for example:

```bash
python i1_study.py --dataset neu --root ../datasets/NEU-DET
python i1_study.py --dataset gc10 --root ../datasets/GC10-DET
python i1_study.py --dataset pku --root ../datasets/PKU-PCB-full
```

The final detector configuration uses the default 24 px illumination low-pass. Changing it with `--illum-lp` is an optional sensitivity experiment, not a required run for the reported results. If exploring a different setting, select it using validation data before evaluating on the test split.

On Windows, if DataLoader workers fail, add `--workers 0`. If GPU memory is limited, reduce `--batch` or `--tile-batch`. Avoid changing these settings when reproducing the reported configuration unless you document the change.

## Paper 1 blur-extended box containment

Use this experiment to reproduce the paired containment and tile-count comparisons in Tables 3 and 4. It reuses trained weights. The saliency study and detector AP50 evaluations can be run independently.

1. In a fresh checkout, place the `runs/` folder from `Paper_1_main_model_checkpoints.zip` beside `phd_core.py`. Keep the original run names. The archive also contains a standalone copy of the files needed for the commands below.
2. Put the datasets in `PKU-PCB-full/` and `GC10-DET/` under the same root. Follow the layouts above. This script reads the two folders under `--pipeline` and expects 152 PCB and 228 GC10 test images. NEU-DET and the cropped PCB data are unnecessary here.
3. Run the commands below from that root. The explicit paths override the original script's sibling-folder defaults. Each invocation writes a new timestamped folder outside the pipeline.

**Quick installation check** using one image and one seed

```bash
python blur_containment.py --pipeline . --output ../blur_containment_results --dataset pku --seeds 0 --limit 1
```

**Random displacement** for Table 3

```bash
python blur_containment.py --pipeline . --output ../blur_containment_results --dataset both --seeds 0 1 2 --conditions dynamic
```

**Step 4 — displacement sweep** for Table 4 at 0, 6, 12, 18, 24 and 32 px/frame

```bash
python blur_containment.py --pipeline . --output ../blur_containment_results --dataset both --seeds 0 1 2 --conditions sweep
```

The script reads six `best.pt` files, one for each dataset and seed, plus the `config.json` and `results.json` pairs for `P1v3_full`, `P1v3_size_overlap` and `P1v3_fixed_overlap`. These files supply the saved cost coefficients and thresholds. The `size_matched` control uses the full policy's cost coefficients and omits the motion allowance. No retraining is required.

### Reading the sweep

In `across_seeds.csv`, filter to `PKU-PCB-full`, `size_matched`, `blur_context` and `in_frame`. A hit requires a single selected tile to contain the entire box extended for blur and context. In `paired.csv`, both `full_only` and `control_only` were zero for all 18 PCB seed–displacement pairs under these filters. The size-only control used 8.8–16.2% fewer tiles per frame across the six displacements. Compute each reduction as `100 * (1 - control_tiles_mean / full_tiles_mean)`. The experiment stops at tile selection and measures neither detector AP50 nor processing speed.

Check `replay_check.csv` against the archived detector evaluations. Four of 36 checks differed for random displacement, all for fixed overlap on PCB. In the sweep, 36 of 108 mean tile counts differed, by at most 0.138 tiles/frame on PCB and 0.018 on GC10. The cause remains unresolved. The containment comparison uses policies evaluated within the same replay.

## Outputs and checkpoints

The archive for each study uses the same `runs/<dataset>_full_seedN/best.pt` layout as the training code. The three GC10-DET checkpoints are shared. Paper 1 uses `PKU-PCB-full_full_seedN` for the corrected full-resolution boards. Paper 2 uses `PKU-PCB_full_seedN` for augmented crops and includes the NEU-DET detector checkpoints. Keep the two PCB versions separate.

In the Paper 1 archive, `checkpoints.csv` lists validation-selected epochs and SHA-256 hashes. Read `evaluation_index.csv` for the detector table. The `*_full_seedN` training folders contain earlier evaluation settings. The final tiling comparisons use the `P1v3_*` results and the `P1v2_global_only` baseline. PCB saliency selection was evaluated on seed 0 only.

## Reproducibility notes

- Use the same dataset release, annotations, board split, seed, and command-line settings stated in the paper.
- Confirm the per-class split counts before accepting a run.
- `verify_propositions.py` checks numerical properties of the equations. It does not replace evaluation on the real datasets.
- The optional 96 px illumination-filter sensitivity run is not required for the final 24 px configuration.
- This repository contains the proposed pipeline and its ablations, not third-party baseline implementations or the datasets themselves.
