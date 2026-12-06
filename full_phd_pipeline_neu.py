"""
full_phd_pipeline_neu.py -- NEU-DET hot-rolled steel strip surface defects (6 classes, 200 x 200 images)
=========================================================================================================
Runs the four innovations (see phd_core.py) on NEU-DET under clean, dynamic and dynamic+occlusion conditions.
Keep phd_core.py in the same folder as this script.

Accepted folder layouts (searched recursively under --root):
    NEU-DET/IMAGES/*.jpg              + NEU-DET/ANNOTATIONS/*.xml                  (layout of the old script)
    NEU-DET/train/images/<cls>/*.jpg  + NEU-DET/train/annotations/*.xml  (+ validation/...)   (Kaggle layout)

Split: one fixed 80/10/10 train/val/test split (seed 42, stratified by class). The validation set drives early
stopping and checkpoint selection; the test set is touched only once, after training.

NEU images are small, so they are upscaled x2.56 to 512 x 512 and processed in one pass (no tiling).
NEU therefore tests Innovations 1, 3 and 4; Innovation 2 is evaluated on GC10-DET and full-resolution PKU-PCB.

Examples
    python full_phd_pipeline_neu.py --root NEU-DET
    python full_phd_pipeline_neu.py --root NEU-DET --suite ablation --seeds 0 1 2
    python full_phd_pipeline_neu.py --root NEU-DET --eval-only --weights runs/NEU-DET_full_seed0/best.pt
    python full_phd_pipeline_neu.py --root NEU-DET --workers 0        # if DataLoader workers fail on Windows
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phd_core as pc

CLASSES = ('crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches')
_ALIASES = {c.replace('-', '_'): i for i, c in enumerate(CLASSES)}


def name_to_idx(name):
    key = name.strip().lower().replace('-', '_').replace(' ', '_')
    return _ALIASES.get(key)


def build_splits(root):
    imgs = pc.index_images(root)
    xmls = pc.find_files(root, '.xml')
    samples = pc.build_voc_samples(xmls, imgs, name_to_idx)
    return pc.stratified_split(samples, (0.8, 0.1, 0.1), seed=42)


DEFAULTS = dict(
    root='NEU-DET',
    classes=CLASSES,
    upscale=2.56,          # 200 px -> 512 px working resolution, one tile per frame
    s_net=512,
    delta_max=24.0,        # px/frame at working resolution
    d_max=512.0,           # unused (single pass), kept for completeness
    tiles_per_image=2,
    epochs=100,
    batch=6,
    backbone='resnet34',
    p_mosaic=0.5,          # four-image mosaic (single-pass data only)
    p_rot90=0.25,          # NEU defects have no preferred orientation
    val_images=0,          # whole validation set (all six classes)
)

if __name__ == '__main__':
    pc.main('NEU-DET', build_splits, dict(DEFAULTS))
