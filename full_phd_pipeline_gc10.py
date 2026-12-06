"""
full_phd_pipeline_gc10.py -- GC10-DET steel sheet surface defects (10 classes, 2048 x 1000 images)
====================================================================================================
Runs the four innovations (see phd_core.py) on GC10-DET under clean, dynamic and dynamic+occlusion conditions.
Keep phd_core.py in the same folder as this script.

Folder layout (searched recursively under --root):
    GC10-DET/1/*.jpg ... GC10-DET/10/*.jpg         images in one folder per class
    GC10-DET/label/*.xml   (or 'lable', as in the Kaggle copy)

Class names in the XML files are matched by their leading number ('1_chongkong' -> punching_hole), by the
pinyin name, or by the English name. The class histogram is printed at start-up: check it. The old script
compared the XML name only with 'punching_hole' or '1', so names such as '1_chongkong' fell through to the
regex fallback, which labelled every such box as class 0.

GC10 frames are larger than one tile, so the full pipeline runs: DIBI saliency triage (Innovation 1),
velocity-adaptive tiling at native resolution plus a global pass (Innovation 2), recurrent Kalman fusion
(Innovation 3) and UG-AL (Innovation 4).

Examples
    python full_phd_pipeline_gc10.py --root GC10-DET
    python full_phd_pipeline_gc10.py --root GC10-DET --suite ablation --seeds 0 1 2 --sweep
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phd_core as pc

CLASSES = ('punching_hole', 'welding_line', 'crescent_gap', 'water_spot', 'oil_spot',
           'silk_spot', 'inclusion', 'rolled_pit', 'crease', 'waist_folding')
_PINYIN = ('chongkong', 'hanfeng', 'yueyawan', 'shuiban', 'youban', 'siban', 'yiwu', 'yahen', 'zhehen', 'yaozhe')
_MAP = {}
for i, (en, py) in enumerate(zip(CLASSES, _PINYIN)):
    _MAP[en] = i; _MAP[py] = i; _MAP[en.replace('_', '')] = i


def name_to_idx(name):
    key = name.strip().lower().replace('-', '_').replace(' ', '_')
    m = re.match(r'^(\d+)', key)
    if m and 1 <= int(m.group(1)) <= 10:
        return int(m.group(1)) - 1
    key = re.sub(r'^\d+_', '', key)
    return _MAP.get(key, _MAP.get(key.replace('_', '')))


def build_splits(root):
    imgs = pc.index_images(root)
    xmls = pc.find_files(root, '.xml')
    samples = pc.build_voc_samples(xmls, imgs, name_to_idx)
    return pc.stratified_split(samples, (0.8, 0.1, 0.1), seed=42)


DEFAULTS = dict(
    root='GC10-DET',
    classes=CLASSES,
    upscale=1.0,
    s_net=512,             # largest tile s_M; global pass sees the frame at scale 512/2048
    delta_max=24.0,        # px/frame at native resolution
    d_max=128.0,           # local path guarantees defects up to 128 px; larger ones go to the global pass
    margin=16.0,
    tiles_per_image=2,
    p_global=0.5,          # defects larger than d_max are found by the global pass: train that view more often
    epochs=80,
    batch=6,
    backbone='resnet34',
    val_images=100,        # fixed random subset of the validation set (tiled inference is slower)
)

if __name__ == '__main__':
    pc.main('GC10-DET', build_splits, dict(DEFAULTS))
