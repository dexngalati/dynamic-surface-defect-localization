"""
full_phd_pipeline_pku_full.py -- PKU-Market-PCB at FULL resolution (693 boards, 2240 x 2016 ... 3056 x 2464 px, 6 classes)
=========================================================================================================================
Runs the pipeline (see phd_core.py) on the full-resolution PKU-Market-PCB images, where the defects are only 45-280 px
on boards of 2,000-3,000 px. Shrunk to one 512 px view, most defects become a few pixels wide, so native-resolution
tiles are needed: this is the dataset for Paper 1 (Innovations 1 and 2). Keep phd_core.py in the same folder.

Expected folder (the "PKU-Market-PCB-corrected" release, e.g. from ModelScope / Hugging Face), default --root PKU-PCB-full:
    PKU-PCB-full/images/*.jpg                 693 upright board images
    PKU-PCB-full/annotations/*.xml            Pascal VOC boxes (one file per image)
    PKU-PCB-full/ImageSets/train_board.txt    541 images of boards 01, 04, 05, 06, 07, 08, 09
    PKU-PCB-full/ImageSets/val_board.txt      152 images of boards 10, 11, 12

Split (board-disjoint, no board appears in two parts):
    test        = val_board.txt                      (boards 10, 11, 12; 152 images)
    validation  = the images of board 09 in train_board.txt   (60 images; --val-board changes it)
    train       = the rest of train_board.txt        (boards 01, 04-08; 481 images)
The upstream train.txt / val.txt split puts every board in both halves, so it is not used.

The 600 x 600 crops (folder PCB_DATASET, used in Paper 2) stay with full_phd_pipeline_pku.py; do not mix the two.

Examples
    python full_phd_pipeline_pku_full.py --seeds 0
    python full_phd_pipeline_pku_full.py --seeds 0 --eval-only --weights runs/PKU-PCB-full_full_seed0/best.pt --tiling dense
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phd_core as pc

CLASSES = ('missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper')
_MAP = {c: i for i, c in enumerate(CLASSES)}
VAL_BOARD = os.environ.get('PKU_VAL_BOARD', '09')


def name_to_idx(name):
    return _MAP.get(name.strip().lower().replace('-', '_').replace(' ', '_'))


def _read_list(path):
    with open(path) as f:
        return [os.path.splitext(l.strip().split()[0])[0] for l in f if l.strip()]


def build_splits(root):
    img_dir = os.path.join(root, 'images') if os.path.isdir(os.path.join(root, 'images')) else root
    ann_dir = os.path.join(root, 'annotations') if os.path.isdir(os.path.join(root, 'annotations')) else root
    sets = os.path.join(root, 'ImageSets')
    imgs = pc.index_images(img_dir)
    xmls = pc.find_files(ann_dir, '.xml')
    samples = pc.build_voc_samples(xmls, imgs, name_to_idx)
    by_stem = {os.path.splitext(os.path.basename(s['img']))[0]: s for s in samples}
    tr_list, te_list = os.path.join(sets, 'train_board.txt'), os.path.join(sets, 'val_board.txt')
    if not (os.path.exists(tr_list) and os.path.exists(te_list)):
        raise SystemExit("ImageSets/train_board.txt and ImageSets/val_board.txt not found under %s. This script expects the "
                         "PKU-Market-PCB-corrected release (board-disjoint split)." % root)
    tr = [by_stem[k] for k in _read_list(tr_list) if k in by_stem]
    te = [by_stem[k] for k in _read_list(te_list) if k in by_stem]
    board = lambda s: os.path.basename(s['img']).split('_')[0]
    va = [s for s in tr if board(s) == VAL_BOARD]
    tr = [s for s in tr if board(s) != VAL_BOARD]
    print("board-disjoint split: train boards %s | validation board %s | test boards %s"
          % (sorted({board(s) for s in tr}), VAL_BOARD, sorted({board(s) for s in te})))
    return dict(train=sorted(tr, key=lambda s: s['img']), val=sorted(va, key=lambda s: s['img']),
                test=sorted(te, key=lambda s: s['img']))


DEFAULTS = dict(
    root='PKU-PCB-full',
    classes=CLASSES,
    upscale=1.0,
    s_net=512,             # largest tile; the global pass sees a 3000 px board at about 512/3000 = 0.17
    delta_max=24.0,        # px/frame at native resolution
    d_max=288.0,           # cap: the largest PKU defects are about 280 px
    split_px=0.0,          # tiles answer for every defect up to d_max: the global pass cannot box PCB defects at 1/5 scale
    margin=16.0,
    tiles_per_image=4,     # few training boards (481 images): draw more tiles per image and epoch
    p_pos_tile=0.8,
    p_global=0.3,
    epochs=80,
    batch=6,
    backbone='resnet34',
    val_images=0,          # all 60 validation images
)

if __name__ == '__main__':
    pc.main('PKU-PCB-full', build_splits, dict(DEFAULTS))
