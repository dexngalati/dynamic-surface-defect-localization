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
    s_net=512,             
    delta_max=24.0,       
    d_max=288.0,           
    split_px=0.0,          
    margin=16.0,
    tiles_per_image=4,     
    p_pos_tile=0.8,
    p_global=0.3,
    epochs=80,
    batch=6,
    backbone='resnet34',
    val_images=0,          
)

if __name__ == '__main__':
    pc.main('PKU-PCB-full', build_splits, dict(DEFAULTS))
