
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phd_core as pc

CLASSES = ('missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper')
_MAP = {c: i for i, c in enumerate(CLASSES)}


def name_to_idx(name):
    return _MAP.get(name.strip().lower().replace('-', '_').replace(' ', '_'))


def _read_list(path):
    with open(path) as f:
        return [l.strip().split()[0] for l in f if l.strip()]


def build_splits(root):
    imgs = pc.index_images(root)
    xmls = pc.find_files(root, '.xml')
    samples = pc.build_voc_samples(xmls, imgs, name_to_idx)
    by_stem = {os.path.splitext(os.path.basename(s['img']))[0]: s for s in samples}
    sets = None
    for d, _, files in os.walk(root):
        if 'train.txt' in files and 'test.txt' in files:
            sets = d; break
    if sets is None:
        return pc.stratified_split(samples, (0.8, 0.1, 0.1), seed=42)
    tr = [by_stem[k] for k in _read_list(os.path.join(sets, 'train.txt')) if k in by_stem]
    te = [by_stem[k] for k in _read_list(os.path.join(sets, 'test.txt')) if k in by_stem]
    if os.path.exists(os.path.join(sets, 'val.txt')):
        va = [by_stem[k] for k in _read_list(os.path.join(sets, 'val.txt')) if k in by_stem]
        va_set = {s['img'] for s in va}
        tr = [s for s in tr if s['img'] not in va_set]
    else:
        sp = pc.stratified_split(tr, (0.9, 0.1, 0.0), seed=42)
        tr, va = sp['train'], sp['val']
    print("using the official ImageSets split in", sets)
    return dict(train=tr, val=va, test=te)


def _median_side(root, n=10):
    imgs = list(pc.index_images(root).values())[:n]
    sides = []
    for p in imgs:
        im = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if im is not None:
            sides.append(2 * max(im.shape))
    return float(np.median(sides)) if sides else 0.0


DEFAULTS = dict(
    root='PCB_DATASET',
    classes=CLASSES,
    upscale=1.0,
    s_net=512,
    delta_max=24.0,
    d_max=160.0,          
    margin=16.0,
    tiles_per_image=4,     
    p_global=0.2,
    epochs=100,
    batch=6,
    backbone='resnet34',
    val_images=0,
)

if __name__ == '__main__':
    args = sys.argv[1:]
    root = args[args.index('--root') + 1] if '--root' in args else DEFAULTS['root']
    side = _median_side(root) if os.path.isdir(root) else 0.0
    d = dict(DEFAULTS)
    if 0 < side <= 704:
        d.update(s_net=640, tiles_per_image=1, p_global=0.0, epochs=80, p_mosaic=0.5, p_rot90=0.5, val_images=300)   
        print("PKU: %d px images -> single-pass mode (VOC_PCB crops)" % side)
    elif side:
        print("PKU: %d px images -> tiled mode (full-resolution PCB_DATASET)" % side)
    pc.main('PKU-PCB', build_splits, d)
