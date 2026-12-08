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
    s_net=512,             
    delta_max=24.0,        
    d_max=128.0,           
    margin=16.0,
    tiles_per_image=2,
    p_global=0.5,          
    epochs=80,
    batch=6,
    backbone='resnet34',
    val_images=100,        
)

if __name__ == '__main__':
    pc.main('GC10-DET', build_splits, dict(DEFAULTS))
