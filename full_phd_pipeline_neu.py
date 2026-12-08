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
    upscale=2.56,          
    s_net=512,
    delta_max=24.0,       
    d_max=512.0,          
    tiles_per_image=2,
    epochs=100,
    batch=6,
    backbone='resnet34',
    p_mosaic=0.5,          
    p_rot90=0.25,          
    val_images=0,         
)

if __name__ == '__main__':
    pc.main('NEU-DET', build_splits, dict(DEFAULTS))
