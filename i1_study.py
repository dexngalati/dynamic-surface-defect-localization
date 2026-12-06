"""
i1_study.py -- training-free measurement study of Innovation 1 (DIBI saliency) for Paper 1
==========================================================================================
No training and no GPU needed (a GPU only makes it faster). Keep phd_core.py and the full_phd_pipeline_*.py scripts in
the same folder.

E1  synthetic defect-free surfaces: false-alarm rate of S > 0 against the design value exp(-k^2) (Prop. 3) under sensor
    noise, a light spot (Prop. 1), low light and motion blur (Prop. 2); standard saliency methods get a threshold fixed
    in the reference condition and are measured with it in the other conditions.
E2  real defect images, illumination: uniform dimming / brightening and a light spot of growing strength
E3  real defect images, motion blur of growing length (DIBI is told the blur length, as in the pipeline)
E4  real defect images, sensor noise
    Methods: DIBI (full) and its ablations (no leakage term, no blur compensation, linear domain), and standard saliency
    methods: spectral residual (Hou & Zhang 2007), fine-grained centre-surround (Montabone & Soto 2010), phase
    congruency in the linear domain (Kovesi energy form, same log-Gabor bank), Sobel gradient, Sobel gradient of log I.
    Metrics per method and condition (maps at the planner scale, cfg.sal_max_side):
      AUC     P(max of the map in the defect box > max in a defect-free window of the same size)   (threshold-free)
      hit     share of defects with a pixel above a threshold fixed on CLEAN images at 1 % background exceedance
      FA      share of background pixels above that same threshold (ideal: stays at 1 %)
      corr    Pearson correlation of the map with the map of the clean image

Run (from the phd_pipeline folder)
    python i1_study.py --synthetic
    python i1_study.py --dataset pku               threshold from the validation split, measured on the test split
    python i1_study.py --dataset gc10
    python i1_study.py --dataset neu
    python i1_study.py --dataset gc10 --split all  every image found under --root, two-fold threshold calibration
    Optional sensitivity experiment (not needed for the final 24 px configuration):
    python i1_study.py --dataset gc10 --split val --illum-lp 96 --tag _sL96
Writes runs/I1_study/<name>.json and prints the tables.

The final reported configuration uses the default 24 px illumination low-pass. The --illum-lp option is an optional
sensitivity override. If exploring another width, select it using validation data before evaluating on the test split.
"""
import os
import sys
import json
import math
import time
import argparse
import importlib
import dataclasses

import numpy as np
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phd_core as pc

DATASETS = dict(neu='full_phd_pipeline_neu', gc10='full_phd_pipeline_gc10', pku='full_phd_pipeline_pku_full')
METHODS = ['DIBI', 'DIBI-noleak', 'DIBI-nocomp', 'DIBI-linear', 'PC-linear', 'SR', 'FG', 'Sobel', 'Sobel-log']
LABELS = {'DIBI': 'DIBI (full)', 'DIBI-noleak': 'DIBI without leakage term', 'DIBI-nocomp': 'DIBI without blur compensation',
          'DIBI-linear': 'DIBI in the linear domain', 'PC-linear': 'Phase congruency (linear)', 'SR': 'Spectral residual',
          'FG': 'Fine-grained centre-surround', 'Sobel': 'Sobel gradient', 'Sobel-log': 'Sobel gradient of log I'}
# blur and noise in working px and grey levels (0..255); 'spot' is the amplitude of the pipeline's light-spot model
CONDS = [('clean', {}),
         ('dim x0.3', dict(gain=0.3)), ('bright x1.5', dict(gain=1.5)),
         ('spot 0.4', dict(spot=0.4)), ('spot 0.8', dict(spot=0.8)), ('spot 1.6', dict(spot=1.6)),
         ('blur 4', dict(blur=4)), ('blur 8', dict(blur=8)), ('blur 12', dict(blur=12)), ('blur 16', dict(blur=16)),
         ('blur 24', dict(blur=24)),
         ('noise 2', dict(noise=2)), ('noise 4', dict(noise=4)), ('noise 8', dict(noise=8)),
         ('combined', dict(spot=0.8, blur=8, noise=4))]
ALPHA = 0.01          # background exceedance of the fixed threshold on clean images
NBG = 10000           # background pixels sampled per image for the FA estimate
NWIN = 20000          # background windows sampled per defect for the AUC


# ------------------------------------------------------------------------------------------------ DIBI variants
class DIBIStudy(pc.DIBISaliency):
    """DIBISaliency.forward for one image with two switches used only by this study:
         domain = 'log'    u = log(I + eps), local noise std sigma_I / (Ibar + eps)          (the engine, Eq. 3)
                  'linear' u = I / mean(I),  noise std sigma_I / mean(I)  (global gain removed, no log transform)
       and both settings of the leakage term in one pass: returns {'leak': S (c_l = 1), 'noleak': S (c_l = 0)}.
       domain='log' with 'leak' reproduces pc.DIBISaliency exactly (checked by self_check())."""

    def __init__(self, cfg, domain='log'):
        super().__init__(cfg)
        self.domain = domain

    @torch.no_grad()
    def maps(self, gray_np, ell, device='cpu'):
        c = self.cfg
        g = torch.from_numpy(np.ascontiguousarray(gray_np, dtype=np.float32))[None, None].to(device).clamp(0, 1)
        H, W = g.shape[-2:]
        dev = g.device
        e_b = torch.tensor([float(ell)], device=dev)
        pad = int(min(1.5 * c.lam_min * c.mult ** (c.n_scales - 1), H - 1, W - 1))
        lam = [c.lam_min * c.mult ** n for n in range(c.n_scales)]
        if self.domain == 'log':
            u = torch.log(g + c.log_eps)
        else:
            gm = g.mean().clamp_min(1e-3)
            u = g / gm
        up = F.pad(u, (pad,) * 4, mode='reflect') if pad > 0 else u
        gp = F.pad(g, (pad,) * 4, mode='reflect') if pad > 0 else g
        Hp, Wp = up.shape[-2:]
        bank = self._bank(Hp, Wp, dev)
        U = torch.fft.fft2(up)
        lp = torch.exp(-2 * math.pi ** 2 * c.illum_lp_sigma ** 2 * (bank['fx'][None, :] ** 2 + bank['fy'][:, None] ** 2))
        ill = torch.fft.ifft2(U * lp).real
        kx = torch.tensor([[-0.5, 0.0, 0.5]], device=dev).view(1, 1, 1, 3)
        dx = lambda z: F.conv2d(F.pad(z, (1, 1, 0, 0), mode='replicate'), kx)
        dy = lambda z: F.conv2d(F.pad(z, (0, 0, 1, 1), mode='replicate'), kx.view(1, 1, 3, 1))
        gx, gy = dx(ill), dy(ill)
        grad = torch.sqrt(gx ** 2 + gy ** 2)
        hxx, hyy, hxy = dx(gx), dy(gy), 0.5 * (dy(gx) + dx(gy))
        hess = 0.5 * (hxx + hyy).abs() + torch.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)
        q = 4
        g1, g2 = F.max_pool2d(grad, q, q, ceil_mode=True), F.max_pool2d(hess, q, q, ceil_mode=True)
        Lam, Lam2 = [], []
        for n in range(c.n_scales):
            R = max(1, int(math.ceil(c.leak_radius_mult * lam[n] / q)))
            Lam.append(F.interpolate(pc.separable_maxpool(g1, 2 * R + 1), size=(Hp, Wp), mode='nearest'))
            Lam2.append(F.interpolate(pc.separable_maxpool(g2, 2 * R + 1), size=(Hp, Wp), mode='nearest'))
        sigma_I = self.immerkaer(g)
        if self.domain == 'log':
            Ibar = F.avg_pool2d(gp, 5, 1, 2, count_include_pad=False)
            sig_n = sigma_I.view(-1, 1, 1, 1) / (Ibar + c.log_eps)
        else:
            sig_n = (sigma_I / gm).view(-1, 1, 1, 1) * torch.ones_like(gp)
        wf = self.comp_weights(bank, e_b, 1, dev)
        num1 = torch.zeros(1, 1, Hp, Wp, device=dev)
        num0 = torch.zeros_like(num1)
        den = torch.zeros_like(num1)
        for o in range(c.n_orient):
            idx = [n * c.n_orient + o for n in range(c.n_scales)]
            Eo = torch.zeros(1, 1, Hp, Wp, dtype=torch.complex64, device=dev)
            for n, f in enumerate(idx):
                e = torch.fft.ifft2(U * bank['G'][f][None, None]) * wf[:, f].view(-1, 1, 1, 1)
                Eo = Eo + e
                den = den + e.abs()
            w_o = wf[:, idx]
            M_o = bank['gram'][idx][:, idx]
            var_o = torch.einsum('bi,ij,bj->b', w_o, M_o, w_o).clamp_min(0)
            T_eta = c.k_noise * sig_n * torch.sqrt(var_o).view(-1, 1, 1, 1)
            T_leak = 0.0
            for n, f in enumerate(idx):
                B_nf = torch.minimum(bank['mu'][0][f] * Lam[n], 0.5 * bank['mu'][1][f] * Lam2[n])
                T_leak = T_leak + w_o[:, n].abs().view(-1, 1, 1, 1) * B_nf
            A = Eo.abs()
            num1 = num1 + torch.relu(A - (T_eta + c.leak_coef * T_leak))
            num0 = num0 + torch.relu(A - T_eta)
        sl = (0, 0, slice(pad, pad + H), slice(pad, pad + W))
        S1 = (num1 / (den + 1e-3)).clamp(0, 1)[sl]
        S0 = (num0 / (den + 1e-3)).clamp(0, 1)[sl]
        return {'leak': S1.cpu().numpy(), 'noleak': S0.cpu().numpy()}


def self_check(cfg, device):
    rng = np.random.default_rng(1)
    img = np.clip(0.5 + 0.1 * cv2.GaussianBlur(rng.normal(size=(160, 224)), (0, 0), 3) + rng.normal(0, 0.01, (160, 224)), 0, 1).astype(np.float32)
    ref = pc.DIBISaliency(cfg).to(device)(torch.from_numpy(img)[None, None].to(device), torch.tensor([6.0], device=device))['S'][0, 0].cpu().numpy()
    mine = DIBIStudy(cfg, 'log').maps(img, 6.0, device)['leak']
    err = float(np.abs(ref - mine).max())
    assert err < 1e-5, "study copy of the DIBI engine differs from phd_core (max |dS| = %.2e)" % err
    return err


# ------------------------------------------------------------------------------------------------ standard methods
if not hasattr(cv2, 'saliency'):
    raise SystemExit("i1_study.py needs the saliency module of OpenCV (opencv-contrib-python). Install it with\n"
                     "    python -m pip uninstall -y opencv-python\n"
                     "    python -m pip install opencv-contrib-python\n"
                     "(the contrib package contains everything opencv-python has, so phd_core.py keeps working).")
_SR = cv2.saliency.StaticSaliencySpectralResidual_create()
_FG = cv2.saliency.StaticSaliencyFineGrained_create()


def _u8(x):
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def sal_sr(x):
    ok, m = _SR.computeSaliency(_u8(x))
    m = m.astype(np.float32)
    return m if m.shape == x.shape else cv2.resize(m, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)


def sal_fg(x):
    ok, m = _FG.computeSaliency(_u8(x))
    return m.astype(np.float32)


def _sobel(x):
    s = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def sal_sobel(x):
    return _sobel(x)


def sal_sobel_log(x):
    return _sobel(np.log(x.astype(np.float32) + 0.02))


class Engines:
    def __init__(self, cfg, device):
        self.device = device
        c_un = dataclasses.replace(cfg, compensate=False)
        self.log, self.lin = DIBIStudy(cfg, 'log'), DIBIStudy(cfg, 'linear')
        self.log_un, self.lin_un = DIBIStudy(c_un, 'log'), DIBIStudy(c_un, 'linear')

    def all_maps(self, x, ell):
        """x (h,w) float in [0,1] at the planner scale; ell = blur length at that scale."""
        d = self.device
        out = {}
        a = self.log.maps(x, ell, d)
        b = self.lin.maps(x, ell, d)
        out['DIBI'], out['DIBI-noleak'], out['DIBI-linear'] = a['leak'], a['noleak'], b['leak']
        if ell > 0:
            out['DIBI-nocomp'] = self.log_un.maps(x, ell, d)['leak']
            out['PC-linear'] = self.lin_un.maps(x, ell, d)['noleak']
        else:
            out['DIBI-nocomp'] = a['leak']
            out['PC-linear'] = b['noleak']
        out['SR'], out['FG'] = sal_sr(x), sal_fg(x)
        out['Sobel'], out['Sobel-log'] = sal_sobel(x), sal_sobel_log(x)
        return out


# ------------------------------------------------------------------------------------------------ degradations
def light_field(h, w, cond, rng):
    """The pipeline's illumination model (pc.illum_field): base + spot + ramp, times a global gain."""
    L = np.full((h, w), float(cond.get('gain', 1.0)), np.float32)
    a = float(cond.get('spot', 0.0))
    if a > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        s = 0.3 * math.hypot(h, w)
        tx, ty = rng.choice([-0.3, 0.3]), rng.choice([-0.3, 0.3])
        L = L * (0.8 + a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)) + tx * (xx / w - 0.5) + ty * (yy / h - 0.5))
    return np.clip(L, 0.05, 4.0).astype(np.float32)


def degrade(g, cond, sc, rng, quantise=True, renoise=0.0):
    """g (h,w) float in [0,1] at the planner scale. Order: illumination -> motion blur -> sensor noise -> 8-bit.
    A camera adds its noise after the exposure, so after a motion blur the noise level of the clean image (renoise, the
    Immerkaer estimate) is put back; otherwise the blur would also smooth the sensor noise away."""
    x = g.astype(np.float32).copy()
    if cond.get('gain', 1.0) != 1.0 or cond.get('spot', 0.0) > 0:
        x = x * light_field(*x.shape, cond, rng)
    if cond.get('blur', 0) > 0:
        x = pc.blur_h(x, cond['blur'] * sc)
        if renoise > 0:
            x = x + rng.normal(0.0, renoise, x.shape).astype(np.float32)
    if cond.get('noise', 0) > 0:
        x = x + rng.normal(0.0, cond['noise'] / 255.0, x.shape).astype(np.float32)
    x = np.clip(x, 0.0, 1.0)
    return (np.round(x * 255.0) / 255.0).astype(np.float32) if quantise else x


# ------------------------------------------------------------------------------------------------ E1 synthetic
def synthetic(eng_factory, device, trials=4, size=384):
    ref = dict(noise=2)
    conds = [('reference (noise 2)', ref), ('noise 1', dict(noise=1)), ('noise 4', dict(noise=4)), ('noise 8', dict(noise=8)),
             ('spot 0.4', dict(noise=2, spot=0.4)), ('spot 0.8', dict(noise=2, spot=0.8)), ('spot 1.6', dict(noise=2, spot=1.6)),
             ('dim x0.3', dict(noise=2, gain=0.3)), ('blur 8', dict(noise=2, blur=8)), ('blur 16', dict(noise=2, blur=16)),
             ('spot 0.8 + blur 8 + noise 4', dict(noise=4, spot=0.8, blur=8))]
    inner = (slice(40, -40), slice(40, -40))
    res = dict(conds=[c[0] for c in conds], k={}, fixed={})
    for k in (2.0, 2.5, 3.0):
        eng = eng_factory(k)
        rows = {m: [] for m in METHODS}
        for name, cond in conds:
            acc = {m: [] for m in METHODS}
            for t in range(trials):
                rng = np.random.default_rng(1000 + 17 * t)
                x = degrade(np.full((size, size), 0.5, np.float32), cond, 1.0, rng, quantise=False)
                mp = eng.all_maps(x, float(cond.get('blur', 0)))
                for m in METHODS:
                    acc[m].append(mp[m][inner])
            for m in METHODS:
                rows[m].append(np.stack(acc[m]))
        theory = math.exp(-k * k)
        res['k'][str(k)] = dict(theory_per_orientation=theory, theory_any_orientation=1 - (1 - theory) ** 4,
                                fa={m: [float((v > 0).mean()) for v in rows[m]] for m in METHODS if m.startswith(('DIBI', 'PC'))})
        if k == 3.0:
            # every method with a threshold fixed in the reference condition at 0.1 % exceedance
            for m in METHODS:
                v0 = rows[m][0]
                tau = float(np.quantile(v0, 1 - 1e-3)) if not m.startswith(('DIBI', 'PC')) else 0.0
                res['fixed'][m] = dict(tau=tau, fa=[float((v > tau).mean()) for v in rows[m]])
        print("k = %.1f: design rate exp(-k^2) = %.2e per orientation, <= %.2e for S > 0 (any of 4 orientations)"
              % (k, theory, 1 - (1 - theory) ** 4))
        for m in ('DIBI', 'DIBI-noleak', 'DIBI-nocomp', 'DIBI-linear', 'PC-linear'):
            print("   %-12s " % m + "  ".join("%s %.1e" % (n.split(' (')[0], f) for n, f in zip(res['conds'], res['k'][str(k)]['fa'][m])))
    print("\nfixed threshold set in the reference condition (DIBI-type: S > 0 at k = 3; others: 0.1 % exceedance)")
    for m in METHODS:
        print("   %-12s " % m + "  ".join("%.1e" % f for f in res['fixed'][m]['fa']))
    return res


# ------------------------------------------------------------------------------------------------ real images
def load_samples(args):
    mod = importlib.import_module(DATASETS[args.dataset])
    defaults = dict(mod.DEFAULTS)
    root = args.root or defaults['root']
    fields = {f.name for f in dataclasses.fields(pc.Cfg)}
    cfg = pc.Cfg(**{k: v for k, v in defaults.items() if k in fields})
    if args.split == 'all':
        samples = pc.build_voc_samples(pc.find_files(root, '.xml'), pc.index_images(root), mod.name_to_idx)
        samples = sorted(samples, key=lambda s: s['img'])
        if args.max_images:
            samples = samples[:args.max_images]
        cal, ev = None, samples
    elif args.split == 'val':
        sp = mod.build_splits(root)
        cal, ev = None, sp['val']
        if args.max_images:
            step = max(1, len(ev) // args.max_images)
            ev = ev[::step][:args.max_images]
    else:
        sp = mod.build_splits(root)
        cal, ev = sp['val'], sp['test']
        if args.max_images:
            step = max(1, len(ev) // args.max_images)
            ev = ev[::step][:args.max_images]
        if args.max_cal:
            step = max(1, len(cal) // args.max_cal)
            cal = cal[::step][:args.max_cal]
    return cfg, mod.CLASSES, cal, ev


def planner_gray(sample, cfg):
    world, boxes, labels = pc.load_world(sample, cfg)
    H, W = world.shape[:2]
    sc = min(1.0, cfg.sal_max_side / float(max(H, W)))
    g = (world.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)) / 255.0
    if sc < 1.0:
        g = cv2.resize(g, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA)
    return np.clip(g, 0, 1), boxes * sc, labels, sc


def box_slices(b, h, w, pad=0):
    x1, y1, x2, y2 = b
    return (slice(int(max(math.floor(y1) - pad, 0)), int(min(math.ceil(y2) + pad + 1, h))),
            slice(int(max(math.floor(x1) - pad, 0)), int(min(math.ceil(x2) + pad + 1, w))))


def measure_image(eng, sample, cfg, img_id, conds, clean_only=False):
    g, boxes, labels, sc = planner_gray(sample, cfg)
    h, w = g.shape
    sigma0 = float(pc.DIBISaliency.immerkaer(torch.from_numpy(g)[None, None]))
    bg = np.ones((h, w), np.uint8)
    for b in boxes:
        bg[box_slices(b, h, w, pad=4)] = 0
    rs = np.random.default_rng(10007 + img_id)
    bg_idx = np.flatnonzero(bg.ravel())
    bg_idx = rs.choice(bg_idx, size=min(NBG, bg_idx.size), replace=False) if bg_idx.size else bg_idx
    # defect-free windows of each defect's size (window centres whose whole window lies in the background)
    wins = []
    for b in boxes:
        kw, kh = max(3, int(round(b[2] - b[0]))), max(3, int(round(b[3] - b[1])))
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        valid = np.flatnonzero(cv2.erode(bg, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0).ravel())
        if valid.size > NWIN:
            valid = rs.choice(valid, size=NWIN, replace=False)
        wins.append((ker, valid))
    rec = dict(img=os.path.basename(sample['img']), h=h, w=w, sc=sc, sigma0=sigma0, labels=[int(l) for l in labels],
               box_px=[float(max(b[2] - b[0], b[3] - b[1]) / sc) for b in boxes], cond={})
    clean_maps = None
    for ci, (cname, cond) in enumerate(conds):
        if clean_only and ci > 0:
            break
        gi = [c[0] for c in CONDS].index(cname) if cname in [c[0] for c in CONDS] else ci
        rng = np.random.default_rng(1_000_003 * (img_id + 1) + 7919 * gi)      # same draw for a condition in any subset
        x = degrade(g, cond, sc, rng, renoise=sigma0)
        mp = eng.all_maps(x, float(cond.get('blur', 0)) * sc)
        if ci == 0:
            clean_maps = mp
        out = {}
        for m in METHODS:
            M = mp[m]
            bmax = [float(M[box_slices(b, h, w)].max()) for b in boxes]
            auc = []
            for (ker, valid), mb in zip(wins, bmax):
                if valid.size < 100:
                    auc.append(None); continue
                vals = cv2.dilate(M, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0).ravel()[valid]
                auc.append(float((vals < mb).mean() + 0.5 * (vals == mb).mean()))
            bgv = np.sort(M.ravel()[bg_idx]).astype(np.float32)
            r = None
            if ci > 0:
                a_, b_ = clean_maps[m][::2, ::2].ravel(), M[::2, ::2].ravel()
                if a_.std() > 1e-9 and b_.std() > 1e-9:
                    r = float(np.corrcoef(a_, b_)[0, 1])
            out[m] = dict(bmax=bmax, auc=auc, bg=bgv, corr=r, bg_pos=float((bgv > 0).mean()) if bgv.size else None)
        rec['cond'][cname] = out
    return rec


def summarise(records, cal_records, conds, folds):
    """Thresholds fixed on clean images (validation split, or the other fold), then hit / FA / AUC / corr per condition."""
    def tau_from(recs, m):
        v = np.concatenate([r['cond']['clean'][m]['bg'] for r in recs] + [np.zeros(0, np.float32)]) if recs else np.zeros(1)
        v = v if v.size else np.zeros(1)
        return float(np.quantile(v, 1 - ALPHA))
    taus = {}
    for m in METHODS:
        if folds:
            taus[m] = [tau_from([r for i, r in enumerate(records) if i % 2 != f], m) for f in (0, 1)]
        else:
            taus[m] = [tau_from(cal_records, m)] * 2
    S = {}
    for cname, _ in conds:
        S[cname] = {}
        for m in METHODS:
            hits, fas, aucs, cors, pos, bpos = [], [], [], [], [], []
            for i, r in enumerate(records):
                d = r['cond'][cname][m]
                t = taus[m][i % 2]
                hits += [mb > t for mb in d['bmax']]
                bpos += [mb > 0 for mb in d['bmax']]
                if len(d['bg']):                                      # an image whose defects cover it has no background
                    fas.append(float((d['bg'] > t).mean()))
                aucs += [a for a in d['auc'] if a is not None]
                if d['corr'] is not None:
                    cors.append(d['corr'])
                if d['bg_pos'] is not None:
                    pos.append(d['bg_pos'])
            S[cname][m] = dict(auc=float(np.mean(aucs)) if aucs else None, hit=float(np.mean(hits)) if hits else None,
                               fa=float(np.mean(fas)) if fas else None, corr=float(np.mean(cors)) if cors else None,
                               n_defects=len(hits), n_auc=len(aucs), bg_pos=float(np.mean(pos)) if pos else None, hit_pos=float(np.mean(bpos)) if bpos else None)
    return S, taus


def print_tables(S, conds):
    for key, title in (('auc', 'window AUC (defect window max vs same-size defect-free window max)'),
                       ('hit', 'defects hit at the threshold fixed on clean images (1 % background exceedance)'),
                       ('fa', 'background exceedance at that threshold (1 % on clean images = no drift)'),
                       ('corr', 'correlation with the clean map')):
        print("\n" + title)
        names = [c for c, _ in conds]
        print("%-12s" % "" + "".join("%11s" % n[:11] for n in names))
        for m in METHODS:
            row = []
            for n in names:
                v = S[n][m][key]
                row.append("%11s" % ("-" if v is None else ("%.1f" % (100 * v) if key in ('hit', 'fa') else "%.3f" % v)))
            print("%-12s" % m + "".join(row))


def strip(records):
    for r in records:
        for c in r['cond'].values():
            for d in c.values():
                d['bg'] = [float(np.quantile(d['bg'], q)) for q in (0.5, 0.9, 0.95, 0.99, 0.999)] if len(d['bg']) else []
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=sorted(DATASETS))
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--root', default=None)
    p.add_argument('--split', choices=('test', 'val', 'all'), default='test',
                   help="test: threshold from validation, measured on test; val: measured on the validation split (two-fold "
                        "threshold), for choosing settings such as --illum-lp without touching the test split; all: every image")
    p.add_argument('--max-images', type=int, default=0)
    p.add_argument('--max-cal', type=int, default=40)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--out', default=os.path.join('runs', 'I1_study'))
    p.add_argument('--tag', default='')
    p.add_argument('--conds', default='', help='comma-separated subset of the condition names (clean is always kept)')
    p.add_argument('--illum-lp', type=float, default=0.0,
                   help='override cfg.illum_lp_sigma (px at the planner scale) for every DIBI variant: sensitivity check')
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    base = pc.Cfg(classes=('a',), pretrained=False)
    if a.illum_lp and a.synthetic:
        base = dataclasses.replace(base, illum_lp_sigma=a.illum_lp)
    print("self-check: study copy of the engine matches phd_core (max |dS| = %.1e)" % self_check(base, a.device))
    t0 = time.time()
    if a.synthetic:
        res = synthetic(lambda k: Engines(dataclasses.replace(base, k_noise=k), a.device), a.device)
        path = os.path.join(a.out, 'synthetic%s.json' % a.tag)
        json.dump(res, open(path, 'w'), indent=1)
        print("\nwrote %s (%.0f s)" % (path, time.time() - t0))
        return
    if not a.dataset:
        p.error('give --dataset or --synthetic')
    cfg, classes, cal, ev = load_samples(a)
    if a.illum_lp:
        cfg = dataclasses.replace(cfg, illum_lp_sigma=a.illum_lp)
    eng = Engines(cfg, a.device)
    print("%s: %d evaluation images%s, planner scale side %d px, device %s"
          % (a.dataset, len(ev), '' if cal is None else ', %d calibration images (clean only)' % len(cal), cfg.sal_max_side, a.device))
    conds = CONDS
    if a.conds:
        keep = {c.strip() for c in a.conds.split(',')} | {'clean'}
        conds = [c for c in CONDS if c[0] in keep]
    cal_recs = []
    for i, s in enumerate(cal or []):
        cal_recs.append(measure_image(eng, s, cfg, 100000 + i, conds, clean_only=True))
    recs = []
    for i, s in enumerate(ev):
        recs.append(measure_image(eng, s, cfg, i, conds))
        if (i + 1) % 5 == 0 or i + 1 == len(ev):
            print("  %d/%d images (%.0f s)" % (i + 1, len(ev), time.time() - t0), flush=True)
    S, taus = summarise(recs, cal_recs, conds, folds=cal is None)
    print_tables(S, conds)
    name = '%s%s%s' % (a.dataset, {'all': '_all', 'val': '_val'}.get(a.split, ''), a.tag)
    path = os.path.join(a.out, name + '.json')
    json.dump(dict(dataset=a.dataset, split=a.split, illum_lp_sigma=cfg.illum_lp_sigma, n_images=len(ev), n_cal=len(cal or []), classes=list(classes),
                   alpha=ALPHA, conds=[c for c, _ in conds], methods=METHODS, labels=LABELS, taus=taus, summary=S,
                   records=strip(recs), seconds=time.time() - t0), open(path, 'w'))
    print("\nwrote %s (%.0f s)" % (path, time.time() - t0))


if __name__ == '__main__':
    main()
