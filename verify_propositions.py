"""
verify_propositions.py -- numerical checks of the propositions in the revised proposal document
================================================================================================
Run:  python verify_propositions.py            (CPU is enough; about 2-4 minutes)
Writes verification_results.json and prints one line per check.

  P1  illumination leakage bound          |(log L (*) g)(x)| <= min(Lambda1 mu1, Lambda2 mu2 / 2)
  P2  blur gain gating                    static case unchanged; blurred defects keep more saliency; no false alarms
  P3  noise false-alarm rate              P(|E_o| > T_eta) = exp(-k^2), with and without blur compensation
  T2  no-split covering (triage)          every defect <= d_max with one salient pixel lies inside a tile
  P4  critical displacement               closed form vs exact planner
  P5  greedy deadline guard               coverage >= (1 - 1/e) of the optimum
  P6  Kalman fusion                       1/P = 1/P- + 1/s^2;  occluded frame -> small gain
  P7  UG-AL                               sign rule of d L_focal / d sigma^2; sigma^2* = ||r||^2/d; gradient bound
  C1  linearisation of T_f                T_f ~ T_0 (1 + beta v / v_max)
"""
import os, sys, json, math, itertools
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phd_core as pc

torch.manual_seed(0)
rng = np.random.default_rng(0)
cfg = pc.Cfg(classes=('a',), pretrained=False)
R = {}


def report(key, ok, msg, **vals):
    R[key] = dict(ok=bool(ok), msg=msg, **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in vals.items()})
    print("[%s] %-4s %s" % ("PASS" if ok else "FAIL", key, msg))


def smooth_field(H, W, n_spots=3, amp=0.8):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    L = 0.8 + rng.uniform(-0.3, 0.3) * (xx / W - 0.5) + rng.uniform(-0.3, 0.3) * (yy / H - 0.5)
    for _ in range(n_spots):
        cx, cy, s = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.15, 0.45) * math.hypot(H, W)
        L = L + rng.uniform(0, amp) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    return np.clip(L, 0.2, 3.0)


def responses(dibi, img, ell=0.0):
    out = dibi(torch.from_numpy(img).float()[None, None], torch.tensor([ell]), return_parts=True)
    return out, out['parts'][0]


# ---------------------------------------------------------------- P1
H = W = 256
dibi = pc.DIBISaliency(cfg)
viol_true, viol_est, ratio_est, ratio_true = [], [], [], []
lam = [cfg.lam_min * cfg.mult ** n for n in range(cfg.n_scales)]
mu1, mu2 = dibi.first_moments('cpu')
for trial in range(6):
    L = smooth_field(H, W)
    img = np.clip(0.5 * L / L.max() * 1.8, 0, 1)            # flat reflectance: illumination only, no noise
    u = np.log(img + cfg.log_eps)
    out, parts = responses(dibi, img)
    gy, gx = np.gradient(u); gyy, gyx = np.gradient(gy); gxy, gxx = np.gradient(gx)
    hess = 0.5 * np.abs(gxx + gyy) + np.sqrt(0.25 * (gxx - gyy) ** 2 + (0.5 * (gxy + gyx)) ** 2)
    g1 = torch.from_numpy(np.sqrt(gx ** 2 + gy ** 2)).float()[None, None]
    g2 = torch.from_numpy(hess).float()[None, None]
    inner = (slice(48, -48), slice(48, -48))                 # away from the reflect-padded border
    for o in range(cfg.n_orient):
        E = parts['E'][o][0, 0]
        Tt = 0.0
        for n in range(cfg.n_scales):
            Rn = int(math.ceil(4 * lam[n])); f = n * cfg.n_orient + o
            Tt = Tt + torch.minimum(mu1[f] * pc.separable_maxpool(g1, 2 * Rn + 1)[0, 0], 0.5 * mu2[f] * pc.separable_maxpool(g2, 2 * Rn + 1)[0, 0])
        Te = parts['T_leak'][o][0, 0]
        viol_true.append(float((E[inner] > Tt[inner] + 1e-6).float().mean()))
        viol_est.append(float((E[inner] > Te[inner] + 1e-6).float().mean()))
        ratio_true.append(float((E[inner] / (Tt[inner] + 1e-9)).median()))
        ratio_est.append(float((E[inner] / (Te[inner] + 1e-9)).max()))
report('P1', max(viol_true) == 0.0 and max(viol_est) < 0.01,
       "illumination leakage stays below the bound (Eq. 5) with the true Lipschitz/Hessian maps (violations %.1e) and with the "
       "estimated maps (%.1e of pixels); median tightness |E|/bound = %.2f, worst case with estimated maps %.2f"
       % (max(viol_true), max(viol_est), float(np.median(ratio_true)), max(ratio_est)),
       violations_true=max(viol_true), violations_estimated=max(viol_est), median_tightness=float(np.median(ratio_true)), max_ratio_estimated=max(ratio_est))

# ---------------------------------------------------------------- P2
H, W = 192, 256
img = 0.55 + 0.005 * rng.normal(size=(H, W))
img[40:150, 100:103] *= 0.75; img[60:72, 180:192] *= 0.6; img[120:123, 150:240] *= 0.8   # vertical scratch, pit, horizontal scratch
img = img.astype(np.float32)
rois = dict(vertical_scratch=(slice(40, 150), slice(98, 106)), pit=(slice(58, 74), slice(176, 196)), horizontal_scratch=(slice(117, 126), slice(150, 240)))
bg = np.ones((H, W), bool)
for r in rois.values():
    bg[max(r[0].start - 40, 0):r[0].stop + 40, max(r[1].start - 40, 0):r[1].stop + 40] = False
c_off = pc.Cfg(**{**cfg.__dict__}); c_off.compensate = False
table = []
for ell in (0.0, 8.0, 12.0, 16.0, 24.0):
    row = dict(ell=ell)
    for nm, c in (('gated', cfg), ('ungated', c_off)):
        acc = {k: [] for k in rois}; fa = []
        d = pc.DIBISaliency(c)
        for tr in range(3):
            b_ = np.clip(pc.blur_h(img, ell) + rng.normal(0, 0.01, (H, W)).astype(np.float32), 0, 1)   # noise after blur (Eq. 1)
            S = d(torch.from_numpy(b_)[None, None], torch.tensor([ell]))['S'][0, 0].numpy()
            for k, r in rois.items():
                acc[k].append(S[r].max())
            fa.append((S[bg] > 0).mean())
        for k in rois:
            row['%s_%s' % (nm, k)] = float(np.mean(acc[k]))
        row['%s_bg_false_alarm' % nm] = float(np.mean(fa))
    table.append(row)
gain = [r['gated_vertical_scratch'] / max(r['ungated_vertical_scratch'], 1e-3) for r in table if r['ell'] in (8.0, 12.0, 16.0)]
same0 = abs(table[0]['gated_pit'] - table[0]['ungated_pit']) < 0.02
fa_ok = all(r['gated_bg_false_alarm'] < 1e-3 for r in table)
report('P2', same0 and min(gain) > 1.0 and fa_ok,
       "gain gating leaves the static case unchanged and raises the saliency of a scratch across the motion by x%.2f-%.2f for l = 8-16 px; "
       "background false alarms stay at %.1e" % (min(gain), max(gain), max(r['gated_bg_false_alarm'] for r in table)),
       table=table)

# ---------------------------------------------------------------- P3
H = W = 384
rows = []
for ell in (0.0, 8.0):
    for k in (1.0, 1.5, 2.0, 2.5, 3.0):
        c = pc.Cfg(**{**cfg.__dict__}); c.k_noise = k
        d = pc.DIBISaliency(c)
        exc, tot = 0, 0
        for trial in range(3):
            img = np.clip(0.5 + rng.normal(0, 0.02, (H, W)), 0, 1).astype(np.float32)
            _, p = responses(d, img, ell)
            for o in range(c.n_orient):
                E = p['E'][o][0, 0][40:-40, 40:-40]; T = p['T_eta'][o][0, 0][40:-40, 40:-40]
                exc += int((E > T).sum()); tot += E.numel()
        rows.append(dict(ell=ell, k=k, empirical=exc / tot, theory=math.exp(-k * k)))
ok = all(r['empirical'] < 3 * r['theory'] + 2e-4 and r['empirical'] > r['theory'] / 3 - 2e-4 for r in rows)
report('P3', ok, "noise false-alarm rate vs exp(-k^2): " + "; ".join("l=%g k=%.1f: %.2e vs %.2e" % (r['ell'], r['k'], r['empirical'], r['theory']) for r in rows if r['k'] in (1.0, 2.0, 3.0)),
       table=rows)

# ---------------------------------------------------------------- T2
c = pc.Cfg(**{**cfg.__dict__}); c.theta_s = 0.05; c.d_max = 96; c.margin = 16; c.s_net = 512
cost = pc.CostModel()
def containment(c, trials=120):
    inside = total = 0
    for _ in range(trials):
        Hh, Ww = 1000, 2048
        delta = float(rng.uniform(0, 32))
        S = torch.zeros(1, 1, Hh, Ww); boxes = []
        for _ in range(int(rng.integers(20, 60))):
            w, h = rng.uniform(4, c.d_max), rng.uniform(4, c.d_max)
            w = min(w + pc.blur_len(delta, c), c.d_max + pc.blur_len(delta, c))     # blurred extent along x
            x1, y1 = rng.uniform(0, Ww - w), rng.uniform(0, Hh - h)
            px, py = int(rng.uniform(x1, x1 + w)), int(rng.uniform(y1, y1 + h))       # one salient pixel
            S[0, 0, py, px] = 1.0
            boxes.append((x1, y1, x1 + w, y1 + h))
        plan = pc.plan_tiles(S, 1.0, Hh, Ww, delta, c, cost)
        mh = c.margin / 2                                    # clearance to every interior tile edge
        def ok(b, t):
            (x1, y1, x2, y2), (x0, y0, s) = b, t
            return (x1 >= x0 + (mh if x0 > 0 else 0) - 1e-6 and y1 >= y0 + (mh if y0 > 0 else 0) - 1e-6 and
                    x2 <= x0 + s - (mh if x0 + s < Ww else 0) + 1e-6 and y2 <= y0 + s - (mh if y0 + s < Hh else 0) + 1e-6)
        for b in boxes:
            total += 1
            inside += int(any(ok(b, t) for t in plan['tiles']))
    return inside / total
r_vel = containment(c)
c2 = pc.Cfg(**{**c.__dict__}); c2.overlap = 'fixed'; c2.fixed_overlap = 64
r_fix = containment(c2)
report('T2', r_vel == 1.0, "defects <= d_max fully inside a planned tile (with margin m/2): %.1f%% with o(v) of Eq. 13 vs %.2f%% with a fixed 64 px overlap (dense scenes, 20-60 defects per frame)"
       % (100 * r_vel, 100 * r_fix), contained_velocity=r_vel, contained_fixed64=r_fix)

# ---------------------------------------------------------------- P4 and C1
c = pc.Cfg(**{**cfg.__dict__}); c.d_max = 96; c.margin = 16; c.s_net = 512; c.deadline_ms = 100; c.theta_s = 0.05
c.tile_fracs = (1.0,)
cost = pc.CostModel(a=2.0e-8, c0=2.0e-3, fixed=0.03)
res = []
for side in (300, 600, 900):
    S = torch.zeros(1, 1, 1600, 2400); S[0, 0, 400:400 + side, 600:600 + side] = 0.5
    A = float(pc.effective_area(S, c.theta_s)[0])
    closed = pc.critical_delta(c, cost, A, s=512)
    emp = 0.0
    for dl in np.arange(0, 400, 0.5):
        p = pc.plan_tiles(S, 1.0, 1600, 2400, float(dl), c, cost)
        if not p['guarantee']:
            break
        if 1e3 * cost.total(p['s'], p['n_needed']) + 1e3 * cost.fixed <= c.deadline_ms:
            emp = float(dl)
    res.append(dict(side=side, A_eff=A, closed_form=closed, planner=emp))
ok = all(abs(r['closed_form'] - r['planner']) <= 0.35 * max(r['planner'], 1) + 8 for r in res)
report('P4', ok, "critical displacement delta* (px/frame), closed form vs exact planner: " +
       "; ".join("A=%.0f^2: %.0f vs %.0f" % (math.sqrt(r['A_eff']), r['closed_form'], r['planner']) for r in res), table=res)
A, s, o0, rho = 600.0 ** 2, 512.0, c.d_max + c.margin, c.exposure
vmax = 16.0
n0 = (math.sqrt(A) + o0) / (s - o0)
beta = 2 * rho * vmax * (s + math.sqrt(A)) / ((s - o0) * (math.sqrt(A) + o0))
errs = []
for v in np.linspace(0, vmax, 9):
    o = o0 + rho * v
    exact = ((math.sqrt(A) + o) / (s - o)) ** 2
    lin = n0 ** 2 * (1 + beta * v / vmax)
    errs.append(abs(lin - exact) / exact)
report('C1', max(errs) < 0.1, "first-order form T_0 (1 + beta v / v_max) stays within %.1f%% of the continuous T_hat for v <= v_max (beta = %.3f)" % (100 * max(errs), beta),
       max_rel_err=max(errs), beta=beta)

# ---------------------------------------------------------------- P5
ratios = []
for trial in range(200):
    Wt = rng.random((24, 24)) * (rng.random((24, 24)) < 0.3)
    tiles = [(int(x), int(y), int(sz)) for x, y, sz in zip(rng.integers(0, 18, 10), rng.integers(0, 18, 10), rng.integers(4, 9, 10))]
    k = int(rng.integers(2, 5))
    cov = lambda sel: float(Wt[np.any([np.pad(np.ones((min(t[2], 24 - t[1]), min(t[2], 24 - t[0])), bool), ((t[1], 24 - t[1] - min(t[2], 24 - t[1])), (t[0], 24 - t[0] - min(t[2], 24 - t[0])))) for t in sel], axis=0)].sum()) if sel else 0.0
    opt = max(cov(list(cmb)) for cmb in itertools.combinations(tiles, k))
    chosen, rem = [], list(tiles)
    for _ in range(k):
        g = [cov(chosen + [t]) for t in rem]; j = int(np.argmax(g)); chosen.append(rem.pop(j))
    if opt > 0:
        ratios.append(cov(chosen) / opt)
report('P5', min(ratios) >= 1 - 1 / math.e, "greedy coverage / optimum over 200 random instances: min %.3f, mean %.3f (bound 0.632)" % (min(ratios), np.mean(ratios)),
       min_ratio=min(ratios), mean_ratio=np.mean(ratios))

# ---------------------------------------------------------------- P6
Pm = torch.rand(10000) * 5 + 1e-3; s2 = torch.rand(10000) * 5 + 1e-3
K = Pm / (Pm + s2); P = (1 - K) * Pm
ok1 = bool((P <= torch.minimum(Pm, s2) + 1e-6).all()) and bool(torch.allclose(1 / P, 1 / Pm + 1 / s2, rtol=1e-4))
C, n = 64, 4000
fstar = torch.randn(n, C)
obs = [fstar + 0.3 * torch.randn(n, C), fstar + 0.3 * torch.randn(n, C), torch.randn(n, C) * 2.0]   # frame 3 occluded
h, Pk, q = obs[0], torch.full((n, 1), 0.09), 0.01
for t in (1, 2):
    nu2 = (obs[t] - h).pow(2).mean(1, keepdim=True)
    s2t = (nu2 - (Pk + q)).clamp_min(1e-3)                      # NLL-optimal variance (S* = nu^2)
    Kt = (Pk + q) / (Pk + q + s2t)
    h = h + Kt * (obs[t] - h); Pk = (1 - Kt) * (Pk + q)
mse_fused = float((h - fstar).pow(2).mean()); mse_single = float((obs[2] - fstar).pow(2).mean())
report('P6', ok1 and mse_fused < 0.2 * mse_single,
       "1/P = 1/P- + 1/s^2 holds; with an occluded last frame the fused state error is %.3f vs %.3f for the last frame alone (mean gain on the occluded frame %.3f)"
       % (mse_fused, mse_single, float(Kt.mean())), mse_fused=mse_fused, mse_single=mse_single, gain_occluded=float(Kt.mean()))

# ---------------------------------------------------------------- P7
z = torch.linspace(-6, 6, 241).repeat(2)
y = torch.cat([torch.zeros(241), torch.ones(241)])
s2 = torch.full_like(z, 0.7, requires_grad=True)
zt = z * pc.mackay_kappa(s2)
p = torch.sigmoid(zt)
ce = F.binary_cross_entropy_with_logits(zt, y, reduction='none')
pt = p * y + (1 - p) * (1 - y)
FL = ((0.25 * y + 0.75 * (1 - y)) * (1 - pt) ** 2 * ce).sum()
FL.backward()
g = s2.grad
wrong = ((z > 0) & (y == 0)) | ((z < 0) & (y == 1))
right = ((z > 0) & (y == 1)) | ((z < 0) & (y == 0))
sign_ok = bool((g[wrong] < 0).all()) and bool((g[right] > 0).all())
r = torch.randn(1000, 4)
grid = torch.logspace(-3, 2, 2001)
L = (r.pow(2).sum(1, keepdim=True) / (2 * grid[None]) + 2 * torch.log(grid[None]))
s_star = grid[L.argmin(1)]
calib = float((s_star / (r.pow(2).sum(1) / 4)).log().abs().median())
report('P7', sign_ok and calib < 0.02,
       "dL_focal/dsigma^2 < 0 exactly on misclassified cells and > 0 on correct ones; box-NLL minimiser sigma^2* = ||r||^2/d (median log-ratio %.4f)" % calib,
       sign_rule=sign_ok, calib_logratio=calib)

json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'verification_results.json'), 'w'), indent=2, default=float)
print("\n%d / %d checks passed -> verification_results.json" % (sum(v['ok'] for v in R.values()), len(R)))
