"""
phd_core.py -- shared implementation of the four PhD innovations
================================================================

  Innovation 1  Dynamic Illumination- and Blur-Invariant Saliency Engine        (DIBI-SE)
  Innovation 2  Spatio-Temporal Velocity-Adaptive Tiling Factor                  (T_f)
  Innovation 3  Temporal Recurrent Feature Fusion across Consecutive Frames      (recurrent Kalman fusion, L_ST)
  Innovation 4  Uncertainty-Guided Aleatoric Loss & Hard-Negative Suppression    (UG-AL, L_USG)

All three dataset scripts (NEU-DET, GC10-DET, PKU-PCB) import this module, so every dataset is
trained and evaluated with exactly the same protocol.  A dataset script only supplies the parsed
sample lists and a few dataset constants (class names, upscale factor, d_max ...).

Equation numbers (Eq. n) and propositions (Prop. n / Thm. n) refer to the revised
"Proposal Corrections After Defense" document.

Image-formation model (Eq. 1):   I_t(x) = L_t(x) [ (R (*) k_l)(x + d_t) ] + O_t(x) + eta_t(x),   l = rho * delta
"""
import os, math, time, json, random, argparse, warnings, copy
from dataclasses import dataclass, asdict, field, fields
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

cv2.setNumThreads(0)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass


# =====================================================================================
# 0. CONFIGURATION
# =====================================================================================
@dataclass
class Cfg:
    name: str = "dataset"
    classes: tuple = ()
    # ---- geometry: all coordinates are "working pixels" = native pixels * upscale -------------
    upscale: float = 1.0
    s_net: int = 512              # training tile side = largest inference tile s_M (memory budget)
    stride: int = 8               # finest detector stride (H_norm is computed at this stride)
    strides: tuple = (8, 16, 32)  # FPN levels P3-P5; Innovations 3 and 4 run on every level
    level_ranges: tuple = (0.0, 80.0, 192.0, 1e9)  # largest box side [input px] handled by each level
    center_radius: float = 1.5    # positives: cells inside the box and within radius*stride of its centre
    backbone: str = "resnet34"    # resnet18 | resnet34 | resnet50
    seq_len: int = 3              # T consecutive frames
    # ---- dynamic-scene physics (Eq. 1-2) -------------------------------------------------------
    delta_max: float = 24.0       # largest inter-frame displacement delta = v*dt  [px/frame]
    exposure: float = 0.5         # rho = exposure time / frame interval  ->  l = rho * delta
    static_prob: float = 0.25     # fraction of training sequences with delta = 0
    illum_amp: float = 0.8        # amplitude of the sweeping light spot
    illum_sigma: tuple = (0.15, 0.45)  # spot radius as a fraction of the frame diagonal
    illum_tilt: float = 0.30      # linear illumination ramp amplitude
    flicker: float = 0.12         # per-frame global gain flicker
    noise_max: float = 6.0        # sensor noise std on the 0..255 scale, sampled U(0, noise_max)
    jitter: float = 0.5           # vertical vibration jitter std [px]
    occ_prob: float = 0.5         # P(a training sequence carries an occluder field)
    occ_density: float = 5.0      # mean number of occluders per 512 x 512 px of frame
    occ_frames: int = 1           # test: how many of the newest frames the occluders stay on (1 = newest frame only)
    occ_radius: tuple = (16.0, 72.0)  # occluder semi-axes [px]; position and size are independent of the defects
    # ---- Innovation 1 --------------------------------------------------------------------------
    n_scales: int = 4
    n_orient: int = 4
    lam_min: float = 4.0          # smallest log-Gabor wavelength [px]
    mult: float = 2.0             # wavelength ratio between scales
    sigma_onf: float = 0.55       # log-Gabor bandwidth parameter
    log_eps: float = 0.02         # u = log(I + eps)
    k_noise: float = 3.0          # noise threshold multiplier: P_FA = exp(-k^2) per pixel & orientation
    gain_gate: float = 0.2        # kappa_0: scales whose blur gain |K_f| < kappa_0 carry only noise and are dropped
    leak_coef: float = 1.0        # c_l in the illumination-leakage threshold (Prop. 1 gives c_l = 1)
    leak_radius_mult: float = 2.5 # local Lipschitz radius R_n = leak_radius_mult * lambda_n
    illum_lp_sigma: float = 24.0  # std of the low-pass used to estimate log L [px]
    compensate: bool = True       # blur-aware gain gating + sign restoration on/off (ablation)
    sal_max_side: int = 1536      # planner saliency is computed on frames resized to this size
    ent_window: int = 81          # window of the local saliency entropy [px]
    ent_mref: float = 0.02        # null-bin reference saliency level m_0
    use_entropy: bool = True      # feed H_norm to Innovations 3/4 (ablation: zeros)
    persist: float = 0.8          # temporal saliency persistence lambda_p (Eq. 11)
    # ---- Innovation 2 --------------------------------------------------------------------------
    tiling: str = "adaptive"      # 'adaptive' | 'dense' | 'none' (global pass only = old behaviour)
    triage: str = "objectness"    # which map chooses the tiles when tiling='adaptive' (v2.4):
                                  #   'objectness' -- the global pass's own score map (coarse-to-fine; it runs anyway)
                                  #   'saliency'   -- the DIBI saliency map of Innovation 1 (the v2.3 behaviour)
    overlap: str = "velocity"     # 'velocity' (Eq. 13) | 'fixed' (fixed_overlap px) | 'size' (Eq. 13 without the blur term)
    fixed_overlap: int = 64
    d_max: float = 128.0          # upper cap on the defect extent the local path must never split [px]
    split_px: float = 0.0         # size hand-off (v2.4 option): a defect whose longest side in the GLOBAL view is below
                                  # split_px px is left to the tiles, larger ones to the global pass, i.e.
                                  # d_lim = min(d_max, split_px / g) in native px. 0 (default since v2.5) = tiles answer for
                                  # every defect up to d_max (the v2.3 rule): on full-resolution PKU the global pass could not
                                  # box even 280 px PCB defects (15% AP), and split_px = 24 cost 30 points of mAP@0.5
    contain_frac: float = 0.7     # a tile box is dropped when at least this share of it lies inside a larger global box of the
                                  # same class (fragments of a large defect seen by a tile); 0 = off
    margin: float = 16.0          # m in Eq. 13
    theta_s: float = 0.05         # saliency threshold (calibrated on train data when tiling is used)
    theta_recall: float = 0.99    # target triage recall for the calibration of theta_s
    theta_obj: float = 0.05       # threshold on the global-pass score map for triage='objectness' (calibrated on validation)
    obj_recall: float = 0.98      # target share of tile-sized validation defects whose score-map peak exceeds theta_obj
    plan_ds: int = 8              # planner grid cell [px]
    deadline_ms: float = 100.0    # real-time budget D per frame (Eq. 19-20)
    enforce_deadline: bool = False  # True: drop tiles beyond the budget (deadline guard, Eq. 20)
    tile_fracs: tuple = (0.5, 0.625, 0.75, 0.875, 1.0)
    tile_batch: int = 8           # tiles of side s_net per forward pass (v2.4: 8, was 4); fewer when tiles are larger
    tile_max: int = 0             # largest inference tile side (v2.5); 0 = s_net. Larger tiles cut the share of pixels
                                  # processed twice when the overlap is large (o / s), at the risk of a train/test size gap
    velocity: str = "est"         # 'est' (phase correlation) | 'gt' (line encoder)
    # ---- Innovation 3 --------------------------------------------------------------------------
    temporal: str = "kalman"      # 'kalman' | 'concat' (old bottleneck) | 'none' (single frame)
    feat_ch: int = 128
    max_resid_flow: float = 1.5   # bound r_max of the learned residual flow [feature cells]
    var_lo: float = 1e-3          # bounds of the observation variance s_t^2 (RMS-normalised features)
    var_hi: float = 10.0
    # ---- Innovation 4 --------------------------------------------------------------------------
    ugal: bool = True             # False -> plain focal + smooth-L1 + GIoU baseline
    beta_nll: float = 0.0         # beta-NLL (Seitzer et al., ICLR 2022): box NLL weighted by stop-grad(s2_box^beta); 0 = plain NLL
    score_temper: bool = True     # rank detections by the tempered posterior sigmoid(kappa z); False = sigmoid(z) (eval check)
    gamma_focal: float = 2.0
    alpha_focal: float = 0.25
    sbox_lo: float = 1e-2         # smooth bounds of sigma^2_box  (Prop. 7d gradient bound)
    sbox_hi: float = 1e2
    scls_lo: float = 1e-3
    scls_hi: float = 1e2
    lam_box: float = 1.0
    lam_giou: float = 2.0
    lam_prior: float = 1.0
    tau_prior: float = 1.0
    lam_st: float = 0.05
    quality: bool = True          # IoU-quality branch: ranking score = sqrt(posterior predictive x predicted IoU)
    lam_q: float = 1.0
    vote: bool = True             # uncertainty-weighted box voting with sigma^2_box (He et al., 2019)
    vote_sigma: float = 0.025
    nms_iou: float = 0.6
    # ---- protocol ------------------------------------------------------------------------------
    epochs: int = 100
    batch: int = 6
    lr: float = 3e-4
    wd: float = 1e-4
    warmup_epochs: float = 3.0
    ema_decay: float = 0.9998     # exponential moving average of the weights (used for validation and test)
    tbptt: bool = True            # backbone gradients only through the newest frame (memory / speed)
    p_mosaic: float = 0.0         # mosaic of four images (single-pass datasets)
    p_rot90: float = 0.0          # random 90-degree rotation of the image before rendering
    tiles_per_image: int = 2
    p_pos_tile: float = 0.8
    p_global: float = 0.3         # fraction of training samples drawn from the global (resized) view
    scale_jitter: float = 0.15
    val_every: int = 2
    val_images: int = 0           # 0 = whole validation set; otherwise a fixed random subset
    test_images: int = 0          # 0 = all
    patience: int = 15            # in validation rounds
    workers: int = 4
    amp: bool = True
    pretrained: bool = True
    seed: int = 0
    score_thr: float = 0.01       # detection threshold used for AP (low on purpose)
    local_max_side: float = 0.0   # tile detections larger than this are left to the global pass; 0 -> d_max, <0 -> off
    conf_thr: float = 0.25        # operating threshold for recall / FP / confusion matrix (reset to the best-F1
                                  # threshold on the validation set before testing)
    max_det: int = 100
    conditions: tuple = ("clean", "dynamic", "dynamic_occ")
    out_dir: str = "runs"
    run_name: str = ""

    def tile_sizes(self):
        top = max(self.s_net, self.tile_max or 0)
        sizes = set(int(round(self.s_net * f / 32.0) * 32) for f in self.tile_fracs)
        if top > self.s_net:
            sizes |= set(int(round(top * f / 32.0) * 32) for f in self.tile_fracs)
        return [s for s in sorted(sizes) if 96 <= s <= top]


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def blur_len(delta, cfg):
    """Eq. 2: motion-blur length  l = rho * delta  [px]."""
    return cfg.exposure * delta


def soft_clamp(x, lo, hi):
    """Smooth, strictly monotone map of R onto (lo, hi): keeps gradients alive at the bounds."""
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
    return mid + half * torch.tanh((x - mid) / half)


def separable_maxpool(x, k):
    """Max filter with a k x k window computed as two 1-D passes (O(k) instead of O(k^2))."""
    k = int(k) | 1
    x = F.max_pool2d(x, (1, k), 1, (0, k // 2))
    return F.max_pool2d(x, (k, 1), 1, (k // 2, 0))


# =====================================================================================
# 1. INNOVATION 1 -- Dynamic Illumination- and Blur-Invariant Saliency Engine (DIBI-SE)
# =====================================================================================
class DIBISaliency(nn.Module):
    """
    Log domain (Eq. 3):  u = log(I + eps) ~ log L + (log R) (*) k_l + n,  std(n)(x) ~ sigma_I / (Ibar(x) + eps)

    Bank of one-sided (analytic) log-Gabor filters G_{n,o}, zero DC (Eq. 4). Per scale n and
    orientation o the complex response is e_{n,o} = u (*) g_{n,o}.

    Prop. 1  illumination leakage  |(log L (*) g_f)(x)| <= min( Lambda1(x) mu1_f , Lambda2(x) mu2_f / 2 )      (Eq. 5)
             mu1_f = sum_y |y| |g_f(y)|, mu2_f = sum_y |y|^2 |g_f(y)| (log-Gabor first moments vanish)
    Prop. 2  blur gain gating      e_f(blurred) ~ K_f(l) e_f;  w_f = sgn(K_f) 1[|K_f| >= kappa_0]             (Eq. 6)
    Prop. 3  noise threshold       E|sum_n w e|^2 = sigma_n(x)^2 w_o^T M_o w_o  ->  P_FA = exp(-k^2)          (Eq. 7)

    Threshold  T_o(x) = k sigma_n(x) sqrt(w_o^T M_o w_o) + c_l sum_n |w_{n,o}| B_{n,o}(x)                       (Eq. 8)
               B_{n,o}(x) = min( mu1 Lambda1_n(x), mu2 Lambda2_n(x) / 2 )
    Saliency   S(x)   = sum_o [ |sum_n w_n e_{n,o}(x)| - T_o(x) ]_+ / ( sum_{n,o} |w_n e_{n,o}(x)| + eps )     (Eq. 9)
    """

    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self._cache = {}
        self._mu = None

    # ---------------------------------------------------------------- filter transfer functions
    def _transfer(self, Hp, Wp, device):
        c = self.cfg
        fy = torch.fft.fftfreq(Hp, device=device)[:, None]
        fx = torch.fft.fftfreq(Wp, device=device)[None, :]
        radius = torch.sqrt(fx ** 2 + fy ** 2)
        radius[0, 0] = 1.0
        theta = torch.atan2(-fy, fx)
        sin_t, cos_t = torch.sin(theta), torch.cos(theta)
        lowpass = 1.0 / (1.0 + (radius / 0.45) ** 30)
        log_sig = math.log(c.sigma_onf)
        sig_th = (math.pi / c.n_orient) / 1.2
        filt = []
        for n in range(c.n_scales):
            f0 = 1.0 / (c.lam_min * c.mult ** n)
            lg = torch.exp(-(torch.log(radius / f0)) ** 2 / (2 * log_sig ** 2)) * lowpass
            lg[0, 0] = 0.0                                    # zero DC: constant log-illumination cancels exactly
            for o in range(c.n_orient):
                ang = o * math.pi / c.n_orient
                ds = sin_t * math.cos(ang) - cos_t * math.sin(ang)
                dc = cos_t * math.cos(ang) + sin_t * math.sin(ang)
                dth = torch.abs(torch.atan2(ds, dc))
                filt.append(lg * torch.exp(-dth ** 2 / (2 * sig_th ** 2)))   # one-sided -> analytic response
        return torch.stack(filt, 0), fx[0], fy[:, 0]                         # index f = n * n_orient + o

    def first_moments(self, device):
        """(mu1_f, mu2_f) = sum_y |y|^{1,2} |g_f(y)| on a canonical 512 x 512 grid (the kernels are size independent)."""
        if self._mu is None or self._mu[0].device != torch.device(device):
            G, _, _ = self._transfer(512, 512, device)
            yy = torch.fft.fftfreq(512, device=device) * 512
            dist = torch.sqrt(yy[:, None] ** 2 + yy[None, :] ** 2)
            g = torch.fft.ifft2(G.to(torch.complex64)).abs()
            self._mu = ((dist[None] * g).sum((1, 2)), (dist[None] ** 2 * g).sum((1, 2)))
        return self._mu

    def _bank(self, Hp, Wp, device):
        key = (Hp, Wp, str(device))
        if key in self._cache:
            return self._cache[key]
        if len(self._cache) >= 3:
            self._cache.clear()
        G, fx, fy = self._transfer(Hp, Wp, device)
        Fn = G.shape[0]
        flat = G.reshape(Fn, -1)
        out = dict(G=G, fx=fx, fy=fy,
                   ecols=(G ** 2).sum(1),                                 # (F, Wp): passband energy per u_x
                   gram=(flat @ flat.t()) / flat.shape[1],                # M_{fg} = mean_u G_f G_g   (Prop. 3)
                   mu=self.first_moments(device))
        self._cache[key] = out
        return out

    # ---------------------------------------------------------------- pieces of the engine
    @staticmethod
    def immerkaer(img):
        """Immerkaer (1996) noise-std estimator on (B,1,H,W)."""
        k = torch.tensor([[1., -2., 1.], [-2., 4., -2.], [1., -2., 1.]], device=img.device).view(1, 1, 3, 3)
        r = F.conv2d(img, k)
        H, W = img.shape[-2:]
        return (math.sqrt(math.pi / 2) / (6.0 * (H - 2) * (W - 2))) * r.abs().sum((1, 2, 3))

    def blur_gain(self, bank, ell):
        """Eq. 6: K_f(l) = sum_u |G_f(u)|^2 sinc(l u_x) / sum_u |G_f(u)|^2   (horizontal box blur of length l)."""
        otf = torch.sinc(ell[:, None] * bank['fx'][None, :])                 # (B, Wp)
        ec = bank['ecols']
        return (otf @ ec.t()) / ec.sum(1)[None, :]                           # (B, F)

    def comp_weights(self, bank, ell, B, device):
        """Eq. 6 -- drop scales the blur has erased (|K_f| < kappa_0) and undo the phase flip of negative gains."""
        Fn = bank['G'].shape[0]
        if not self.cfg.compensate:
            return torch.ones(B, Fn, device=device)
        K = self.blur_gain(bank, ell)
        return torch.sign(K) * (K.abs() >= self.cfg.gain_gate).float()

    @torch.no_grad()
    def forward(self, gray, ell=None, chunk=4, return_parts=False):
        """
        gray (B,1,H,W) in [0,1];  ell (B,) blur length in px of THIS image.
        Returns dict(S (B,1,H,W) in [0,1], sigma_I (B,)) and, with return_parts, the
        thresholds and raw responses used by verify_propositions.py.
        """
        c = self.cfg
        B, _, H, W = gray.shape
        dev = gray.device
        ell = torch.zeros(B, device=dev) if ell is None else torch.as_tensor(ell, device=dev, dtype=torch.float32).reshape(-1)
        pad = int(min(1.5 * c.lam_min * c.mult ** (c.n_scales - 1), H - 1, W - 1))
        lam = [c.lam_min * c.mult ** n for n in range(c.n_scales)]
        outS, outN, parts = [], [], []
        for b0 in range(0, B, chunk):
            g = gray[b0:b0 + chunk].float().clamp(0, 1)
            e_b = ell[b0:b0 + chunk]
            b = g.shape[0]
            u = torch.log(g + c.log_eps)
            up = F.pad(u, (pad,) * 4, mode='reflect') if pad > 0 else u
            gp = F.pad(g, (pad,) * 4, mode='reflect') if pad > 0 else g
            Hp, Wp = up.shape[-2:]
            bank = self._bank(Hp, Wp, dev)
            U = torch.fft.fft2(up)
            # -- illumination estimate log L_hat and its local Lipschitz maps Lambda_n (Prop. 1) --
            lp = torch.exp(-2 * math.pi ** 2 * c.illum_lp_sigma ** 2 *
                           (bank['fx'][None, :] ** 2 + bank['fy'][:, None] ** 2))
            ill = torch.fft.ifft2(U * lp).real
            kx = torch.tensor([[-0.5, 0.0, 0.5]], device=dev).view(1, 1, 1, 3)
            dx = lambda z: F.conv2d(F.pad(z, (1, 1, 0, 0), mode='replicate'), kx)
            dy = lambda z: F.conv2d(F.pad(z, (0, 0, 1, 1), mode='replicate'), kx.view(1, 1, 3, 1))
            gx, gy = dx(ill), dy(ill)
            grad = torch.sqrt(gx ** 2 + gy ** 2)                             # |grad log L|
            hxx, hyy, hxy = dx(gx), dy(gy), 0.5 * (dy(gx) + dx(gy))
            hess = 0.5 * (hxx + hyy).abs() + torch.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)   # spectral norm of the Hessian
            q = 4                                                            # log L_hat is smooth: pool on a /4 grid
            g1, g2 = F.max_pool2d(grad, q, q, ceil_mode=True), F.max_pool2d(hess, q, q, ceil_mode=True)
            Lam, Lam2 = [], []
            for n in range(c.n_scales):
                R = max(1, int(math.ceil(c.leak_radius_mult * lam[n] / q)))
                Lam.append(F.interpolate(separable_maxpool(g1, 2 * R + 1), size=(Hp, Wp), mode='nearest'))
                Lam2.append(F.interpolate(separable_maxpool(g2, 2 * R + 1), size=(Hp, Wp), mode='nearest'))
            # -- spatially varying log-domain noise std (Eq. 3, delta method) --
            sigma_I = self.immerkaer(g)                                      # linear-domain sensor noise
            Ibar = F.avg_pool2d(gp, 5, 1, 2, count_include_pad=False)
            sig_n = sigma_I.view(-1, 1, 1, 1) / (Ibar + c.log_eps)
            # -- compensated responses --
            wf = self.comp_weights(bank, e_b, b, dev)                        # (b, F)
            num = torch.zeros(b, 1, Hp, Wp, device=dev)
            den = torch.zeros_like(num)
            Eabs, Tlist = [], []
            for o in range(c.n_orient):
                idx = [n * c.n_orient + o for n in range(c.n_scales)]
                Eo = torch.zeros(b, 1, Hp, Wp, dtype=torch.complex64, device=dev)
                for n, f in enumerate(idx):
                    e = torch.fft.ifft2(U * bank['G'][f][None, None]) * wf[:, f].view(-1, 1, 1, 1)
                    Eo = Eo + e
                    den = den + e.abs()
                w_o = wf[:, idx]                                             # (b, n_scales)
                M_o = bank['gram'][idx][:, idx]                              # (n_scales, n_scales)
                var_o = torch.einsum('bi,ij,bj->b', w_o, M_o, w_o).clamp_min(0)
                T_eta = c.k_noise * sig_n * torch.sqrt(var_o).view(-1, 1, 1, 1)
                T_leak = 0.0
                for n, f in enumerate(idx):
                    B_nf = torch.minimum(bank['mu'][0][f] * Lam[n], 0.5 * bank['mu'][1][f] * Lam2[n])   # Prop. 1
                    T_leak = T_leak + w_o[:, n].abs().view(-1, 1, 1, 1) * B_nf
                T_o = T_eta + c.leak_coef * T_leak
                num = num + torch.relu(Eo.abs() - T_o)
                if return_parts:
                    Eabs.append(Eo.abs()); Tlist.append((T_eta, c.leak_coef * T_leak))
            S = (num / (den + 1e-3)).clamp(0, 1)
            sl = (slice(None), slice(None), slice(pad, pad + H), slice(pad, pad + W))
            outS.append(S[sl]); outN.append(sigma_I)
            if return_parts:
                parts.append(dict(E=[e[sl] for e in Eabs], T_eta=[t[0][sl] for t in Tlist],
                                  T_leak=[t[1][sl] if torch.is_tensor(t[1]) else t[1] for t in Tlist],
                                  w=wf, ill=ill[sl], Lam=[l[sl] for l in Lam], Lam2=[l[sl] for l in Lam2]))
        out = dict(S=torch.cat(outS, 0), sigma_I=torch.cat(outN, 0))
        if return_parts:
            out['parts'] = parts
        return out


def saliency_entropy_map(S, win, stride, m_ref, out_hw=None):
    """
    Eq. 12 -- local normalised saliency entropy with a null bin, H_norm in [0,1].
    In a window P_i of N pixels: p_x = S_x / D, p_0 = S_0 / D, D = sum_x S_x + S_0, S_0 = N m_0.
        H = log D - (sum_x S_x log S_x) / D - (S_0 / D) log S_0 ,   H_norm = H / log(N + 1)
    High -> saliency that is both energetic and spatially diffuse (spray, glare, clutter);
    low  -> an empty window (the null bin dominates) or one compact, defect-like blob.
    """
    k = int(win) | 1
    N = float(k * k)
    S = S.float()
    m0 = F.avg_pool2d(S, k, stride, padding=k // 2, count_include_pad=True)
    m1 = F.avg_pool2d(S * torch.log(S + 1e-6), k, stride, padding=k // 2, count_include_pad=True)
    S0 = N * m_ref
    D = N * m0 + S0
    H = torch.log(D) - (N * m1) / D - (S0 / D) * math.log(S0)
    Hn = (H / math.log(N + 1.0)).clamp(0.0, 1.0)
    if out_hw is not None and tuple(Hn.shape[-2:]) != tuple(out_hw):
        Hn = F.interpolate(Hn, size=out_hw, mode='bilinear', align_corners=False)
    return Hn


def effective_area(S, theta):
    """Eq. 17 -- A_eff = exp(H(p)), p_x = S_x 1[S_x > theta] / sum: the perplexity (effective support, in pixels)
    of the triaged saliency distribution. Equals the area when saliency is spread uniformly over it."""
    w = (S.float() * (S.float() > theta)).flatten(1)
    Z = w.sum(1, keepdim=True)
    p = w / Z.clamp_min(1e-12)
    H = -(p * torch.log(p.clamp_min(1e-12))).sum(1)
    return torch.where(Z[:, 0] > 0, torch.exp(H), torch.zeros_like(H))


def persist_saliency(S_list, delta, lam):
    """Eq. 11 -- S~_t = max( S_t , lam * shift_delta(S~_{t-1}) ): content moves by -delta per frame."""
    P = S_list[0]
    d = int(round(float(delta)))
    for Sj in S_list[1:]:
        sh = F.pad(P[..., d:], (0, d)) if 0 < d < P.shape[-1] else P
        P = torch.maximum(Sj, lam * sh)
    return P


# =====================================================================================
# 2. INNOVATION 2 -- Spatio-Temporal Velocity-Adaptive Tiling Factor
# =====================================================================================
#   Eq. 13  overlap         o(v) = d_max + rho * v * dt + m
#   Thm. 2  no-split        any defect of extent <= d_max with one salient pixel lies, with margin m/2,
#                           inside at least one planned tile
#   Eq. 15  exact count     N(s,o) = sum_j ceil((w_j - o)/(s - o)) * ceil((h_j - o)/(s - o))
#   Eq. 16  cost            C(s) = N(s,o) * (a s^2 + c0),   s* = argmin_{s <= s_M} C(s)
#   Eq. 17  tiling factor   T_f(t,v) = N(s*, o(v));   closed form  T_hat = ceil( (sqrt(A_eff) + o) / (s* - o) )^2,
#                           A_eff = exp(H(S~_t)) (perplexity of the triaged saliency)
#   Eq. 19  critical speed  delta* = [ (nu s - sqrt(A_eff)) / (1 + nu) - d_max - m ] / rho ,  nu = sqrt((D - t_fix) / t(s))
#   Eq. 20  deadline guard  greedy maximum saliency coverage, >= (1 - 1/e) of the optimum
class CostModel:
    """Per-tile latency t(s) = a s^2 + c0 and fixed per-frame cost t_fix (saliency + global pass)."""

    def __init__(self, a=2.0e-8, c0=2.0e-3, fixed=0.0):
        self.a, self.c0, self.fixed = a, c0, fixed

    def tile_time(self, s):
        return self.a * s * s + self.c0

    def total(self, s, n):
        return n * self.tile_time(s)

    def as_dict(self):
        return dict(a=self.a, c0=self.c0, fixed=self.fixed)


def local_limit(cfg, g):
    """Size hand-off (Eq. 21, v2.4): longest defect side [native px] below which the tiles are responsible.
    The global pass sees the frame at scale g, so a defect of side d appears there as g*d px; below split_px px the
    global detector cannot box it reliably and a native-resolution tile must. Capped by d_max."""
    if cfg.split_px and cfg.split_px > 0 and g < 1.0:
        return float(min(cfg.d_max, cfg.split_px / g))
    return float(cfg.d_max)


def overlap_px(delta, cfg, d_lim=None):
    """Eq. 13, rounded up to the planner grid: o = d_lim + rho*delta + m keeps every defect up to d_lim whole (Thm. 2)."""
    if cfg.overlap == 'fixed':
        return int(cfg.fixed_overlap)
    d = cfg.d_max if d_lim is None else d_lim
    # 'size' (ablation, v2.6): the defect-size and margin terms of Eq. 13 without the motion-blur term rho*delta
    o = d + (0.0 if cfg.overlap == 'size' else blur_len(float(delta), cfg)) + cfg.margin
    return int(math.ceil(o / cfg.plan_ds) * cfg.plan_ds)


def tiles_for_rect(X1, Y1, X2, Y2, s, o, H, W):
    """Tile grid of side s and overlap o covering [X1,X2] x [Y1,Y2]; clamping keeps Thm. 2 valid."""
    def axis(a, b, lim):
        n = 1 if b - a <= s else int(math.ceil((b - a - o) / float(s - o)))
        if n == 1:
            starts = [(a + b) / 2.0 - s / 2.0]
        else:
            starts = [a + i * (s - o) for i in range(n)]
        return [int(round(min(max(v, 0), max(lim - s, 0)))) for v in starts]
    return [(x, y, s) for x in axis(X1, X2, W) for y in axis(Y1, Y2, H)]


def plan_tiles(S_sal, sal_scale, H, W, delta, cfg, cost, theta=None, d_lim=None):
    """
    S_sal : (1,1,h,w) torch map that chooses the tiles, on the frame resized by sal_scale: the persisted DIBI saliency
            (triage='saliency') or the global pass's score map (triage='objectness', sal_scale = g / stride)
    H, W  : frame size in working px;  delta : inter-frame displacement in working px
    theta : threshold on S_sal (default cfg.theta_s);  d_lim : largest defect the tiles must keep whole (default d_max)
    returns dict(tiles=[(x0,y0,s)], s, o, T_f, T_hat, A_eff, n_cc, dropped, mass_cover, est_ms, d_lim)
    """
    ds = cfg.plan_ds
    theta = cfg.theta_s if theta is None else theta
    d_lim = cfg.d_max if d_lim is None else d_lim
    Hd, Wd = int(math.ceil(H / ds)), int(math.ceil(W / ds))
    S_plan = F.adaptive_max_pool2d(S_sal.float(), (Hd, Wd))[0, 0].cpu().numpy()
    A_eff = float(effective_area(S_sal, theta)[0]) / (sal_scale ** 2)
    info = dict(tiles=[], s=cfg.s_net, o=0, o_required=0, guarantee=True, T_f=0, T_hat=0, A_eff=A_eff, n_cc=0,
                dropped=0, mass_cover=1.0, est_ms=0.0, n_needed=0, d_lim=float(d_lim))
    s_max = max(cfg.s_net, cfg.tile_max or 0)
    if cfg.tiling == 'dense':
        o = min(overlap_px(delta, cfg, d_lim), s_max - 32)
        tiles = list(dict.fromkeys(tiles_for_rect(0, 0, W, H, s_max, o, H, W)))
        info.update(tiles=tiles, s=s_max, o=o, T_f=len(tiles), n_needed=len(tiles), est_ms=1e3 * cost.total(s_max, len(tiles)))
        return info
    o_req = overlap_px(delta, cfg, d_lim)
    o = min(o_req, s_max - 32)                                          # step s - o of at least 32 px
    info.update(o=o, o_required=o_req, guarantee=bool(o_req <= o or cfg.overlap == 'fixed'))
    mask = (S_plan > theta).astype(np.uint8)
    if mask.sum() == 0:
        return info
    r = int(math.ceil(o / ds)) + 1                                      # dilate by the overlap (Thm. 2)
    dil = cv2.dilate(mask, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    rects = [(x * ds, y * ds, min((x + w) * ds, W), min((y + h) * ds, H)) for x, y, w, h, _ in stats[1:n]]
    info['n_cc'] = len(rects)
    best = None
    for s in cfg.tile_sizes():
        if s <= o + 2 * ds:
            continue
        N = 0
        for (X1, Y1, X2, Y2) in rects:                                  # Eq. 15 (exact count)
            nx = 1 if X2 - X1 <= s else int(math.ceil((X2 - X1 - o) / float(s - o)))
            ny = 1 if Y2 - Y1 <= s else int(math.ceil((Y2 - Y1 - o) / float(s - o)))
            N += nx * ny
        c = cost.total(s, N)                                            # Eq. 16
        if best is None or c < best[0] * (1 - 1e-9) or (abs(c - best[0]) <= 1e-9 * best[0] and s > best[1]):
            best = (c, s, N)
    s_star = best[1] if best is not None else s_max
    tiles = []
    for (X1, Y1, X2, Y2) in rects:
        tiles += tiles_for_rect(X1, Y1, X2, Y2, s_star, o, H, W)
    tiles = list(dict.fromkeys(tiles))
    info.update(s=s_star, n_needed=len(tiles), T_hat=int(math.ceil((math.sqrt(A_eff) + o) / float(s_star - o)) ** 2))
    # ---- deadline guard (Eq. 20): greedy maximum coverage of saliency mass ------------------------
    budget = cfg.deadline_ms * 1e-3 - cost.fixed
    n_max = max(1, int(budget / cost.tile_time(s_star))) if budget > 0 else 1
    if cfg.enforce_deadline and len(tiles) > n_max:
        Wt = S_plan.copy()
        covered = np.zeros_like(Wt, dtype=bool)
        sl = lambda t: (slice(t[1] // ds, min((t[1] + t[2]) // ds + 1, Hd)), slice(t[0] // ds, min((t[0] + t[2]) // ds + 1, Wd)))
        chosen, remaining = [], list(tiles)
        for _ in range(n_max):
            gains = [float((Wt[sl(t)] * (~covered[sl(t)])).sum()) for t in remaining]
            k = int(np.argmax(gains))
            if gains[k] <= 0:
                break
            covered[sl(remaining[k])] = True
            chosen.append(remaining.pop(k))
        info['dropped'] = len(tiles) - len(chosen)
        info['mass_cover'] = float((Wt * covered).sum()) / (float(Wt.sum()) + 1e-9)
        tiles = chosen
    info.update(tiles=tiles, T_f=len(tiles), est_ms=1e3 * cost.total(s_star, len(tiles)))
    return info


def critical_delta(cfg, cost, A_eff, s=None, d_lim=None):
    """Prop. 4 / Eq. 19 -- largest inter-frame displacement [px/frame] that still meets the deadline."""
    s = s or cfg.s_net
    d_lim = cfg.d_max if d_lim is None else d_lim
    budget = cfg.deadline_ms * 1e-3 - cost.fixed
    if budget <= 0:
        return 0.0
    nu = math.sqrt(budget / cost.tile_time(s))
    val = (nu * s - math.sqrt(max(A_eff, 0.0))) / (1.0 + nu) - d_lim - cfg.margin
    return max(val, 0.0) / cfg.exposure


def estimate_delta(frames, max_side=1024):
    """Line speed from the frames themselves: median |dx| of phase correlation between consecutive frames."""
    T = frames.shape[0]
    if T < 2:
        return 0.0
    H, W = frames.shape[1:3]
    f = min(1.0, max_side / float(max(H, W)))
    prep = []
    for j in range(T):
        g = cv2.cvtColor((frames[j] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        if f < 1.0:
            g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        g = np.log(g + 5.0)
        g = g - cv2.GaussianBlur(g, (0, 0), 8)
        prep.append(g)
    win = cv2.createHanningWindow(prep[0].shape[::-1], cv2.CV_32F)
    est = []
    for j in range(1, T):
        (dx, dy), resp = cv2.phaseCorrelate(prep[j - 1], prep[j], win)
        if resp > 0.02:
            est.append(abs(dx) / f)
    return float(np.median(est)) if est else 0.0


# =====================================================================================
# 3. DYNAMIC-SCENE PHYSICS (Eq. 1): the same model drives training and test rendering
#    frame j shows the view window shifted by -(T-1-j)*delta; the LAST frame is aligned with the
#    annotation, so ground truth is identical across clean / dynamic / occluded test conditions.
# =====================================================================================
def motion_kernel(ell):
    if ell < 0.1:
        return None
    n = int(math.ceil(ell)) + 1
    n += (n % 2 == 0)
    idx = np.arange(n) - n // 2
    lo, hi = np.maximum(idx - 0.5, -ell / 2.0), np.minimum(idx + 0.5, ell / 2.0)
    w = np.clip(hi - lo, 0, None)
    return (w / w.sum()).astype(np.float32)[None, :]


def blur_h(img, ell):
    k = motion_kernel(ell)
    return img if k is None else cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT_101)


def illum_params(rng, cfg, T, Wc, Hc, scale, active):
    if not active:
        return None
    return dict(base=float(rng.uniform(0.6, 1.0)), amp=float(rng.uniform(0.0, cfg.illum_amp)),
                sigma=float(rng.uniform(*cfg.illum_sigma)) * math.hypot(Wc, Hc),
                cx0=float(rng.uniform(-0.2, 1.2)) * Wc, cy=float(rng.uniform(0.0, 1.0)) * Hc,
                sweep=float(rng.uniform(-0.1, 0.1)) * Wc,
                tx=float(rng.uniform(-cfg.illum_tilt, cfg.illum_tilt)),
                ty=float(rng.uniform(-cfg.illum_tilt, cfg.illum_tilt)),
                flick=1.0 + rng.uniform(-cfg.flicker, cfg.flicker, size=T))


def illum_field(Hc, Wc, p, j):
    if p is None:
        return None
    yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
    L = (p['base'] + p['amp'] * np.exp(-((xx - p['cx0'] - p['sweep'] * j) ** 2 + (yy - p['cy']) ** 2) / (2 * p['sigma'] ** 2))
         + p['tx'] * (xx / Wc - 0.5) + p['ty'] * (yy / Hc - 0.5))
    return np.clip(L * p['flick'][j], 0.2, 3.0).astype(np.float32)


def add_occluder(img, cx, cy, rx, ry, ell, bright, alpha):
    """Coolant droplet / specular glare (bright) or oil sheen (dark), smeared along the motion."""
    h, w = img.shape[:2]
    rxe = rx + ell / 2.0
    x0, x1 = int(max(cx - 2 * rxe, 0)), int(min(cx + 2 * rxe + 1, w))
    y0, y1 = int(max(cy - 2 * ry, 0)), int(min(cy + 2 * ry + 1, h))
    if x1 <= x0 or y1 <= y0:
        return img
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    r = np.sqrt(((xx - cx) / rxe) ** 2 + ((yy - cy) / ry) ** 2)
    m = (alpha / (1.0 + np.exp((r - 1.0) * 6.0)))[..., None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + (245.0 if bright else 12.0) * m
    return img


def render_sequence(view, boxes, x0, y0, Wc, Hc, T, delta, cfg, rng, degrade=True, occ=None):
    """
    view  : (Hv,Wv,3) uint8 image at the view scale; boxes in view px
    occ   : list of dicts {frame, cx_view, cy_view, rx, ry, bright, alpha} (positions in view coords)
    returns frames (T,3,Hc,Wc) float32 in [0,1], boxes in last-frame crop coords
    """
    ell = blur_len(delta, cfg) if degrade else 0.0
    p_ill = illum_params(rng, cfg, T, Wc, Hc, 1.0, degrade)
    noise = float(rng.uniform(0, cfg.noise_max)) if degrade else 0.0
    jit = rng.normal(0.0, cfg.jitter, size=T) if (degrade and delta > 0) else np.zeros(T)
    jit[-1] = 0.0
    frames = []
    for j in range(T):
        ox, oy = x0 - (T - 1 - j) * delta, y0 + jit[j]
        M = np.array([[1, 0, -ox], [0, 1, -oy]], dtype=np.float32)
        img = cv2.warpAffine(view, M, (Wc, Hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        if degrade:
            img = blur_h(img, ell)
            img = img * illum_field(Hc, Wc, p_ill, j)[..., None]
        for oc in (occ or []):
            if oc['frame'] == j:
                img = add_occluder(img, oc['cx'] - ox, oc['cy'] - oy, oc['rx'], oc['ry'], ell, oc['bright'], oc['alpha'])
        if noise > 0:
            img = img + rng.normal(0.0, noise, size=img.shape).astype(np.float32)
        frames.append(np.clip(img, 0, 255))
    fr = (np.stack(frames, 0) / 255.0).astype(np.float32).transpose(0, 3, 1, 2)
    b = np.asarray(boxes, np.float32).reshape(-1, 4).copy()
    if len(b):
        b[:, [0, 2]] -= x0
        b[:, [1, 3]] -= y0
    return fr, b, ell


def occluder_field(rng, cfg, x0, y0, Wc, Hc, T, last_only):
    """Transient occluders O_t scattered uniformly over the frame window, with sizes drawn independently of the
    defects, so that an occluder never tells the detector where a defect is."""
    n = int(rng.poisson(cfg.occ_density * Wc * Hc / 512.0 ** 2))
    out = []
    for _ in range(n):
        frame = T - 1 if (last_only or rng.random() < 0.6) else int(rng.integers(0, T))
        out.append(dict(frame=frame, cx=float(x0 + rng.uniform(0, Wc)), cy=float(y0 + rng.uniform(0, Hc)),
                        rx=float(rng.uniform(*cfg.occ_radius)), ry=float(rng.uniform(*cfg.occ_radius)),
                        bright=bool(rng.random() < 0.7), alpha=float(rng.uniform(0.75, 0.95))))
    return out


def clip_boxes(b, labels, Wc, Hc, min_vis=0.25, min_size=4.0, min_ignore_area=64.0):
    """Clip boxes to a training window. A defect cut by the window stays a positive (with its visible box) when at least
    min_vis of it is visible; a smaller visible remnant becomes an ignore region, so that part of a real defect is never
    trained as background. Returns (boxes, labels, ignore_boxes)."""
    z = np.zeros((0, 4), np.float32)
    if len(b) == 0:
        return z, np.zeros((0,), np.int64), z
    area0 = np.maximum(b[:, 2] - b[:, 0], 1e-6) * np.maximum(b[:, 3] - b[:, 1], 1e-6)
    c = b.copy()
    c[:, [0, 2]] = np.clip(c[:, [0, 2]], 0, Wc)
    c[:, [1, 3]] = np.clip(c[:, [1, 3]], 0, Hc)
    w1, h1 = np.maximum(c[:, 2] - c[:, 0], 0), np.maximum(c[:, 3] - c[:, 1], 0)
    vis = w1 * h1 / area0
    keep = (vis >= min_vis) & (w1 >= min_size) & (h1 >= min_size)
    ign = ~keep & (w1 * h1 >= min_ignore_area)
    return c[keep].astype(np.float32), np.asarray(labels)[keep].astype(np.int64), c[ign].astype(np.float32)


def test_rng(idx, cond, seed):
    return np.random.default_rng((1_000_003 * (idx + 1) + 7919 * {'clean': 1, 'dynamic': 2, 'dynamic_occ': 3}.get(cond, 4) + seed) % (2 ** 32))


def render_test_frame(world, boxes, cond, cfg, rng, delta=None):
    """Whole-frame test sequence. cond: 'clean' | 'dynamic' | 'dynamic_occ'."""
    H, W = world.shape[:2]
    T = cfg.seq_len
    if cond == 'clean':
        delta = 0.0
    elif delta is None:
        delta = float(rng.uniform(0.1, 1.0) * cfg.delta_max)
    occ, occ_flags, ob = [], np.zeros(len(boxes), bool), []
    if cond == 'dynamic_occ':                                        # occluders on the newest frame only
        occ = occluder_field(rng, cfg, 0, 0, W, H, T, last_only=True)
        k = int(min(max(getattr(cfg, 'occ_frames', 1), 1), T))     # persisting occlusion: same occluders on k frames
        occ = occ + [dict(o, frame=T - 1 - j) for j in range(1, k) for o in occ]
        rxe = blur_len(delta, cfg) / 2.0                             # occluders are smeared along the motion
        bx = np.asarray(boxes, np.float32).reshape(-1, 4)
        cx, cy = (bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2
        for oc in occ:                                               # a defect is occluded when its centre is covered
            occ_flags |= ((cx - oc['cx']) / (oc['rx'] + rxe)) ** 2 + ((cy - oc['cy']) / oc['ry']) ** 2 <= 1.0
            ob.append([oc['cx'] - oc['rx'] - rxe, oc['cy'] - oc['ry'], oc['cx'] + oc['rx'] + rxe, oc['cy'] + oc['ry']])
    fr, b, ell = render_sequence(world, boxes, 0, 0, W, H, T, delta, cfg, rng, degrade=(cond != 'clean'), occ=occ)
    return dict(frames=fr, boxes=b, delta=float(delta), ell=float(ell), occ_flags=occ_flags,
                bg_occ=np.asarray(ob, np.float32).reshape(-1, 4))


def box_iou_np(a, b):
    """IoU matrix between (N,4) and (M,4) xyxy arrays."""
    a = np.asarray(a, np.float32).reshape(-1, 4); b = np.asarray(b, np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


# =====================================================================================
# 4. DATA
# =====================================================================================
PAD_VALUE = 114


def load_world(sample, cfg):
    img = cv2.imread(sample['img'], cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(sample['img'])
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes = np.asarray(sample['boxes'], dtype=np.float32).reshape(-1, 4).copy()
    labels = np.asarray(sample['labels'], dtype=np.int64).reshape(-1).copy()
    if cfg.upscale != 1.0:
        img = cv2.resize(img, None, fx=cfg.upscale, fy=cfg.upscale, interpolation=cv2.INTER_CUBIC)
        boxes *= cfg.upscale
    return img, boxes, labels


def global_scale(H, W, cfg):
    """View scale g of the global pass (1 when the frame already fits one tile)."""
    return min(1.0, cfg.s_net / float(max(H, W)))


def _origin(b0, b1, S, lo_lim, hi_lim, rng, m=4.0):
    if (b1 - b0) + 2 * m <= S:
        lo, hi = b1 - S + m, b0 - m
    else:
        c = (b0 + b1) / 2.0
        lo, hi = c - 0.75 * S, c - 0.25 * S
    lo, hi = max(lo, lo_lim), min(hi, hi_lim)
    return float(np.clip((lo + hi) / 2.0, lo_lim, hi_lim)) if lo > hi else float(rng.uniform(lo, hi))


def rot90_world(world, boxes, k):
    """Rotate the image by k * 90 degrees counter-clockwise and move the boxes with it."""
    for _ in range(k % 4):
        H, W = world.shape[:2]
        world = np.rot90(world)
        if len(boxes):
            boxes = np.stack([boxes[:, 1], W - boxes[:, 2], boxes[:, 3], W - boxes[:, 0]], 1).astype(np.float32)
    return np.ascontiguousarray(world), boxes


class DynamicTileDataset(Dataset):
    """Training samples: T-frame S x S sequences rendered from the native (local view) or resized (global view) image,
    or from a four-image mosaic (Bochkovskiy et al., 2020) for single-pass datasets."""

    def __init__(self, samples, cfg):
        self.samples, self.cfg = samples, cfg

    def __len__(self):
        return len(self.samples) * self.cfg.tiles_per_image

    def _load_aug(self, idx, rng):
        cfg = self.cfg
        world, boxes, labels = load_world(self.samples[idx % len(self.samples)], cfg)
        H, W = world.shape[:2]
        if rng.random() < 0.5:
            world = world[:, ::-1]
            if len(boxes): boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
        if rng.random() < 0.5:
            world = world[::-1]
            if len(boxes): boxes[:, [1, 3]] = H - boxes[:, [3, 1]]
        world = np.ascontiguousarray(world)
        if cfg.p_rot90 > 0 and rng.random() < cfg.p_rot90:
            world, boxes = rot90_world(world, boxes, int(rng.integers(1, 4)))
        return world, boxes, labels

    def _mosaic(self, i, rng):
        S = self.cfg.s_net
        canvas = np.full((2 * S, 2 * S, 3), PAD_VALUE, np.uint8)
        xc, yc = int(rng.uniform(0.5 * S, 1.5 * S)), int(rng.uniform(0.5 * S, 1.5 * S))
        idxs = [i] + [int(v) for v in rng.integers(0, len(self.samples), 3)]
        all_b, all_l = [], []
        for q, idx in enumerate(idxs):
            w_, b_, l_ = self._load_aug(idx, rng)
            sc = float(rng.uniform(0.5, 1.0)) * S / float(max(w_.shape[:2]))
            w_ = cv2.resize(w_, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            b_ = b_ * sc
            h, w = w_.shape[:2]
            if q == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b = w - (x2a - x1a), h - (y2a - y1a)
            elif q == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, 2 * S), yc
                x1b, y1b = 0, h - (y2a - y1a)
            elif q == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(yc + h, 2 * S)
                x1b, y1b = w - (x2a - x1a), 0
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, 2 * S), min(yc + h, 2 * S)
                x1b, y1b = 0, 0
            canvas[y1a:y2a, x1a:x2a] = w_[y1b:y1b + (y2a - y1a), x1b:x1b + (x2a - x1a)]
            if len(b_):
                b_ = b_ + np.array([x1a - x1b, y1a - y1b, x1a - x1b, y1a - y1b], np.float32)
                c = b_.copy()
                c[:, [0, 2]] = np.clip(c[:, [0, 2]], x1a, x2a); c[:, [1, 3]] = np.clip(c[:, [1, 3]], y1a, y2a)
                a0 = np.maximum((b_[:, 2] - b_[:, 0]) * (b_[:, 3] - b_[:, 1]), 1e-6)
                a1 = np.maximum(c[:, 2] - c[:, 0], 0) * np.maximum(c[:, 3] - c[:, 1], 0)
                keep = (a1 / a0 >= 0.4) & ((c[:, 2] - c[:, 0]) >= 4) & ((c[:, 3] - c[:, 1]) >= 4)
                all_b.append(c[keep]); all_l.append(np.asarray(l_)[keep])
        boxes = np.concatenate(all_b, 0).astype(np.float32) if all_b else np.zeros((0, 4), np.float32)
        labels = np.concatenate(all_l, 0).astype(np.int64) if all_l else np.zeros((0,), np.int64)
        return canvas, boxes, labels, (xc, yc)

    def __getitem__(self, i):
        cfg = self.cfg
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
        T, S = cfg.seq_len, cfg.s_net
        if cfg.p_mosaic > 0 and rng.random() < cfg.p_mosaic:
            world, boxes, labels, (xc, yc) = self._mosaic(i, rng)
            Hv, Wv = world.shape[:2]
            sv = 1.0
            local = False
            x0 = float(np.clip(xc - S / 2 + rng.uniform(-S / 4, S / 4), 0, Wv - S))
            y0 = float(np.clip(yc - S / 2 + rng.uniform(-S / 4, S / 4), 0, Hv - S))
        else:
            world, boxes, labels = self._load_aug(i, rng)
            H, W = world.shape[:2]
            g = global_scale(H, W, cfg)
            only_large = len(boxes) > 0 and bool(np.all(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) > 0.9 * S))
            if g < 1.0 and (only_large or rng.random() < cfg.p_global):
                sv = g                                                   # global view (always, if no defect fits a tile)
            else:
                sv = float(rng.uniform(1 - cfg.scale_jitter, 1 + cfg.scale_jitter))
            if abs(sv - 1.0) > 1e-3:
                world = cv2.resize(world, None, fx=sv, fy=sv, interpolation=cv2.INTER_AREA if sv < 1 else cv2.INTER_LINEAR)
                boxes = boxes * sv
            Hv, Wv = world.shape[:2]
            if Hv < S or Wv < S:
                world = cv2.copyMakeBorder(world, 0, max(S - Hv, 0), 0, max(S - Wv, 0), cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
                Hv, Wv = world.shape[:2]
            local = g < 1.0 and sv != g                                  # native-resolution tile of a large frame
            fit = boxes[np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) <= 0.9 * S] \
                if (local and len(boxes)) else boxes                     # centre tiles on defects a tile can hold
            if len(fit) > 0 and rng.random() < cfg.p_pos_tile:
                b = fit[int(rng.integers(len(fit)))]
                x0, y0 = _origin(b[0], b[2], S, 0.0, Wv - S, rng), _origin(b[1], b[3], S, 0.0, Hv - S, rng)
            else:
                x0, y0 = float(rng.uniform(0, Wv - S)), float(rng.uniform(0, Hv - S))
        x0, y0 = float(round(x0)), float(round(y0))
        delta_nat = 0.0 if rng.random() < cfg.static_prob else float(rng.uniform(0.1, 1.0) * cfg.delta_max)
        delta = delta_nat * sv
        occ = occluder_field(rng, cfg, x0, y0, S, S, T, last_only=False) if rng.random() < cfg.occ_prob else []   # O_t (Eq. 1)
        fr, b, ell = render_sequence(world, boxes, x0, y0, S, S, T, delta, cfg, rng, degrade=bool(delta > 0 or rng.random() < 0.5), occ=occ)
        # A tile of a large frame is trained only on what it answers for at inference: defects it holds whole (Theorem 2).
        # A defect it cuts is ignored -- neither positive nor background; the global view or another tile reports it.
        b, lab, ign = clip_boxes(b, labels, S, S, min_vis=0.95 if local else 0.5)
        return dict(frames=torch.from_numpy(np.ascontiguousarray(fr)), boxes=torch.from_numpy(b),
                    labels=torch.from_numpy(lab), ignore=torch.from_numpy(ign), delta=float(delta), ell=float(ell))


def collate(batch):
    return dict(frames=torch.stack([b['frames'] for b in batch], 0),
                boxes=[b['boxes'] for b in batch], labels=[b['labels'] for b in batch], ignore=[b['ignore'] for b in batch],
                delta=torch.tensor([b['delta'] for b in batch], dtype=torch.float32),
                ell=torch.tensor([b['ell'] for b in batch], dtype=torch.float32))


def to_gray(frames):
    w = torch.tensor([0.299, 0.587, 0.114], device=frames.device, dtype=frames.dtype).view(*([1] * (frames.dim() - 3)), 3, 1, 1)
    return (frames * w).sum(-3, keepdim=True)


@torch.no_grad()
def compute_Hn(dibi, frames, ell, cfg):
    """frames (B,T,3,H,W), ell (B,) -> H_norm at feature resolution (B,T,1,h,w)  (Eq. 12)."""
    B, T, _, H, W = frames.shape
    h, w = int(math.ceil(H / cfg.stride)), int(math.ceil(W / cfg.stride))
    if not cfg.use_entropy:
        return frames.new_zeros(B, T, 1, h, w)
    g = to_gray(frames.reshape(B * T, 3, H, W))
    sal = dibi(g, ell.reshape(-1).repeat_interleave(T))['S']
    return saliency_entropy_map(sal, cfg.ent_window, cfg.stride, cfg.ent_mref, out_hw=(h, w)).reshape(B, T, 1, h, w)


# =====================================================================================
# 5. MODEL: backbone -> Innovation 3 (recurrent Kalman fusion) -> heads -> Innovation 4
# =====================================================================================
import torchvision
from torchvision.ops import batched_nms
import torchvision.models as tvm


def warp_features(x, flow):
    """Backward bilinear warp out(p) = x(p + flow(p)); also returns the in-view mask."""
    B, _, h, w = x.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                            torch.arange(w, device=x.device, dtype=x.dtype), indexing='ij')
    gx = 2.0 * (xs[None] + flow[:, 0]) / max(w - 1, 1) - 1.0
    gy = 2.0 * (ys[None] + flow[:, 1]) / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], -1)
    out = F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    valid = F.grid_sample(torch.ones_like(x[:, :1]), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    return out, valid


_BACKBONES = {
    'resnet18': ('resnet18', 'ResNet18_Weights', (128, 256, 512)),
    'resnet34': ('resnet34', 'ResNet34_Weights', (128, 256, 512)),
    'resnet50': ('resnet50', 'ResNet50_Weights', (512, 1024, 2048)),
}


class Backbone(nn.Module):
    """ImageNet ResNet with a feature pyramid (Lin et al., 2017): levels P3, P4, P5 at strides 8, 16, 32."""

    def __init__(self, C=128, name='resnet34', pretrained=True):
        super().__init__()
        fn, wname, chans = _BACKBONES[name]
        r, self.pretrained_ok = None, False
        if pretrained:
            try:
                r = getattr(tvm, fn)(weights=getattr(tvm, wname).DEFAULT)
                self.pretrained_ok = True
            except Exception as e:
                warnings.warn("ImageNet weights unavailable (%s); training the backbone from scratch." % str(e)[:60])
        if r is None:
            r = getattr(tvm, fn)(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2)
        self.layer3, self.layer4 = r.layer3, r.layer4
        self.lat = nn.ModuleList([nn.Conv2d(c, C, 1) for c in chans])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.GroupNorm(16, C), nn.ReLU(True)) for _ in chans])
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        if self.pretrained_ok:                       # frozen BN statistics: batches are small
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def forward(self, x):
        c3 = self.stem((x - self.mean) / self.std)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        p5 = self.lat[2](c5)
        p4 = self.lat[1](c4) + F.interpolate(p5, size=c4.shape[-2:], mode='nearest')
        p3 = self.lat[0](c3) + F.interpolate(p4, size=c3.shape[-2:], mode='nearest')
        return [self.smooth[0](p3), self.smooth[1](p4), self.smooth[2](p5)]


class VelocityWarp(nn.Module):
    """Eq. 23: phi_t = (delta_t / stride, 0) + r_max * tanh(psi([f_t, h_{t-1}]))  (velocity prior + bounded residual)."""

    def __init__(self, C, r_max):
        super().__init__()
        self.r_max = r_max
        self.res = nn.Sequential(nn.Conv2d(2 * C, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 2, 3, padding=1))
        nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)

    def forward(self, f_cur, h_prev, d_cells):
        B, _, h, w = f_cur.shape
        base = torch.zeros(B, 2, h, w, device=f_cur.device, dtype=f_cur.dtype)
        base[:, 0] = d_cells.view(B, 1, 1)
        return base + torch.tanh(self.res(torch.cat([f_cur, h_prev], 1))) * self.r_max


class RecurrentKalmanFusion(nn.Module):
    """
    Innovation 3 -- per-location linear-Gaussian state-space model on RMS-normalised features (Eq. 22):
        f*_t = W_phi_t( f*_{t-1} ) + w_t ,  w_t ~ N(0, q)        f_t = f*_t + n_t ,  n_t ~ N(0, s_t^2)
    Recursion (Eq. 24):
        P-_t = W(P_{t-1}) + q ,   K_t = P-_t / (P-_t + s_t^2)
        h_t  = W(h_{t-1}) + K_t ( f_t - W(h_{t-1}) ) ,   P_t = (1 - K_t) P-_t      ->  1/P_t = 1/P-_t + 1/s_t^2
    s_t^2 = exp(softclamp(psi_s([f_t, H_norm,t]))) is the learned aleatoric observation variance.
    L_ST (Eq. 26) = Gaussian NLL of the innovations nu_t = f_t - W(h_{t-1}) with variance P-_t + s_t^2.
    """

    def __init__(self, cfg, C):
        super().__init__()
        self.cfg = cfg
        self.warp = VelocityWarp(C, cfg.max_resid_flow)
        self.var_net = nn.Sequential(nn.Conv2d(C + 1, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 1, 1))
        nn.init.normal_(self.var_net[-1].weight, std=1e-3)
        nn.init.constant_(self.var_net[-1].bias, math.log(0.1))
        self.log_q = nn.Parameter(torch.tensor(math.log(0.02)))
        self.lo, self.hi = math.log(cfg.var_lo), math.log(cfg.var_hi)
        if cfg.temporal == 'concat':
            self.concat = nn.Sequential(nn.Conv2d(2 * C, C, 3, padding=1), nn.GroupNorm(16, C), nn.ReLU(True))

    def obs_var(self, f, Hn):
        return torch.exp(soft_clamp(self.var_net(torch.cat([f, Hn], 1)), self.lo, self.hi))

    def forward(self, feats, Hn, d_cells):
        cfg = self.cfg
        B, T = feats.shape[:2]
        feats = feats / torch.sqrt(feats.pow(2).mean((2, 3, 4), keepdim=True) + 1e-6)   # scale-free state space
        var = [self.obs_var(feats[:, t], Hn[:, t]) for t in range(T)]
        zero = feats.new_zeros(())
        if cfg.temporal == 'none' or T == 1:
            return feats[:, -1], var[-1], zero, None
        if cfg.temporal == 'concat':
            return self.concat(torch.cat([feats[:, -1], feats[:, -2]], 1)), var[-1], zero, None
        q = torch.exp(self.log_q.clamp(-8.0, 0.0))
        h, P = feats[:, 0], var[0]
        nll, gains = zero, []
        for t in range(1, T):
            f = feats[:, t]
            flow = self.warp(f, h, d_cells)
            h_w, valid = warp_features(h, flow)
            P_w, _ = warp_features(P, flow)
            ok = (valid > 0.5).to(P.dtype)
            P_pred = ok * P_w + (1 - ok) * cfg.var_hi + q
            s2 = var[t]
            K = P_pred / (P_pred + s2)
            S_tot = P_pred + s2
            nu2 = (f - h_w).pow(2).mean(1, keepdim=True)
            nll = nll + (ok * 0.5 * (nu2 / S_tot + torch.log(S_tot))).sum() / ok.sum().clamp_min(1.0)
            h = h_w + K * (f - h_w)
            P = (1 - K) * P_pred
            gains.append(K)
        return h, P, nll / (T - 1), gains


class Detector(nn.Module):
    """Backbone + FPN -> Innovation 3 on every pyramid level -> shared heads -> Innovation 4 on every level."""

    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        C, K, L = cfg.feat_ch, len(cfg.classes), len(cfg.strides)
        self.backbone = Backbone(C, cfg.backbone, cfg.pretrained)
        self.fusion = nn.ModuleList([RecurrentKalmanFusion(cfg, C) for _ in range(L)])
        self.tower = nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.GroupNorm(16, C), nn.ReLU(True),
                                   nn.Conv2d(C, C, 3, padding=1), nn.GroupNorm(16, C), nn.ReLU(True))
        self.cls_head = nn.Conv2d(C, K, 3, padding=1)
        self.box_head = nn.Conv2d(C, 4, 3, padding=1)
        self.qual_head = nn.Conv2d(C, 1, 3, padding=1)
        nn.init.normal_(self.cls_head.weight, std=0.01)
        nn.init.constant_(self.cls_head.bias, -math.log((1 - 0.01) / 0.01))
        nn.init.normal_(self.box_head.weight, std=0.01); nn.init.zeros_(self.box_head.bias)
        nn.init.normal_(self.qual_head.weight, std=0.01); nn.init.zeros_(self.qual_head.bias)
        # Innovation 4 scalars, one per pyramid level (delta-method Jacobian norms, Eq. 27):
        #   log s2_box = c_box[l] + log P_l,  log s2_cls = c_cls[l] + log P_l;  prior mean mu = b + softplus(a) H_norm (Eq. 31)
        self.c_box = nn.Parameter(torch.full((L,), 2.5))       # sigma^2_box ~ 1 at initialisation
        self.c_cls = nn.Parameter(torch.zeros(L))
        self.a_raw = nn.Parameter(torch.tensor(0.0))
        self.b_prior = nn.Parameter(torch.tensor(0.0))
        self.dibi = DIBISaliency(cfg)

    def a_ent(self):
        return F.softplus(self.a_raw)

    def cell_vars(self, P, l=0):
        """Eq. 27 -- variance propagation from the fused posterior P of level l (delta method), smoothly bounded."""
        c = self.cfg
        logP = torch.log(P.clamp_min(1e-8))
        s_box = torch.exp(soft_clamp(self.c_box[l] + logP, math.log(c.sbox_lo), math.log(c.sbox_hi)))
        s_cls = torch.exp(soft_clamp(self.c_cls[l] + logP, math.log(c.scls_lo), math.log(c.scls_hi)))
        return s_box, s_cls

    def _features(self, x, B, T):
        cfg = self.cfg
        amp = dict(device_type=x.device.type, enabled=(cfg.amp and x.device.type == 'cuda'))
        if self.training and cfg.tbptt and T > 1:
            # truncated back-propagation through time: earlier frames enter the filter without backbone gradients
            xs = x.reshape(B, T, *x.shape[1:])
            with torch.no_grad(), torch.autocast(**amp):
                early = self.backbone(xs[:, :-1].flatten(0, 1))
            with torch.autocast(**amp):
                last = self.backbone(xs[:, -1])
            return [torch.cat([e.float().reshape(B, T - 1, *e.shape[1:]), l.float()[:, None]], 1) for e, l in zip(early, last)]
        with torch.autocast(**amp):
            feats = self.backbone(x)
        return [f.float().reshape(B, T, *f.shape[1:]) for f in feats]

    def forward(self, frames, deltas, Hn):
        """frames (B,T,3,H,W) in [0,1]; deltas (B,) px/frame at this view; Hn (B,T,1,h,w) at stride cfg.stride."""
        cfg = self.cfg
        B, T, _, H, W = frames.shape
        feats = self._features(frames.reshape(B * T, 3, H, W), B, T)
        out = dict(cls=[], box=[], qual=[], P=[], Hn_last=[], strides=list(cfg.strides))
        nll = feats[0].new_zeros(())
        for l, (f, s) in enumerate(zip(feats, cfg.strides)):
            Hl = F.adaptive_avg_pool2d(Hn.flatten(0, 1), f.shape[-2:]).reshape(B, T, 1, *f.shape[-2:]) \
                if Hn.shape[-2:] != f.shape[-2:] else Hn
            fused, P, n_l, _ = self.fusion[l](f, Hl.to(f.dtype), deltas.to(f.device) / s)
            z = self.tower(fused)
            out['cls'].append(self.cls_head(z)); out['box'].append(self.box_head(z)); out['qual'].append(self.qual_head(z))
            out['P'].append(P); out['Hn_last'].append(Hl[:, -1])
            nll = nll + n_l
        out['nll'] = nll / len(feats)
        return out

    @torch.no_grad()
    def infer(self, frames, deltas, ell, return_out=False):
        """Detections on a batch of (tile or whole-frame) sequences, coordinates in the input's pixels."""
        Hn = compute_Hn(self.dibi, frames, ell, self.cfg)
        out = self(frames, deltas, Hn)
        dets = decode_detections(self, out, self.cfg)
        return (dets, out) if return_out else dets


class ModelEMA:
    """Exponential moving average of the weights (Polyak averaging) with the usual warm-up of the decay."""

    def __init__(self, model, decay=0.9998, tau=2000.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# =====================================================================================
# 6. INNOVATION 4 -- UG-AL: Uncertainty-Guided Aleatoric Loss & Hard-Negative Suppression
# =====================================================================================
#   Eq. 27  s2_box = e^{c_box} P_T ,  s2_cls = e^{c_cls} P_T            (variance propagated from Innovation 3)
#   Eq. 28  L_box  = ||r||^2 / (2 s2_box) + (d/2) log s2_box ,  d = 4    (heteroscedastic Gaussian NLL)
#   Eq. 29  z~     = kappa(s2_cls) z ,  kappa = (1 + pi s2_cls / 8)^(-1/2) (probit / MacKay tempering) -> focal loss
#   Eq. 31  L_prior = (log s2_box - b - softplus(a) H_norm)^2 / (2 tau^2)  (entropy-informed hierarchical prior)
#   Eq. 32  L_USG  = L_focal(z~) + lam_box L_box + lam_giou L_GIoU + lam_prior L_prior + lam_st L_ST
def mackay_kappa(var):
    return torch.rsqrt(1.0 + math.pi * var / 8.0)


def level_of(side, ranges):
    for l in range(len(ranges) - 1):
        if ranges[l] <= side < ranges[l + 1]:
            return l
    return len(ranges) - 2


def build_targets(boxes_list, labels_list, shapes, cfg, K, device, ignore_list=None):
    """Scale-aware assignment over the pyramid. A box goes to the level whose range holds its larger side; its positives
    are the cells inside the box within center_radius * stride of its centre (centre sampling as in FCOS), always
    including the centre cell. A cell claimed by two boxes goes to the smaller box."""
    B, strides = len(boxes_list), cfg.strides
    tg = [dict(cls=np.zeros((B, K, h, w), np.float32), box=np.zeros((B, 4, h, w), np.float32),
               gt=np.zeros((B, 4, h, w), np.float32), pos=np.zeros((B, h, w), bool),
               area=np.full((B, h, w), np.inf, np.float32)) for (h, w) in shapes]
    r = cfg.center_radius
    for b in range(B):
        bx = boxes_list[b].cpu().numpy() if torch.is_tensor(boxes_list[b]) else np.asarray(boxes_list[b])
        lb = labels_list[b].cpu().numpy() if torch.is_tensor(labels_list[b]) else np.asarray(labels_list[b])
        for (x1, y1, x2, y2), lab in zip(bx.reshape(-1, 4), lb.reshape(-1)):
            bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            l = level_of(max(bw, bh), cfg.level_ranges)
            s, (h, w), t = strides[l], shapes[l], tg[l]
            def cells(c, a, z, n):
                lo, hi = max(a, c - r * s), min(z, c + r * s)
                i0, i1 = int(math.ceil(lo / s - 0.5)), int(math.floor(hi / s - 0.5))
                g = int(min(max(c // s, 0), n - 1))
                return np.array(sorted(set(range(max(i0, 0), min(i1, n - 1) + 1)) | {g}), np.int64)
            yy, xx = np.meshgrid(cells(cy, y1, y2, h), cells(cx, x1, x2, w), indexing='ij')
            yy, xx = yy.reshape(-1), xx.reshape(-1)
            upd = bw * bh < t['area'][b, yy, xx]
            yy, xx = yy[upd], xx[upd]
            if len(yy) == 0:
                continue
            t['area'][b, yy, xx] = bw * bh
            t['pos'][b, yy, xx] = True
            t['cls'][b, :, yy, xx] = 0.0
            t['cls'][b, int(lab), yy, xx] = 1.0
            t['box'][b, :, yy, xx] = np.stack([cx / s - xx, cy / s - yy, np.full(len(xx), math.log(bw / s)),
                                               np.full(len(xx), math.log(bh / s))], 1)
            t['gt'][b, :, yy, xx] = np.array([x1, y1, x2, y2], np.float32)[None]
    for t in tg:
        t['ign'] = np.zeros_like(t['pos'])
    for b in range(B if ignore_list is not None else 0):           # cells inside cut-off defect remnants: no negative loss
        ib = ignore_list[b].cpu().numpy() if torch.is_tensor(ignore_list[b]) else np.asarray(ignore_list[b])
        for (x1, y1, x2, y2) in ib.reshape(-1, 4):
            for s, (h, w), t in zip(strides, shapes, tg):
                i0, i1 = max(int(math.ceil(x1 / s - 0.5)), 0), min(int(math.floor(x2 / s - 0.5)), w - 1)
                j0, j1 = max(int(math.ceil(y1 / s - 0.5)), 0), min(int(math.floor(y2 / s - 0.5)), h - 1)
                if i1 >= i0 and j1 >= j0:
                    t['ign'][b, j0:j1 + 1, i0:i1 + 1] = True
    f = lambda a: torch.from_numpy(a).to(device)
    return [dict(cls=f(t['cls']), box=f(t['box']), gt=f(t['gt']), pos=f(t['pos']), ign=f(t['ign'] & ~t['pos'])) for t in tg]


def decode_boxes(box, stride):
    B, _, h, w = box.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=box.device, dtype=box.dtype),
                            torch.arange(w, device=box.device, dtype=box.dtype), indexing='ij')
    cx, cy = (xs[None] + box[:, 0]) * stride, (ys[None] + box[:, 1]) * stride
    bw, bh = stride * torch.exp(box[:, 2].clamp(-4, 7)), stride * torch.exp(box[:, 3].clamp(-4, 7))
    return torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def _iou_giou(p, g):
    ix1, iy1 = torch.max(p[:, 0], g[:, 0]), torch.max(p[:, 1], g[:, 1])
    ix2, iy2 = torch.min(p[:, 2], g[:, 2]), torch.min(p[:, 3], g[:, 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    ap = (p[:, 2] - p[:, 0]).clamp(min=0) * (p[:, 3] - p[:, 1]).clamp(min=0)
    ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    union = ap + ag - inter + 1e-7
    iou = inter / union
    carea = (torch.max(p[:, 2], g[:, 2]) - torch.min(p[:, 0], g[:, 0])) * (torch.max(p[:, 3], g[:, 3]) - torch.min(p[:, 1], g[:, 1])) + 1e-7
    return iou, iou - (carea - union) / carea


def giou_loss(p, g):
    return 1.0 - _iou_giou(p, g)[1]


def compute_loss(model, out, boxes, labels, cfg, ignore=None):
    K = out['cls'][0].shape[1]
    dev = out['cls'][0].device
    tg = build_targets(boxes, labels, [c.shape[-2:] for c in out['cls']], cfg, K, dev, ignore)
    n_pos = max(int(sum(t['pos'].sum().item() for t in tg)), 1)
    focal, prior_sq, prior_n = 0.0, 0.0, 0
    pb, tb, dec, gtp, sb, ql = [], [], [], [], [], []
    for l, t in enumerate(tg):
        cls, box, qual, P = out['cls'][l], out['box'][l], out['qual'][l], out['P'][l]
        if cfg.ugal:
            s_box, s_cls = model.cell_vars(P, l)
            z = cls * mackay_kappa(s_cls)                               # Eq. 29
        else:
            z = cls
        p = torch.sigmoid(z)
        ce = F.binary_cross_entropy_with_logits(z, t['cls'], reduction='none')
        p_t = p * t['cls'] + (1 - p) * (1 - t['cls'])
        a_t = cfg.alpha_focal * t['cls'] + (1 - cfg.alpha_focal) * (1 - t['cls'])
        focal = focal + (a_t * (1 - p_t) ** cfg.gamma_focal * ce * (~t['ign']).unsqueeze(1).to(ce.dtype)).sum()
        if cfg.ugal:
            mu = model.b_prior + model.a_ent() * out['Hn_last'][l]        # Eq. 31
            prior_sq = prior_sq + ((torch.log(s_box) - mu) ** 2).sum()
            prior_n += s_box.numel()
        pos = t['pos']
        if pos.any():
            pb.append(box.permute(0, 2, 3, 1)[pos]); tb.append(t['box'].permute(0, 2, 3, 1)[pos])
            dec.append(decode_boxes(box, cfg.strides[l]).permute(0, 2, 3, 1)[pos])
            gtp.append(t['gt'].permute(0, 2, 3, 1)[pos]); ql.append(qual.permute(0, 2, 3, 1)[pos][:, 0])
            if cfg.ugal:
                sb.append(s_box.permute(0, 2, 3, 1)[pos])
    L_cls = focal / n_pos
    total, parts = L_cls, dict(cls=float(L_cls.detach()))
    if pb:
        pb, tb, dec, gtp, ql = torch.cat(pb), torch.cat(tb), torch.cat(dec), torch.cat(gtp), torch.cat(ql)
        iou, giou = _iou_giou(dec, gtp)
        L_giou = (1.0 - giou).mean()
        if cfg.ugal:
            sb = torch.cat(sb)
            nll_box = ((pb - tb) ** 2).sum(-1, keepdim=True) / (2 * sb) + 2.0 * torch.log(sb)       # Eq. 28, d = 4
            if cfg.beta_nll > 0:          # beta-NLL: stops the NLL from down-weighting the mean fit of hard boxes
                nll_box = sb.detach() ** cfg.beta_nll * nll_box
            L_box = nll_box.mean()
        else:
            L_box = F.smooth_l1_loss(pb, tb, reduction='none').sum(-1).mean()
        total = total + cfg.lam_box * L_box + cfg.lam_giou * L_giou
        parts['box'], parts['giou'] = float(L_box.detach()), float(L_giou.detach())
        if cfg.quality:
            L_q = F.binary_cross_entropy_with_logits(ql, iou.detach().clamp(0, 1))
            total = total + cfg.lam_q * L_q
            parts['qual'] = float(L_q.detach())
    if cfg.ugal and prior_n:
        L_prior = prior_sq / prior_n / (2 * cfg.tau_prior ** 2)
        total = total + cfg.lam_prior * L_prior
        parts['prior'] = float(L_prior.detach())
    if cfg.temporal == 'kalman':
        total = total + cfg.lam_st * out['nll']                           # Eq. 26 (Innovation 3)
        parts['st'] = float(out['nll'].detach())
    parts['total'] = float(total.detach())
    return total, parts


def nms_vote(boxes, scores, labels, svar, cfg):
    """Class-wise NMS; with cfg.vote each kept box becomes the average of its overlapping same-class candidates,
    weighted by exp(-(1 - IoU)^2 / sigma_t) / sigma^2_box (variance voting, He et al., 2019) using UG-AL's sigma^2_box."""
    if len(scores) == 0:
        return boxes, torch.zeros(0, dtype=torch.long, device=boxes.device)
    keep = batched_nms(boxes, scores, labels, cfg.nms_iou)
    kb = boxes[keep]
    if cfg.vote:
        iou = torchvision.ops.box_iou(kb, boxes)
        m = (labels[keep][:, None] == labels[None, :]) & (iou > 0.3)
        w = torch.exp(-(1 - iou) ** 2 / cfg.vote_sigma) / svar[None, :].clamp_min(1e-4) * m
        kb = (w[..., None] * boxes[None]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-12)
    return kb, keep


@torch.no_grad()
def decode_detections(model, out, cfg, topk=1000):
    B = out['cls'][0].shape[0]
    per = [[] for _ in range(B)]
    for l, s in enumerate(out['strides']):
        cls, box, qual, P = out['cls'][l], out['box'][l], out['qual'][l], out['P'][l]
        s_box, s_cls = model.cell_vars(P, l)
        post = torch.sigmoid(cls * mackay_kappa(s_cls)) if (cfg.ugal and cfg.score_temper) else torch.sigmoid(cls)   # posterior predictive
        rank = torch.sqrt(post * torch.sigmoid(qual)) if cfg.quality else post                # ranking score
        _, K, h, w = rank.shape
        xyxy = decode_boxes(box, s)
        for b in range(B):
            sc, idx = rank[b].reshape(-1).topk(min(topk, K * h * w))
            keep = sc > cfg.score_thr
            sc, idx = sc[keep], idx[keep]
            k, cell = idx // (h * w), idx % (h * w)
            per[b].append((xyxy[b].reshape(4, -1)[:, cell].t(), sc, k, s_box[b, 0].reshape(-1)[cell], post[b].reshape(-1)[idx]))
    res = []
    for b in range(B):
        bx, sc, k, sv, pp = (torch.cat([p[i] for p in per[b]]) for i in range(5))
        bx, keep = nms_vote(bx, sc, k, sv, cfg)
        sc, k, sv, pp = sc[keep], k[keep], sv[keep], pp[keep]
        o = torch.argsort(sc, descending=True)[:cfg.max_det]
        res.append(dict(boxes=bx[o].cpu().numpy(), scores=sc[o].cpu().numpy(), labels=k[o].cpu().numpy(),
                        svar=sv[o].cpu().numpy(), prob=pp[o].cpu().numpy()))
    return res


# =====================================================================================
# 7. WHOLE-FRAME INFERENCE: Innovation 1 triage -> Innovation 2 plan -> global + local passes -> merge
# =====================================================================================
def _sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


def _pad32(x, value):
    H, W = x.shape[-2:]
    Hp, Wp = int(math.ceil(H / 32.0) * 32), int(math.ceil(W / 32.0) * 32)
    return F.pad(x, (0, Wp - W, 0, Hp - H), value=value) if (Hp != H or Wp != W) else x


def _pad_canvas(x, value, S):
    """Place a view on the same canvas the detector was trained on: at least S x S (training pads every view smaller
    than the network input to S x S, top-left aligned), rounded up to a multiple of 32. The feature normalisations
    (RMS over the map in Eq. 22, GroupNorm in the head tower) are computed over the whole map, so padding must match."""
    H, W = x.shape[-2:]
    Hp, Wp = int(math.ceil(max(H, S) / 32.0) * 32), int(math.ceil(max(W, S) / 32.0) * 32)
    return F.pad(x, (0, Wp - W, 0, Hp - H), value=value) if (Hp != H or Wp != W) else x


def _cat_dets(ds):
    if not ds:
        return dict(boxes=np.zeros((0, 4), np.float32), scores=np.zeros(0, np.float32), labels=np.zeros(0, np.int64),
                    svar=np.zeros(0, np.float32), prob=np.zeros(0, np.float32))
    return {k: np.concatenate([d[k] for d in ds], 0) for k in ('boxes', 'scores', 'labels', 'svar', 'prob')}


@torch.no_grad()
def objectness_map(model, out, cfg):
    """Tile-selection map for triage='objectness' (v2.4): per cell, the largest ranking score over classes and pyramid
    levels of the global pass, on its finest grid (stride cfg.stride of the global view). The global pass runs anyway,
    so this costs nothing; a defect too small to be boxed at scale g still raises the score of its cell."""
    h0, w0 = out['cls'][0].shape[-2:]
    best = None
    for l in range(len(out['cls'])):
        _, s_cls = model.cell_vars(out['P'][l], l)
        post = torch.sigmoid(out['cls'][l] * mackay_kappa(s_cls)) if (cfg.ugal and cfg.score_temper) else torch.sigmoid(out['cls'][l])
        r = (torch.sqrt(post * torch.sigmoid(out['qual'][l])) if cfg.quality else post).max(1, keepdim=True)[0].float()
        if r.shape[-2:] != (h0, w0):
            r = F.interpolate(r, size=(h0, w0), mode='nearest')
        best = r if best is None else torch.maximum(best, r)
    return best


def suppress_contained(dl, dg, frac):
    """Drop tile boxes that lie mostly (>= frac of their area) inside a larger global box of the same class with at least
    half their score: these are pieces of a large defect (e.g. part of an oil spot) that a tile saw on its own."""
    b, G = dl['boxes'], dg['boxes']
    ix1 = np.maximum(b[:, None, 0], G[None, :, 0]); iy1 = np.maximum(b[:, None, 1], G[None, :, 1])
    ix2 = np.minimum(b[:, None, 2], G[None, :, 2]); iy2 = np.minimum(b[:, None, 3], G[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6)
    side_b = np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
    side_g = np.maximum(G[:, 2] - G[:, 0], G[:, 3] - G[:, 1])
    hit = (inter / area[:, None] >= frac) & (dl['labels'][:, None] == dg['labels'][None, :]) & \
          (side_g[None, :] >= 1.5 * side_b[:, None]) & (dg['scores'][None, :] >= 0.5 * dl['scores'][:, None])
    keep = ~hit.any(1)
    return {k: v[keep] for k, v in dl.items()}


@torch.no_grad()
def triage_saliency(model, fr, delta, ell, cfg):
    """Persisted DIBI saliency S~_t of the whole frame at the planner scale (Eq. 9, 11)."""
    H, W = fr.shape[-2:]
    sc = min(1.0, cfg.sal_max_side / float(max(H, W)))
    g = to_gray(fr)                                                      # (T,1,H,W)
    if sc < 1.0:
        g = F.interpolate(g, scale_factor=sc, mode='area')
    S = model.dibi(g, torch.full((g.shape[0],), ell * sc, device=fr.device))['S']
    return persist_saliency([S[j:j + 1] for j in range(S.shape[0])], delta * sc, cfg.persist), sc


@torch.no_grad()
def detect_frame(model, frames, delta, cfg, cost, want_maps=False):
    """frames (T,3,H,W) numpy in [0,1]; delta in working px/frame. Returns detections in frame coords."""
    dev = next(model.parameters()).device
    fr = torch.from_numpy(frames).to(dev)
    T, _, H, W = fr.shape
    ell = blur_len(delta, cfg)
    g = global_scale(H, W, cfg)
    tm = dict(sal=0.0, glob=0.0, tiles=0.0)
    maps = {}
    _sync(dev); t0 = time.time()
    if g >= 1.0:                                                         # frame fits one tile: single pass
        x = _pad_canvas(fr, PAD_VALUE / 255.0, cfg.s_net)[None]
        dets, out = model.infer(x, torch.tensor([delta], device=dev), torch.tensor([ell], device=dev), return_out=True)
        det = dets[0]
        plan = dict(tiles=[(0, 0, max(H, W))], s=max(H, W), o=0, T_f=1, T_hat=1, A_eff=float(H * W), n_cc=1, dropped=0,
                    mass_cover=1.0, est_ms=0.0, n_needed=1, single=True)
        _sync(dev); tm['glob'] = time.time() - t0
        if want_maps:
            S, _ = triage_saliency(model, fr, delta, ell, cfg)
            hv, wv = int(math.ceil(H / cfg.stride)), int(math.ceil(W / cfg.stride))
            maps = dict(S=S[0, 0].cpu().numpy(), sbox=model.cell_vars(out['P'][0], 0)[0][0, 0, :hv, :wv].cpu().numpy(),
                        Hn=out['Hn_last'][0][0, 0, :hv, :wv].cpu().numpy())
    else:
        lim = local_limit(cfg, g)                                        # size hand-off d_lim (Eq. 21, v2.4)
        plan = dict(tiles=[], s=0, o=0, T_f=0, T_hat=0, A_eff=0.0, n_cc=0, dropped=0, mass_cover=0.0, est_ms=0.0,
                    n_needed=0, d_lim=lim)
        # ---- Innovation 1 + 2: triage and plan (saliency-driven variant) -------------------------------
        if cfg.tiling == 'adaptive' and cfg.triage == 'saliency':
            S, sc = triage_saliency(model, fr, delta, ell, cfg)
            plan = plan_tiles(S, sc, H, W, delta, cfg, cost, theta=cfg.theta_s, d_lim=lim)
            if want_maps:
                maps['S'] = S[0, 0].cpu().numpy()
        elif cfg.tiling == 'dense':
            plan = plan_tiles(torch.zeros(1, 1, 8, 8, device=dev), 1.0, H, W, delta, cfg, cost, d_lim=lim)
        _sync(dev); t1 = time.time(); tm['sal'] = t1 - t0
        # ---- global pass ------------------------------------------------------------------------
        xg = F.interpolate(fr, scale_factor=g, mode='area')
        hv, wv = int(math.ceil(xg.shape[-2] / cfg.stride)), int(math.ceil(xg.shape[-1] / cfg.stride))
        xg = _pad_canvas(xg, PAD_VALUE / 255.0, cfg.s_net)[None]
        dets_g, out_g = model.infer(xg, torch.tensor([delta * g], device=dev), torch.tensor([ell * g], device=dev), return_out=True)
        dg = dets_g[0]
        dg['boxes'] = dg['boxes'] / g
        # ---- coarse-to-fine variant: the global pass's own score map chooses the tiles -----------------
        if cfg.tiling == 'adaptive' and cfg.triage == 'objectness':
            O = objectness_map(model, out_g, cfg)[..., :hv, :wv]
            plan = plan_tiles(O, g / cfg.stride, H, W, delta, cfg, cost, theta=cfg.theta_obj, d_lim=lim)
            if want_maps:
                maps['O'] = O[0, 0].cpu().numpy()
        tiles = sorted(plan['tiles'], key=lambda t_: t_[2])
        if tiles and len(dg['scores']):                                  # global side of the hand-off (Eq. 21a)
            big = np.maximum(dg['boxes'][:, 2] - dg['boxes'][:, 0], dg['boxes'][:, 3] - dg['boxes'][:, 1]) >= lim
            cx, cy = (dg['boxes'][:, 0] + dg['boxes'][:, 2]) / 2, (dg['boxes'][:, 1] + dg['boxes'][:, 3]) / 2
            inside = np.zeros(len(cx), bool)
            for (x0, y0, s) in tiles:
                inside |= (cx >= x0) & (cx < x0 + s) & (cy >= y0) & (cy < y0 + s)
            keep = big | ~inside
            dg = {k: v[keep] for k, v in dg.items()}
        if want_maps:
            maps['sbox'] = model.cell_vars(out_g['P'][0], 0)[0][0, 0, :hv, :wv].cpu().numpy()
            maps['Hn'] = out_g['Hn_last'][0][0, 0, :hv, :wv].cpu().numpy()
        _sync(dev); t2 = time.time(); tm['glob'] = t2 - t1
        # ---- local native-resolution passes, batched ------------------------------------------------
        dl = []
        e = getattr(cfg, 'edge_margin', 0.5 * cfg.margin)
        lmax = cfg.local_max_side if cfg.local_max_side != 0 else lim
        i = 0
        while i < len(tiles):
            ss = tiles[i][2]
            nb = max(1, int(cfg.tile_batch * (cfg.s_net / float(ss)) ** 2))   # same GPU memory per pass for any tile size
            chunk = [tl for tl in tiles[i:i + nb] if tl[2] == ss]
            i += len(chunk)
            crops = []
            for (x0, y0, _) in chunk:
                c = fr[:, :, y0:y0 + ss, x0:x0 + ss]
                if c.shape[-1] < ss or c.shape[-2] < ss:
                    c = F.pad(c, (0, ss - c.shape[-1], 0, ss - c.shape[-2]), value=PAD_VALUE / 255.0)
                crops.append(c)
            n = len(crops)
            ds = model.infer(torch.stack(crops, 0), torch.full((n,), float(delta), device=dev), torch.full((n,), float(ell), device=dev))
            for (x0, y0, _), d in zip(chunk, ds):
                b = d['boxes']
                if len(b):
                    # local side of the hand-off (Eq. 21b): a tile reports only defects it holds whole and that are
                    # smaller than d_lim; Lemma 1 shows nothing within that range is lost for e <= m/2
                    cut = ((b[:, 0] < e) & (x0 > 0)) | ((b[:, 2] > ss - e) & (x0 + ss < W)) | \
                          ((b[:, 1] < e) & (y0 > 0)) | ((b[:, 3] > ss - e) & (y0 + ss < H))
                    if lmax > 0:
                        cut |= np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) > lmax
                    d = {k: v[~cut] for k, v in d.items()}
                    d['boxes'] = d['boxes'] + np.array([x0, y0, x0, y0], np.float32)
                    dl.append(d)
        dl = _cat_dets(dl)
        if cfg.contain_frac > 0 and len(dl['scores']) and len(dg['scores']):
            dl = suppress_contained(dl, dg, cfg.contain_frac)
        _sync(dev); tm['tiles'] = time.time() - t2
        det = _cat_dets([dg, dl])
        if len(det['scores']):
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
            bx, keep = nms_vote(t(det['boxes']).float(), t(det['scores']).float(), t(det['labels']).long(), t(det['svar']).float(), cfg)
            keep = keep.numpy()
            det = dict(boxes=bx.numpy(), **{k: det[k][keep] for k in ('scores', 'labels', 'svar', 'prob')})
    det['boxes'][:, [0, 2]] = np.clip(det['boxes'][:, [0, 2]], 0, W)
    det['boxes'][:, [1, 3]] = np.clip(det['boxes'][:, [1, 3]], 0, H)
    order = np.argsort(-det['scores'])[:cfg.max_det]
    det = {k: v[order] for k, v in det.items()}
    tm['total'] = tm['sal'] + tm['glob'] + tm['tiles']
    return dict(det=det, plan=plan, time=tm, maps=maps)


@torch.no_grad()
def calibrate_cost(model, cfg, dev, frame_hw, reps=3):
    """Fit t(s) = a s^2 + c0 per tile and the fixed cost t_fix on the actual hardware (Eq. 16)."""
    model.eval()
    cost = CostModel()
    T = cfg.seq_len
    ts = {}
    for s in sorted({cfg.tile_sizes()[0], cfg.s_net}):
        x = torch.rand(cfg.tile_batch, T, 3, s, s, device=dev)
        d = torch.full((cfg.tile_batch,), 8.0, device=dev)
        for _ in range(2):
            model.infer(x, d, d * cfg.exposure)
        _sync(dev); t0 = time.time()
        for _ in range(reps):
            model.infer(x, d, d * cfg.exposure)
        _sync(dev)
        ts[s] = (time.time() - t0) / (reps * cfg.tile_batch)
    if len(ts) == 2:
        s1, s2 = sorted(ts)
        cost.a = max((ts[s2] - ts[s1]) / float(s2 ** 2 - s1 ** 2), 1e-12)
        cost.c0 = max(ts[s1] - cost.a * s1 ** 2, 1e-5)
    H, W = frame_hw
    if global_scale(H, W, cfg) < 1.0:
        fr = np.random.rand(T, 3, H, W).astype(np.float32)
        tiling = cfg.tiling
        cfg.tiling = 'none'
        detect_frame(model, fr, 8.0, cfg, cost)
        r = detect_frame(model, fr, 8.0, cfg, cost)
        cfg.tiling = tiling
        t_sal = 0.0
        if cfg.tiling == 'adaptive' and cfg.triage == 'saliency':        # the objectness map comes free with the global pass
            triage_saliency(model, torch.from_numpy(fr).to(dev), 8.0, 4.0, cfg)
            _sync(dev); t0 = time.time()
            triage_saliency(model, torch.from_numpy(fr).to(dev), 8.0, 4.0, cfg)
            _sync(dev); t_sal = time.time() - t0
        cost.fixed = r['time']['glob'] + t_sal
    return cost


@torch.no_grad()
def calibrate_theta(model, samples, cfg, n=60, seed=123):
    """Recall-constrained saliency threshold: the largest theta for which a fraction theta_recall of the
    training defects still contains a pixel with S~ > theta (precondition of Thm. 2)."""
    dev = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    vals = []
    idx = rng.choice(len(samples), size=min(n, len(samples)), replace=False)
    for i in idx:
        world, boxes, labels = load_world(samples[int(i)], cfg)
        if len(boxes) == 0 or global_scale(*world.shape[:2], cfg) >= 1.0:
            continue
        r = render_test_frame(world, boxes, 'dynamic', cfg, rng)
        fr = torch.from_numpy(r['frames']).to(dev)
        S, sc = triage_saliency(model, fr, r['delta'], r['ell'], cfg)
        S = S[0, 0].cpu().numpy()
        for (x1, y1, x2, y2) in r['boxes']:
            a0, b0 = int(max(y1 * sc, 0)), int(max(x1 * sc, 0))
            a1, b1 = int(min(math.ceil(y2 * sc) + 1, S.shape[0])), int(min(math.ceil(x2 * sc) + 1, S.shape[1]))
            if a1 > a0 and b1 > b0:
                vals.append(float(S[a0:a1, b0:b1].max()))
    if not vals:
        return cfg.theta_s, dict(n=0)
    theta = float(np.clip(np.quantile(vals, 1.0 - cfg.theta_recall), 0.005, 0.3))
    return theta, dict(n=len(vals), median=float(np.median(vals)), theta=theta)


@torch.no_grad()
def calibrate_theta_obj(model, samples, cfg, n=100, seed=321):
    """Threshold on the global pass's score map (triage='objectness'): the largest theta for which a share obj_recall of
    the tile-sized defects (longest side < d_lim) still has a cell above theta. Uses the trained model on rendered
    dynamic sequences of the given (validation) images, so the test set is never touched."""
    dev = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)
    vals = []
    idx = rng.choice(len(samples), size=min(n, len(samples)), replace=False)
    for i in idx:
        world, boxes, labels = load_world(samples[int(i)], cfg)
        H, W = world.shape[:2]
        g = global_scale(H, W, cfg)
        if len(boxes) == 0 or g >= 1.0:
            continue
        lim = local_limit(cfg, g)
        r = render_test_frame(world, boxes, 'dynamic', cfg, rng)
        fr = torch.from_numpy(r['frames']).to(dev)
        xg = F.interpolate(fr, scale_factor=g, mode='area')
        hv, wv = int(math.ceil(xg.shape[-2] / cfg.stride)), int(math.ceil(xg.shape[-1] / cfg.stride))
        xg = _pad_canvas(xg, PAD_VALUE / 255.0, cfg.s_net)[None]
        _, out = model.infer(xg, torch.tensor([r['delta'] * g], device=dev), torch.tensor([r['ell'] * g], device=dev), return_out=True)
        O = objectness_map(model, out, cfg)[0, 0, :hv, :wv].cpu().numpy()
        q = g / cfg.stride                                                # frame px -> score-map cells
        for (x1, y1, x2, y2) in r['boxes']:
            if max(x2 - x1, y2 - y1) >= lim:
                continue
            a0, b0 = int(max(math.floor(y1 * q), 0)), int(max(math.floor(x1 * q), 0))
            a1, b1 = int(min(math.ceil(y2 * q) + 1, O.shape[0])), int(min(math.ceil(x2 * q) + 1, O.shape[1]))
            if a1 > a0 and b1 > b0:
                vals.append(float(O[a0:a1, b0:b1].max()))
    if not vals:
        return cfg.theta_obj, dict(n=0)
    theta = float(np.clip(np.quantile(vals, 1.0 - cfg.obj_recall), 0.005, 0.5))
    return theta, dict(n=len(vals), median=float(np.median(vals)), theta=theta)


# =====================================================================================
# 8. EVALUATION: true COCO-style mAP + dynamic-condition metrics
# =====================================================================================
IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def _ap101(rec, prec):
    """COCO 101-point interpolated average precision."""
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mrec = np.concatenate([[0.0], rec, [1.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    q = np.linspace(0, 1, 101)
    idx = np.searchsorted(mrec, q, side='left')
    return float(np.mean([mpre[j] if j < len(mpre) else 0.0 for j in idx]))


def match_detections(records, K, thr, conf=None):
    """Greedy score-ordered matching per class. Returns per-class (scores, tp) and #GT, plus per-det match info."""
    out = {c: dict(scores=[], tp=[], prob=[], n_gt=0) for c in range(K)}
    det_iou = []                                                         # (img, det idx) -> IoU with its matched GT
    for ri, r in enumerate(records):
        gtb, gtl = r['gt_boxes'], r['gt_labels']
        d = r['det']
        sel = np.ones(len(d['scores']), bool) if conf is None else d['scores'] >= conf
        iou = box_iou_np(d['boxes'], gtb)
        for c in range(K):
            gi = np.where(gtl == c)[0]
            out[c]['n_gt'] += len(gi)
            di = np.where((d['labels'] == c) & sel)[0]
            di = di[np.argsort(-d['scores'][di])]
            used = np.zeros(len(gi), bool)
            for j in di:
                tp = 0
                if len(gi):
                    ious = iou[j, gi].copy()
                    ious[used] = -1
                    k = int(np.argmax(ious))
                    if ious[k] >= thr:
                        used[k] = True; tp = 1
                        det_iou.append((ri, j, float(ious[k])))
                out[c]['scores'].append(float(d['scores'][j])); out[c]['tp'].append(tp)
                out[c]['prob'].append(float(d['prob'][j]) if 'prob' in d else float(d['scores'][j]))
    return out, det_iou


def best_f1_threshold(records, K):
    """Operating threshold: the ranking score that maximises F1 (IoU 0.5, class-aware) on the given records."""
    m, _ = match_detections(records, K, 0.5)
    sc = np.concatenate([np.asarray(m[c]['scores'], float) for c in range(K)])
    tp = np.concatenate([np.asarray(m[c]['tp'], float) for c in range(K)])
    n_gt = sum(m[c]['n_gt'] for c in range(K))
    if len(sc) == 0 or n_gt == 0:
        return 0.25, 0.0
    o = np.argsort(-sc, kind='stable')
    ctp, cfp = np.cumsum(tp[o]), np.cumsum(1 - tp[o])
    prec, rec = ctp / np.maximum(ctp + cfp, 1e-9), ctp / n_gt
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(np.argmax(f1))
    return float(sc[o][i]), float(f1[i])


def average_precision(records, K):
    res = {}
    pr50 = {}
    for t in IOU_THRS:
        m, _ = match_detections(records, K, float(t))
        aps = []
        for c in range(K):
            if m[c]['n_gt'] == 0:
                continue
            s, tp = np.asarray(m[c]['scores']), np.asarray(m[c]['tp'])
            o = np.argsort(-s, kind='stable')
            tp = tp[o]; fp = 1 - tp
            ctp, cfp = np.cumsum(tp), np.cumsum(fp)
            rec = ctp / max(m[c]['n_gt'], 1)
            prec = ctp / np.maximum(ctp + cfp, 1e-9)
            ap = _ap101(rec, prec) if len(tp) else 0.0
            aps.append((c, ap))
            if t == 0.5:
                pr50[c] = (rec, prec)
        res[float(t)] = dict(aps)
    classes_present = sorted(res[0.5].keys())
    mAP50 = float(np.mean([res[0.5][c] for c in classes_present])) if classes_present else 0.0
    mAP = float(np.mean([np.mean([res[float(t)][c] for c in classes_present]) for t in IOU_THRS])) if classes_present else 0.0
    return dict(mAP50=mAP50, mAP50_95=mAP, ap50={int(c): res[0.5][c] for c in classes_present}, pr50=pr50)


def ap50_by_size(records, K, small):
    """AP@0.5 restricted to defects below (small=True) or at/above (small=False) each frame's hand-off size d_lim.
    COCO-style: detections matched to a defect of the other size group are ignored, unmatched detections are counted
    only if their own size falls in the group. Returns (mAP, number of defects in the group)."""
    per = {c: dict(scores=[], tp=[], n_gt=0) for c in range(K)}
    used_any = False
    for r in records:
        lim = r['plan'].get('d_lim')
        if lim is None:
            continue
        used_any = True
        gtb, gtl, d = r['gt_boxes'], r['gt_labels'], r['det']
        gside = np.maximum(gtb[:, 2] - gtb[:, 0], gtb[:, 3] - gtb[:, 1]) if len(gtb) else np.zeros(0)
        dside = np.maximum(d['boxes'][:, 2] - d['boxes'][:, 0], d['boxes'][:, 3] - d['boxes'][:, 1]) if len(d['boxes']) else np.zeros(0)
        gin = (gside < lim) if small else (gside >= lim)
        din = (dside < lim) if small else (dside >= lim)
        iou = box_iou_np(d['boxes'], gtb)
        for c in range(K):
            gi = np.where(gtl == c)[0]
            per[c]['n_gt'] += int(gin[gi].sum())
            di = np.where(d['labels'] == c)[0]
            di = di[np.argsort(-d['scores'][di])]
            used = np.zeros(len(gi), bool)
            for j in di:
                if len(gi):
                    ious = iou[j, gi].copy()
                    ious[used] = -1
                    k = int(np.argmax(ious))
                    if ious[k] >= 0.5:
                        used[k] = True
                        if gin[gi[k]]:
                            per[c]['scores'].append(float(d['scores'][j])); per[c]['tp'].append(1)
                        continue
                if din[j]:
                    per[c]['scores'].append(float(d['scores'][j])); per[c]['tp'].append(0)
    if not used_any:
        return float('nan'), 0
    aps, n = [], 0
    for c in range(K):
        if per[c]['n_gt'] == 0:
            continue
        n += per[c]['n_gt']
        s, tp = np.asarray(per[c]['scores']), np.asarray(per[c]['tp'], float)
        o = np.argsort(-s, kind='stable'); tp = tp[o]
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        aps.append(_ap101(ctp / per[c]['n_gt'], ctp / np.maximum(ctp + cfp, 1e-9)) if len(tp) else 0.0)
    return (float(np.mean(aps)) if aps else float('nan')), n


def summarize(records, cfg):
    K = len(cfg.classes)
    ap = average_precision(records, K)
    m, det_iou = match_detections(records, K, 0.5, conf=cfg.conf_thr)
    n_gt = sum(m[c]['n_gt'] for c in range(K))
    n_tp = sum(sum(m[c]['tp']) for c in range(K))
    n_det = sum(len(m[c]['tp']) for c in range(K))
    # occluded-defect recall and occluder-induced false positives
    occ_hit = occ_tot = bg_fp = 0
    for r in records:
        d = r['det']
        sel = d['scores'] >= cfg.conf_thr
        iou = box_iou_np(d['boxes'][sel], r['gt_boxes'])
        same = (d['labels'][sel][:, None] == r['gt_labels'][None, :]) if len(r['gt_labels']) else np.zeros((sel.sum(), 0), bool)
        hit = ((iou >= 0.5) & same).any(0) if iou.size else np.zeros(len(r['gt_boxes']), bool)
        if r['occ_flags'].any():
            occ_tot += int(r['occ_flags'].sum()); occ_hit += int(hit[r['occ_flags']].sum())
        if len(r['bg_occ']) and sel.any():
            unmatched = ~((iou >= 0.5).any(1)) if iou.size else np.ones(int(sel.sum()), bool)
            ov = box_iou_np(d['boxes'][sel], r['bg_occ']).max(1) > 0.1
            bg_fp += int((unmatched & ov).sum())
    # calibration (ECE) of the UG-AL posterior predictive sigmoid(kappa z), detections with score >= 0.05, IoU 0.5
    mm, _ = match_detections(records, K, 0.5, conf=0.05)
    sc = np.concatenate([np.asarray(mm[c]['prob'], float) for c in range(K)])
    tp = np.concatenate([np.asarray(mm[c]['tp'], float) for c in range(K)])
    ece, rel = 0.0, []
    if len(sc):
        bins = np.linspace(0.0, 1.0, 11)
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (sc >= lo) & (sc < hi if hi < 1 else sc <= hi)
            if s.any():
                ece += abs(tp[s].mean() - sc[s].mean()) * s.sum() / len(sc)
                rel.append((float(sc[s].mean()), float(tp[s].mean()), int(s.sum())))
    # uncertainty-error correlation (Spearman between sigma^2_box and 1 - IoU of true positives)
    rho = float('nan')
    if len(det_iou) > 5:
        sv = np.array([records[ri]['det']['svar'][j] for ri, j, _ in det_iou])
        err = np.array([1 - v for _, _, v in det_iou])
        rk = lambda a: np.argsort(np.argsort(a)).astype(float)
        if sv.std() > 0 and err.std() > 0:
            rho = float(np.corrcoef(rk(sv), rk(err))[0, 1])
    # triage completeness (Thm. 2) and tiling statistics (Innovation 2)
    tri_in = tri_tot = 0
    pix, Tf, That, ss, dropped = [], [], [], [], []
    for r in records:
        p = r['plan']
        if p.get('single'):
            continue
        H, W = r['hw']
        pix.append(sum(s * s for _, _, s in p['tiles']) / float(H * W))
        Tf.append(p['T_f']); That.append(p['T_hat']); ss.append(p['s']); dropped.append(p['dropped'])
        if cfg.tiling == 'adaptive':
            lim = p.get('d_lim', cfg.d_max)
            for b in r['gt_boxes']:
                if max(b[2] - b[0], b[3] - b[1]) < lim:
                    tri_tot += 1
                    tri_in += int(any(b[0] >= x0 and b[1] >= y0 and b[2] <= x0 + s and b[3] <= y0 + s for x0, y0, s in p['tiles']))
    t = np.array([[r['time']['sal'], r['time']['glob'], r['time']['tiles'], r['time']['total']] for r in records]) if records else np.zeros((1, 4))
    dv = np.array([[r['delta'], r['delta_hat']] for r in records])
    ap_s, n_s = ap50_by_size(records, K, True)
    ap_l, n_l = ap50_by_size(records, K, False)
    return dict(
        mAP50=ap['mAP50'], mAP50_95=ap['mAP50_95'], ap50={cfg.classes[c]: v for c, v in ap['ap50'].items()},
        mAP50_small=ap_s, mAP50_large=ap_l, n_small=n_s, n_large=n_l,
        recall=n_tp / max(n_gt, 1), precision=n_tp / max(n_det, 1),
        occ_recall=(occ_hit / occ_tot) if occ_tot else float('nan'), n_occluded=occ_tot,
        fp_per_img=(n_det - n_tp) / max(len(records), 1), occluder_fp_per_img=bg_fp / max(len(records), 1),
        ece=float(ece), unc_err_spearman=rho,
        triage_recall=(tri_in / tri_tot) if tri_tot else float('nan'),
        pixel_ratio=float(np.mean(pix)) if pix else float('nan'),
        T_f=float(np.mean(Tf)) if Tf else float('nan'), T_hat=float(np.mean(That)) if That else float('nan'),
        tile_s=float(np.mean(ss)) if ss else float('nan'), dropped=float(np.mean(dropped)) if dropped else float('nan'),
        ms_sal=1e3 * t[:, 0].mean(), ms_glob=1e3 * t[:, 1].mean(), ms_tiles=1e3 * t[:, 2].mean(),
        ms_total=1e3 * t[:, 3].mean(), fps=1.0 / max(t[:, 3].mean(), 1e-9),
        delta_mae=float(np.abs(dv[:, 0] - dv[:, 1]).mean()) if len(dv) else float('nan'),
        n_images=len(records), _pr50=ap['pr50'], _rel=rel)


@torch.no_grad()
def evaluate(model, samples, cfg, cond, cost, max_images=0, n_vis=0, delta_override=None):
    model.eval()
    recs, vis = [], []
    if max_images and max_images < len(samples):                       # fixed random subset, all classes represented
        sel = np.sort(np.random.default_rng(12345).permutation(len(samples))[:max_images])
        use = [samples[int(k)] for k in sel]
    else:
        use = samples
    for i, s in enumerate(use):
        world, boxes, labels = load_world(s, cfg)
        rng = test_rng(i, cond, cfg.seed)
        r = render_test_frame(world, boxes, cond, cfg, rng, delta=delta_override)
        d_hat = estimate_delta(r['frames'].transpose(0, 2, 3, 1)) if cfg.velocity == 'est' else r['delta']
        out = detect_frame(model, r['frames'], d_hat, cfg, cost, want_maps=(i < n_vis))
        recs.append(dict(gt_boxes=r['boxes'], gt_labels=labels, occ_flags=r['occ_flags'], bg_occ=r['bg_occ'],
                         det=out['det'], plan=out['plan'], time=out['time'], delta=r['delta'], delta_hat=d_hat,
                         hw=world.shape[:2]))
        if i < n_vis:
            vis.append(dict(frame=r['frames'][-1].transpose(1, 2, 0), gt=r['boxes'], gt_labels=labels,
                            det=out['det'], plan=out['plan'], maps=out['maps'], delta=r['delta'], bg_occ=r['bg_occ']))
    summ = summarize(recs, cfg)
    summ['_records'] = recs
    summ['_vis'] = vis
    return summ


# =====================================================================================
# 9. TRAINING
# =====================================================================================
def train_model(cfg, splits, dev, run_dir, log):
    model = Detector(cfg).to(dev)
    if cfg.pretrained and not model.backbone.pretrained_ok:
        log("WARNING: ImageNet weights could not be downloaded; the backbone starts from random weights.")
    ema = ModelEMA(model, cfg.ema_decay)
    ds = DynamicTileDataset(splits['train'], cfg)
    dl = DataLoader(ds, batch_size=cfg.batch, shuffle=True, num_workers=cfg.workers, collate_fn=collate,
                    drop_last=len(ds) > cfg.batch, persistent_workers=cfg.workers > 0, pin_memory=dev.type == 'cuda')
    is_bb = lambda n: n.startswith(('backbone.stem', 'backbone.layer3', 'backbone.layer4'))
    bb = [p for n, p in model.named_parameters() if is_bb(n)]
    other = [p for n, p in model.named_parameters() if not is_bb(n)]
    lr_bb = cfg.lr * (0.5 if model.backbone.pretrained_ok else 1.0)
    opt = torch.optim.AdamW([dict(params=bb, lr=lr_bb), dict(params=other, lr=cfg.lr)], weight_decay=cfg.wd)
    steps = max(1, cfg.epochs * len(dl)); warm = max(1, int(cfg.warmup_epochs * len(dl)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / warm) * max(0.02, 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps))))
    use_amp = cfg.amp and dev.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    cost = calibrate_cost(ema.ema, cfg, dev, load_world(splits['val'][0], cfg)[0].shape[:2]) if splits['val'] else CostModel()
    hist, best, bad, best_path = [], -1.0, 0, os.path.join(run_dir, 'best.pt')
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, agg, n, skipped = time.time(), {}, 0, 0
        for batch in dl:
            fr = batch['frames'].to(dev, non_blocking=True)
            dl_ = batch['delta'].to(dev); el = batch['ell'].to(dev)
            Hn = compute_Hn(model.dibi, fr, el, cfg)
            out = model(fr, dl_, Hn)
            loss, parts = compute_loss(model, out, batch['boxes'], batch['labels'], cfg, batch['ignore'])
            if not torch.isfinite(loss):
                skipped += 1; opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scale0 = scaler.get_scale()
            scaler.step(opt); scaler.update()
            if not use_amp or scaler.get_scale() >= scale0:              # advance the schedule only after a real step
                sched.step()
            ema.update(model)
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
        row = dict(epoch=ep, sec=time.time() - t0, skipped=skipped, lr=opt.param_groups[1]['lr'],
                   a_entropy=float(model.a_ent().detach()), q=float(torch.exp(model.fusion[0].log_q.detach())),
                   **{k: v / max(n, 1) for k, v in agg.items()})
        if splits['val'] and (ep % cfg.val_every == 0 or ep == cfg.epochs):
            # model selection must not depend on tile selection (theta_obj is calibrated only after training): validate
            # with every tile
            cv = cfg if cfg.tiling != 'adaptive' else copy.copy(cfg)
            if cv is not cfg:
                cv.tiling = 'dense'
            v = evaluate(ema.ema, splits['val'], cv, 'dynamic', cost, max_images=cfg.val_images)
            fit = 0.5 * (v['mAP50'] + v['mAP50_95'])
            row.update(val_mAP50=v['mAP50'], val_mAP50_95=v['mAP50_95'])
            if fit > best:
                best, bad = fit, 0
                torch.save(ema.ema.state_dict(), best_path)
            else:
                bad += 1
        hist.append(row)
        log("epoch %3d | " % ep + " ".join("%s=%.4g" % (k, v) for k, v in row.items() if k != 'epoch'))
        if bad >= cfg.patience:
            log("early stopping: validation fitness did not improve for %d validation rounds" % bad)
            break
    model = ema.ema
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=dev))
    else:
        torch.save(model.state_dict(), best_path)
    return model, hist


# =====================================================================================
# 10. FIGURES (300 dpi, one consistent style)
# =====================================================================================
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
    return plt


def fig_training(hist, path):
    if not hist:
        return
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = [h['epoch'] for h in hist]
    for k in ('total', 'cls', 'box', 'giou', 'qual', 'prior', 'st'):
        if k in hist[0]:
            ax[0].plot(ep, [h.get(k, np.nan) for h in hist], label=k)
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].legend(frameon=False, ncol=2); ax[0].set_title('L_USG components')
    ve = [(h['epoch'], h['val_mAP50'], h['val_mAP50_95']) for h in hist if 'val_mAP50' in h]
    if ve:
        ax[1].plot([v[0] for v in ve], [100 * v[1] for v in ve], marker='o', label='mAP@0.5')
        ax[1].plot([v[0] for v in ve], [100 * v[2] for v in ve], marker='s', label='mAP@[.5:.95]')
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel('validation mAP (%)'); ax[1].legend(frameon=False); ax[1].set_title('Validation (dynamic condition)')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_pr(summ, classes, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for c, (rec, prec) in summ['_pr50'].items():
        ax.plot(rec, prec, label='%s (%.2f)' % (classes[c], summ['ap50'].get(classes[c], 0)))
    ax.set_xlabel('recall'); ax.set_ylabel('precision'); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title('PR curves at IoU 0.5 (mAP %.3f)' % summ['mAP50']); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def confusion(records, cfg):
    K = len(cfg.classes)
    cm = np.zeros((K + 1, K + 1), np.int64)                              # rows: true (+background), cols: predicted (+missed)
    for r in records:
        d = r['det']; sel = d['scores'] >= cfg.conf_thr
        b, s, l = d['boxes'][sel], d['scores'][sel], d['labels'][sel]
        iou = box_iou_np(b, r['gt_boxes'])
        used = np.zeros(len(b), bool)
        for g, gl in enumerate(r['gt_labels']):
            cand = np.where((iou[:, g] >= 0.5) & ~used)[0] if len(b) else []
            if len(cand):
                j = cand[np.argmax(s[cand])]; used[j] = True; cm[gl, l[j]] += 1
            else:
                cm[gl, K] += 1
        for j in np.where(~used)[0]:
            cm[K, l[j]] += 1
    return cm


def fig_confusion(cm, classes, path):
    plt = _plt()
    import seaborn as sns
    lab = list(classes) + ['background']
    rows = cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(lab), 0.8 + 0.65 * len(lab)))
    sns.heatmap(cm / np.maximum(rows, 1), annot=cm, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=list(classes) + ['missed'], yticklabels=lab)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title('Detection confusion matrix (IoU 0.5, score >= conf)')
    plt.setp(ax.get_xticklabels(), rotation=35, ha='right')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_reliability(summ, path):
    if not summ['_rel']:
        return
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4, 4))
    c, a, n = zip(*summ['_rel'])
    ax.plot([0, 1], [0, 1], ls='--', c='0.6')
    ax.plot(c, a, marker='o')
    ax.set_xlabel('mean posterior predictive sigmoid(kappa z)'); ax.set_ylabel('fraction correct (IoU 0.5)'); ax.set_title('Reliability, ECE = %.3f' % summ['ece'])
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_qualitative(vis, classes, path_prefix):
    plt = _plt()
    import matplotlib.patches as mp
    for i, v in enumerate(vis):
        fig, ax = plt.subplots(1, 4, figsize=(16, 4))
        ax[0].imshow(np.clip(v['frame'], 0, 1)); ax[0].set_title('Last frame, delta = %.1f px' % v['delta'])
        for (x1, y1, x2, y2) in v['gt']:
            ax[0].add_patch(mp.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec='lime', lw=1.2))
        d = v['det']
        for b, s, l in zip(d['boxes'], d['scores'], d['labels']):
            if s >= 0.25:
                ax[0].add_patch(mp.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec='red', lw=1.2))
                ax[0].text(b[0], b[1] - 2, '%s %.2f' % (classes[l], s), color='red', fontsize=6)
        S = v['maps'].get('S')
        lab = 'saliency'
        if S is None and v['maps'].get('O') is not None:
            S, lab = v['maps']['O'], 'global score map'
        if S is not None:
            H, W = v['frame'].shape[:2]
            ax[1].imshow(S, cmap='magma', extent=(0, W, H, 0))
            for (x0, y0, s) in v['plan']['tiles'] if not v['plan'].get('single') else []:
                ax[1].add_patch(mp.Rectangle((x0, y0), s, s, fill=False, ec='cyan', lw=0.8))
            ax[1].set_title('Tiles chosen by the %s, T_f = %d' % (lab, v['plan']['T_f']))
        if 'sbox' in v['maps']:
            ax[2].imshow(np.log10(v['maps']['sbox']), cmap='viridis'); ax[2].set_title('Innovation 3+4: log10 sigma^2_box')
        if 'Hn' in v['maps']:
            ax[3].imshow(v['maps']['Hn'], cmap='inferno', vmin=0, vmax=1); ax[3].set_title('H_norm (Eq. 12)')
        for a in ax:
            a.axis('off')
        fig.tight_layout(); fig.savefig('%s_%d.png' % (path_prefix, i + 1)); plt.close(fig)


def fig_sweep(rows, path):
    if not rows:
        return
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot([r['delta'] for r in rows], [100 * r['mAP50'] for r in rows], marker='o')
    ax.set_xlabel('inter-frame displacement delta (px/frame)'); ax.set_ylabel('mAP@0.5 (%)'); ax.set_title('Robustness to line speed')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# =====================================================================================
# 11. RUN / SUITE / CLI
# =====================================================================================
PUBLIC = ('mAP50', 'mAP50_95', 'mAP50_small', 'mAP50_large', 'recall', 'precision', 'occ_recall', 'fp_per_img', 'occluder_fp_per_img', 'ece',
          'unc_err_spearman', 'triage_recall', 'pixel_ratio', 'T_f', 'T_hat', 'tile_s', 'dropped', 'ms_total', 'fps', 'delta_mae')


def _public(s):
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in s.items() if not k.startswith('_')}


def run_one(cfg, splits, dev, weights=None, train=True, sweep=False, n_vis=4):
    tag = cfg.run_name or 'full'
    run_dir = os.path.join(cfg.out_dir, '%s_%s_seed%d' % (cfg.name, tag, cfg.seed))
    os.makedirs(run_dir, exist_ok=True)
    logf = open(os.path.join(run_dir, 'log.txt'), 'a')
    def log(msg):
        print(msg); logf.write(msg + '\n'); logf.flush()
    seed_everything(cfg.seed)
    log("=== %s | %s | seed %d | device %s ===" % (cfg.name, tag, cfg.seed, dev))
    tiled = global_scale(*load_world(splits['train'][0], cfg)[0].shape[:2], cfg) < 1.0
    if cfg.tiling == 'adaptive' and cfg.triage == 'saliency' and tiled:
        probe = Detector(cfg).to(dev)
        cfg.theta_s, st = calibrate_theta(probe, splits['train'], cfg)   # Innovation 1 is training-free
        log("theta_s calibrated to %.4f for %.0f%% triage recall (%s)" % (cfg.theta_s, 100 * cfg.theta_recall, st))
        del probe
    elif not tiled:
        log("frames fit one %d px tile: single-pass mode, no triage threshold needed" % cfg.s_net)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(asdict(cfg), f, indent=2)
    hist = []
    if train and not weights:
        model, hist = train_model(cfg, splits, dev, run_dir, log)
        import pandas as pd
        pd.DataFrame(hist).to_csv(os.path.join(run_dir, 'training_history.csv'), index=False)
    else:
        model = Detector(cfg).to(dev)
        model.load_state_dict(torch.load(weights, map_location=dev))
    model.eval()
    test = splits['test']
    if cfg.tiling == 'adaptive' and cfg.triage == 'objectness' and tiled:
        cfg.theta_obj, st = calibrate_theta_obj(model, splits['val'] or splits['train'], cfg)
        log("theta_obj calibrated to %.4f so that %.0f%% of tile-sized validation defects raise the global score map above it (%s)"
            % (cfg.theta_obj, 100 * cfg.obj_recall, st))
    cost = calibrate_cost(model, cfg, dev, load_world(test[0], cfg)[0].shape[:2])
    log("cost model: t(s) = %.3g*s^2 + %.3g seconds per tile; fixed cost %.1f ms per frame" % (cost.a, cost.c0, 1e3 * cost.fixed))
    if splits['val']:                                                  # operating threshold chosen on validation, not test
        v = evaluate(model, splits['val'], cfg, 'dynamic', cost, max_images=cfg.val_images)
        cfg.conf_thr, f1 = best_f1_threshold(v['_records'], len(cfg.classes))
        log("operating threshold %.3f (best F1 = %.3f on the validation set, dynamic condition)" % (cfg.conf_thr, f1))
    with torch.no_grad():
        learned = dict(a_entropy=float(model.a_ent()), b_prior=float(model.b_prior), c_box=model.c_box.tolist(),
                       c_cls=model.c_cls.tolist(), q=[float(torch.exp(f.log_q)) for f in model.fusion])
    results = dict(cost=cost.as_dict(), theta_s=cfg.theta_s, theta_obj=cfg.theta_obj, triage=cfg.triage, split_px=cfg.split_px,
                   conf_thr=cfg.conf_thr, learned=learned, conditions={})
    for cond in cfg.conditions:
        s = evaluate(model, test, cfg, cond, cost, max_images=cfg.test_images, n_vis=n_vis if cond == 'dynamic_occ' else 0)
        results['conditions'][cond] = _public(s)
        log("[test/%s] " % cond + " ".join("%s=%.4g" % (k, s[k]) for k in PUBLIC if isinstance(s.get(k), float)))
        if cond == 'dynamic':
            fig_pr(s, cfg.classes, os.path.join(run_dir, 'fig_pr_dynamic.png'))
            fig_confusion(confusion(s['_records'], cfg), cfg.classes, os.path.join(run_dir, 'fig_confusion_dynamic.png'))
            fig_reliability(s, os.path.join(run_dir, 'fig_reliability_dynamic.png'))
            A = [r['plan']['A_eff'] for r in s['_records'] if not r['plan'].get('single')]
            L = [r['plan'].get('d_lim', cfg.d_max) for r in s['_records'] if not r['plan'].get('single')]
            if A:
                results['critical_delta_px_per_frame'] = critical_delta(cfg, cost, float(np.median(A)), d_lim=float(np.median(L)))
                results['d_lim_px'] = float(np.median(L))
        if s['_vis']:
            fig_qualitative(s['_vis'], cfg.classes, os.path.join(run_dir, 'fig_qualitative'))
    if sweep:
        rows = []
        for dlt in (0.0, 6.0, 12.0, 18.0, 24.0, 32.0):
            s = evaluate(model, test, cfg, 'dynamic', cost, max_images=cfg.test_images, delta_override=dlt)
            rows.append(dict(delta=dlt, mAP50=s['mAP50'], fps=s['fps'], T_f=s['T_f']))
            log("[sweep] delta=%.0f mAP50=%.4f fps=%.2f T_f=%s" % (dlt, s['mAP50'], s['fps'], s['T_f']))
        results['sweep'] = rows
        fig_sweep(rows, os.path.join(run_dir, 'fig_sweep_velocity.png'))
    fig_training(hist, os.path.join(run_dir, 'fig_training.png'))
    with open(os.path.join(run_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=float)
    log("results written to %s" % run_dir)
    logf.close()
    return results, os.path.join(run_dir, 'best.pt')


# configurations of the ablation suite: (name, overrides, needs its own training)
SUITE = [
    ('full', {}, True),
    ('I3_single_frame', dict(temporal='none'), True),
    ('I3_concat_bottleneck', dict(temporal='concat'), True),
    ('I4_off_focal_smoothL1', dict(ugal=False), True),
    ('I1_no_entropy_link', dict(use_entropy=False), True),
    ('I2_dense_tiling', dict(tiling='dense'), False),
    ('I2_fixed_overlap', dict(overlap='fixed'), False),
    ('I2_global_only_resize', dict(tiling='none'), False),
    ('I1_no_blur_compensation', dict(compensate=False), False),
    ('velocity_from_encoder', dict(velocity='gt'), False),
]


def export_test_sets(test, cfg, out, seed=0):
    """Identical test sequences for external single-frame baselines (e.g. Ultralytics YOLO): last frame + YOLO labels."""
    cfg.seed = seed
    for cond in cfg.conditions:
        di, dl = os.path.join(out, cond, 'images'), os.path.join(out, cond, 'labels')
        os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
        for i, s in enumerate(test):
            world, boxes, labels = load_world(s, cfg)
            r = render_test_frame(world, boxes, cond, cfg, test_rng(i, cond, cfg.seed))
            img = (r['frames'][-1].transpose(1, 2, 0) * 255).round().astype(np.uint8)
            stem = os.path.splitext(os.path.basename(s['img']))[0]
            cv2.imwrite(os.path.join(di, stem + '.png'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            H, W = img.shape[:2]
            with open(os.path.join(dl, stem + '.txt'), 'w') as f:
                for (x1, y1, x2, y2), c in zip(r['boxes'], labels):
                    f.write('%d %.6f %.6f %.6f %.6f\n' % (c, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H))
        with open(os.path.join(out, cond, 'data.yaml'), 'w') as f:
            f.write('path: %s\nval: images\nnames:\n' % os.path.abspath(os.path.join(out, cond)))
            for k, n in enumerate(cfg.classes):
                f.write('  %d: %s\n' % (k, n))
        print("exported %d %s test frames to %s" % (len(test), cond, os.path.join(out, cond)))


def main(dataset_name, build_splits, defaults, argv=None):
    p = argparse.ArgumentParser(description='%s -- four-innovation dynamic defect localization pipeline' % dataset_name)
    p.add_argument('--root', default=defaults.pop('root'))
    p.add_argument('--epochs', type=int); p.add_argument('--batch', type=int); p.add_argument('--lr', type=float)
    p.add_argument('--workers', type=int); p.add_argument('--s-net', type=int, dest='s_net')
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--out', default='runs'); p.add_argument('--device', default=None)
    p.add_argument('--temporal', choices=['kalman', 'concat', 'none'])
    p.add_argument('--tiling', choices=['adaptive', 'dense', 'none'])
    p.add_argument('--triage', choices=['objectness', 'saliency'], help='map that chooses the tiles (v2.4 default: objectness)')
    p.add_argument('--split-px', type=float, dest='split_px', help='size hand-off in global-view px (default 24; 0 = v2.3 rule)')
    p.add_argument('--contain-frac', type=float, dest='contain_frac', help='drop tile boxes this much inside a larger global box (0 = off)')
    p.add_argument('--tile-batch', type=int, dest='tile_batch', help='tiles per forward pass (default 8; lower it if the GPU runs out of memory)')
    p.add_argument('--tile-max', type=int, dest='tile_max', help='largest inference tile side in px (default = training tile, 512)')
    p.add_argument('--obj-recall', type=float, dest='obj_recall', help='target recall when calibrating theta_obj (default 0.98)')
    p.add_argument('--overlap', choices=['velocity', 'fixed', 'size'])
    p.add_argument('--velocity', choices=['est', 'gt'])
    p.add_argument('--no-ugal', action='store_true'); p.add_argument('--no-entropy', action='store_true')
    p.add_argument('--no-compensate', action='store_true'); p.add_argument('--no-pretrained', action='store_true')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--backbone', choices=['resnet18', 'resnet34', 'resnet50'])
    p.add_argument('--mosaic', type=float, dest='p_mosaic', help='probability of a four-image mosaic')
    p.add_argument('--rot90', type=float, dest='p_rot90', help='probability of a random 90-degree rotation')
    p.add_argument('--no-quality', action='store_true'); p.add_argument('--no-vote', action='store_true')
    p.add_argument('--full-bptt', action='store_true', help='backbone gradients through all frames (more memory)')
    p.add_argument('--suite', choices=['single', 'ablation'], default='single')
    p.add_argument('--eval-only', action='store_true'); p.add_argument('--weights', default=None)
    p.add_argument('--val-images', type=int, dest='val_images'); p.add_argument('--test-images', type=int, dest='test_images')
    p.add_argument('--occ-frames', type=int, dest='occ_frames', help='test occluders stay on the newest N frames (default 1)')
    p.add_argument('--beta-nll', type=float, dest='beta_nll', help='beta-NLL box loss (Seitzer et al., 2022); 0.5 recommended, 0 = plain NLL')
    p.add_argument('--no-temper', action='store_true', help='rank detections by sigmoid(z) instead of the tempered posterior (eval check)')
    p.add_argument('--sweep', action='store_true', help='mAP vs line speed curve')
    p.add_argument('--realtime', action='store_true', help='enforce the deadline guard (Eq. 20) during evaluation')
    p.add_argument('--deadline-ms', type=float, dest='deadline_ms')
    p.add_argument('--name', default='', help='run name tag')
    p.add_argument('--export-test', default=None, metavar='DIR',
                   help='write the clean / dynamic / dynamic_occ test frames (last frame of each sequence) in YOLO format and exit')
    a = p.parse_args(argv)
    dev = torch.device(a.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    cfg = Cfg(name=dataset_name, out_dir=a.out, **defaults)
    for k in ('epochs', 'batch', 'lr', 'workers', 's_net', 'temporal', 'tiling', 'overlap', 'velocity', 'val_images', 'test_images',
              'deadline_ms', 'backbone', 'p_mosaic', 'p_rot90', 'occ_frames', 'beta_nll', 'triage', 'split_px', 'contain_frac',
              'tile_batch', 'obj_recall', 'tile_max'):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))
    cfg.ugal = cfg.ugal and not a.no_ugal
    cfg.use_entropy = cfg.use_entropy and not a.no_entropy
    cfg.compensate = cfg.compensate and not a.no_compensate
    cfg.pretrained = cfg.pretrained and not a.no_pretrained
    cfg.amp = cfg.amp and not a.no_amp
    cfg.enforce_deadline = a.realtime
    cfg.quality = cfg.quality and not a.no_quality
    cfg.vote = cfg.vote and not a.no_vote
    cfg.score_temper = cfg.score_temper and not a.no_temper
    cfg.tbptt = cfg.tbptt and not a.full_bptt
    cfg.run_name = a.name
    splits = build_splits(a.root)
    for k in ('train', 'val', 'test'):
        cnt = np.bincount(np.concatenate([np.asarray(s['labels'], np.int64) for s in splits[k]] or [np.zeros(0, np.int64)]),
                          minlength=len(cfg.classes))
        print("%-5s %5d images | boxes per class: %s" % (k, len(splits[k]), dict(zip(cfg.classes, cnt.tolist()))))
    if not splits['train'] or not splits['test']:
        raise SystemExit("No images found under %s -- check --root and the folder layout described in the script header." % a.root)
    if a.export_test:
        export_test_sets(splits['test'], cfg, a.export_test, seed=a.seeds[0])
        return
    os.makedirs(cfg.out_dir, exist_ok=True)
    table = []
    for seed in a.seeds:
        if a.suite == 'single':
            c = copy.deepcopy(cfg); c.seed = seed
            res, _ = run_one(c, splits, dev, weights=a.weights, train=not a.eval_only, sweep=a.sweep)
            table.append(dict(config=c.run_name or 'full', seed=seed, **{'%s/%s' % (cd, k): v for cd, m in res['conditions'].items() for k, v in m.items() if k in PUBLIC}))
        else:
            trained = {}
            for name, ov, needs_train in SUITE:
                c = copy.deepcopy(cfg); c.seed = seed; c.run_name = name
                for k, v in ov.items():
                    setattr(c, k, v)
                w = None if needs_train else trained.get('full')
                res, wpath = run_one(c, splits, dev, weights=w, train=needs_train, sweep=(a.sweep and name == 'full'))
                if needs_train:
                    trained[name] = wpath
                table.append(dict(config=name, seed=seed, **{'%s/%s' % (cd, k): v for cd, m in res['conditions'].items() for k, v in m.items() if k in PUBLIC}))
    import pandas as pd
    df = pd.DataFrame(table)
    out_csv = os.path.join(cfg.out_dir, '%s_%s_summary.csv' % (dataset_name, a.suite))
    df.to_csv(out_csv, index=False)
    if len(a.seeds) > 1:
        agg = df.drop(columns=['seed']).groupby('config').agg(['mean', 'std'])
        agg.to_csv(out_csv.replace('.csv', '_mean_std.csv'))
    print("\nSummary written to", out_csv)
    cols = [c for c in df.columns if c.split('/')[-1] in ('mAP50', 'mAP50_95', 'occ_recall', 'occluder_fp_per_img', 'fps')]
    print(df[['config', 'seed'] + cols].to_string(index=False, float_format=lambda v: '%.3f' % v))


# =====================================================================================
# 12. DATASET HELPERS used by the three dataset scripts
# =====================================================================================
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def index_images(root):
    """stem -> path for every image under root (recursive). Duplicate stems keep the first path found."""
    idx = {}
    for d, _, files in os.walk(root):
        for fn in sorted(files):
            st, ext = os.path.splitext(fn)
            if ext.lower() in IMG_EXT and st not in idx:
                idx[st] = os.path.join(d, fn)
    return idx


def find_files(root, ext='.xml', must_contain=None):
    out = []
    for d, _, files in os.walk(root):
        if must_contain and not any(m in d.replace('\\', '/').lower().split('/') for m in must_contain):
            continue
        out += [os.path.join(d, f) for f in sorted(files) if f.lower().endswith(ext)]
    return out


def parse_voc(xml_path, name_to_idx):
    """VOC XML -> (boxes [N,4] xyxy, labels [N], unknown class names). Tolerates stray whitespace and HTML wrappers."""
    import xml.etree.ElementTree as ET
    import re
    with open(xml_path, 'r', encoding='utf-8', errors='ignore') as f:
        txt = f.read()
    try:
        root = ET.fromstring(txt.strip())
    except ET.ParseError:
        # HTML-wrapped copy: keep the outermost <annotation> ... </annotation>. The match must be greedy, because
        # VOC files often nest <annotation>PCB</annotation> inside <source>.
        m = re.search(r'<annotation\b.*</annotation>', txt, flags=re.S | re.I)
        try:
            root = ET.fromstring(m.group(0)) if m else None
        except ET.ParseError:
            root = None
        if root is None:
            return None                              # empty or truncated file: the caller skips it and reports it
    boxes, labels, unknown = [], [], []
    for obj in root.iter('object'):
        nm = obj.findtext('name', default='').strip()
        k = name_to_idx(nm)
        bb = obj.find('bndbox')
        if bb is None:
            continue
        if k is None:
            unknown.append(nm); continue
        x1, y1, x2, y2 = (float(bb.findtext(t)) for t in ('xmin', 'ymin', 'xmax', 'ymax'))
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            boxes.append([x1, y1, x2, y2]); labels.append(k)
    return boxes, labels, unknown


def stratified_split(samples, fracs=(0.8, 0.1, 0.1), seed=42):
    """Fixed split, stratified by each image's most frequent class. The split never depends on the training seed."""
    rng = random.Random(seed)
    groups = {}
    for s in samples:
        key = int(np.bincount(np.asarray(s['labels'], np.int64)).argmax()) if len(s['labels']) else -1
        groups.setdefault(key, []).append(s)
    out = dict(train=[], val=[], test=[])
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda s: s['img'])
        rng.shuffle(g)
        n = len(g); n_tr = int(round(fracs[0] * n)); n_va = int(round(fracs[1] * n))
        out['train'] += g[:n_tr]; out['val'] += g[n_tr:n_tr + n_va]; out['test'] += g[n_tr + n_va:]
    for k in out:
        out[k] = sorted(out[k], key=lambda s: s['img'])
    return out


def build_voc_samples(xml_files, img_index, name_to_idx, log_unknown=True):
    samples, unknown, missing, bad = [], {}, 0, []
    for x in xml_files:
        stem = os.path.splitext(os.path.basename(x))[0]
        p = img_index.get(stem)
        if p is None:
            missing += 1; continue
        r = parse_voc(x, name_to_idx)
        if r is None:
            bad.append(x); continue
        b, l, u = r
        for n in u:
            unknown[n] = unknown.get(n, 0) + 1
        samples.append(dict(img=p, boxes=b, labels=l))
    if log_unknown and unknown:
        print("WARNING: unrecognised class names were skipped:", unknown)
    if missing:
        print("note: %d annotation files had no matching image and were skipped" % missing)
    if bad:
        print("WARNING: %d annotation files are empty or broken XML and were skipped, e.g.: %s"
              % (len(bad), ", ".join(os.path.basename(x) for x in bad[:5])))
    return samples
