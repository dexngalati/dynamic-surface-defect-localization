"""
run_ablations.py -- runs the ablation studies for the two papers, one after another, and summarises them.

Keep this file in the phd_pipeline folder, next to phd_core.py and the dataset scripts.

    python run_ablations.py paper1            # GC10-DET, Innovations 1 and 2 (no training, uses your trained models)
    python run_ablations.py paper2            # NEU-DET, Innovations 3 and 4 (retrains four models, seed 0)
    python run_ablations.py paper2 --seeds 0 1 2
    python run_ablations.py paper2motion      # NEU-DET, Kalman vs concat vs single frame at six line speeds (no training)
    python run_ablations.py paper2persist     # NEU-DET, the same three models when occluders stay on the last 2 frames
    python run_ablations.py paper2fix         # NEU-DET, can UG-AL's accuracy cost be removed? (seeds 0 1 2, about 11 h)
    python run_ablations.py paper1v2 --seeds 0   # GC10-DET, the v2.4 tiling fixes on your trained models (no training)
    python run_ablations.py paper1pku         # full-resolution PKU-PCB: trains 3 models, then the Paper 1 comparisons
    python run_ablations.py paper1pkuv3 --seeds 0   # PKU, v2.5 comparisons on the trained PKU models (no training)
    python run_ablations.py paper1v3 --seeds 0      # GC10, the same v2.5 comparisons (no training)
    python run_ablations.py paper1pkufinal    # PKU, final Paper 1 table over seeds 0 1 2 (trains seeds 1 and 2)
    python run_ablations.py paper1gc10final   # GC10, final Paper 1 table over seeds 0 1 2 (no training)
    python run_ablations.py summary           # only rebuild the summary tables from finished runs

Any other flag is passed on to every run, e.g.  python run_ablations.py paper2 --workers 0

Paper 1 switches one inference-time part off at a time and re-tests the SAME trained model, so the comparison is
exact (same weights, same test sequences). It runs on GC10-DET because only GC10's 2048 x 1000 frames use saliency
triage and tiling; NEU-DET and the PKU crops fit in one pass, so tiling ablations would change nothing there.

Paper 2 retrains the detector with one part removed. It runs on NEU-DET: the fastest dataset (about 3.5 h per model),
the steadiest across seeds, and the one where Innovation 4's uncertainty tracks box error.

The script skips any run that already has a results.json, so if a run crashes (or the computer restarts) just start
the same command again and it carries on where it stopped.
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'runs')

# name, extra flags. 'full' in paper 1 re-tests the trained model as is, with the line-speed sweep.
PAPER1 = [
    ('P1_full',             ['--sweep']),
    ('I2_dense_tiling',     ['--tiling', 'dense']),
    ('I2_fixed_overlap',    ['--overlap', 'fixed', '--sweep']),
    ('I2_global_only',      ['--tiling', 'none']),
    ('I1_no_blur_comp',     ['--no-compensate']),
    ('velocity_from_encoder', ['--velocity', 'gt']),
]
PAPER2 = [
    ('I3_single_frame',      ['--temporal', 'none']),
    ('I3_concat_bottleneck', ['--temporal', 'concat']),
    ('I4_off_focal_smoothL1', ['--no-ugal']),
    ('I1_no_entropy_link',   ['--no-entropy']),
]
# eval-only re-tests of the paper 2 models at six line speeds; third item = which trained model to load
PAPER2_MOTION = [
    ('P2_kalman_motion', ['--sweep'], 'full'),
    ('P2_concat_motion', ['--temporal', 'concat', '--sweep'], 'I3_concat_bottleneck'),
    ('P2_single_motion', ['--temporal', 'none', '--sweep'], 'I3_single_frame'),
]
# occluders that stay over the two newest frames: a two-frame window then sees no clear view of a covered defect
PAPER2_PERSIST = [
    ('P2_kalman_occ2', ['--occ-frames', '2'], 'full'),
    ('P2_concat_occ2', ['--temporal', 'concat', '--occ-frames', '2'], 'I3_concat_bottleneck'),
    ('P2_single_occ2', ['--temporal', 'none', '--occ-frames', '2'], 'I3_single_frame'),
]
# Why does UG-AL cost about 1.7 points of mAP? Two free re-tests of the full model (third item = model to load),
# then the full model retrained with beta-NLL (Seitzer et al., ICLR 2022). UG-AL off is already trained and is listed
# only so the summary shows it beside the others.
PAPER2_FIX = [
    ('P2_full_novote',       ['--no-vote'], 'full'),
    ('P2_full_untempered',   ['--no-temper'], 'full'),
    ('I4_off_focal_smoothL1', ['--no-ugal']),
    ('I4_beta_nll',          ['--beta-nll', '0.5']),
]
# Paper 1, v2.4: which map should choose the tiles, and do the size hand-off and the small-defect overlap help?
# All items re-test ONE trained model (third item), so every row has the same weights and the same test sequences.
#   P1v2_full             tiles chosen by the global pass's score map + size hand-off + fragment suppression (v2.4)
#   P1v2_saliency_triage  tiles chosen by the DIBI saliency map (Innovation 1), everything else as P1v2_full
#   P1v2_dense            every tile, no selection (upper bound on accuracy, lower bound on speed)
#   P1v2_global_only      no tiles at all (one pass over the shrunk frame)
#   P1v2_old_handoff      v2.3 hand-off: tiles answer for everything up to d_max, no fragment suppression
#   P1v2_fixed_overlap    fixed 64 px overlap instead of the speed-based one, with the line-speed sweep
#   P1v2_sal_no_blur_comp saliency-chosen tiles without blur compensation (Innovation 1 ablation where it can matter)
P1V2_ITEMS = [
    ('P1v2_full',             ['--sweep']),
    ('P1v2_saliency_triage',  ['--triage', 'saliency']),
    ('P1v2_dense',            ['--tiling', 'dense']),
    ('P1v2_global_only',      ['--tiling', 'none']),
    ('P1v2_old_handoff',      ['--split-px', '0', '--contain-frac', '0']),
    ('P1v2_fixed_overlap',    ['--overlap', 'fixed', '--sweep']),
    ('P1v2_sal_no_blur_comp', ['--triage', 'saliency', '--no-compensate']),
]
PAPER1_V2 = [(n, f, 'full') for n, f in P1V2_ITEMS]
# Paper 1, v2.5: the v2.4 size hand-off (split_px 24) cost 30 points on PKU, so tiles again answer for every defect up to
# d_max (split_px 0, the new default). Same comparisons on that basis, plus larger inference tiles for speed. The two
# P1v2 rows are already finished and are listed only so they appear in the summary:
#   P1v2_old_handoff = P1v3_full without fragment suppression; P1v2_global_only = no tiles.
P1V3_ITEMS = [
    ('P1v3_full',             ['--sweep']),
    ('P1v3_dense',            ['--tiling', 'dense']),
    ('P1v3_saliency_triage',  ['--triage', 'saliency']),
    ('P1v3_fixed_overlap',    ['--overlap', 'fixed', '--sweep']),
    ('P1v3_big_tiles',        ['--tile-max', '1024']),
    ('P1v3_dense_big_tiles',  ['--tiling', 'dense', '--tile-max', '1024']),
    ('P1v2_old_handoff',      ['--split-px', '0', '--contain-frac', '0']),
    ('P1v2_global_only',      ['--tiling', 'none']),
]
PAPER1_V3 = [(n, f, 'full') for n, f in P1V3_ITEMS]
PAPER1_PKU_V3 = [('full', [])] + PAPER1_V3          # trains any missing PKU seed first (seed 0 is already trained)
# Final Paper 1 tables (three seeds). Seed 0 of most rows is already finished. P1v3_size_overlap keeps the defect-size and
# margin terms of the overlap (Eq. 13) but drops the motion-blur term, so the sweep separates the two terms.
# On PKU the saliency-chosen tiles were identical to dense tiling (every tile kept), so that row is left out there.
P1F_COMMON = [
    ('P1v3_full',            ['--sweep']),
    ('P1v3_dense',           ['--tiling', 'dense']),
    ('P1v3_fixed_overlap',   ['--overlap', 'fixed', '--sweep']),
    ('P1v3_size_overlap',    ['--overlap', 'size', '--sweep']),
    ('P1v2_global_only',     ['--tiling', 'none']),
]
PAPER1_PKU_FINAL = [('full', [])] + [(n, f, 'full') for n, f in P1F_COMMON]
PAPER1_GC10_FINAL = [(n, f, 'full') for n, f in P1F_COMMON[:2] + [('P1v3_saliency_triage', ['--triage', 'saliency'])] + P1F_COMMON[2:]]
PAPER1_PKU = [('full', [])] + [(n, f, 'full') for n, f in P1V2_ITEMS]

STUDIES = {
    'paper1v2': dict(dataset='GC10-DET', script='full_phd_pipeline_gc10.py', configs=PAPER1_V2, eval_only=True, full='P1v2_full'),
    'paper1pku': dict(dataset='PKU-PCB-full', script='full_phd_pipeline_pku_full.py', configs=PAPER1_PKU, eval_only=False,
                      full='P1v2_full'),
    'paper1v3': dict(dataset='GC10-DET', script='full_phd_pipeline_gc10.py', configs=PAPER1_V3, eval_only=True, full='P1v3_full'),
    'paper1pkuv3': dict(dataset='PKU-PCB-full', script='full_phd_pipeline_pku_full.py', configs=PAPER1_PKU_V3, eval_only=False,
                        full='P1v3_full', hide=('full',)),
    'paper1pkufinal': dict(dataset='PKU-PCB-full', script='full_phd_pipeline_pku_full.py', configs=PAPER1_PKU_FINAL, eval_only=False,
                           full='P1v3_full', hide=('full',)),
    'paper1gc10final': dict(dataset='GC10-DET', script='full_phd_pipeline_gc10.py', configs=PAPER1_GC10_FINAL, eval_only=True,
                            full='P1v3_full'),
    'paper1': dict(dataset='GC10-DET', script='full_phd_pipeline_gc10.py', configs=PAPER1, eval_only=True, full='P1_full'),
    'paper2': dict(dataset='NEU-DET', script='full_phd_pipeline_neu.py', configs=PAPER2, eval_only=False, full='full'),
    'paper2motion': dict(dataset='NEU-DET', script='full_phd_pipeline_neu.py', configs=PAPER2_MOTION, eval_only=True,
                         full='P2_kalman_motion'),
    'paper2persist': dict(dataset='NEU-DET', script='full_phd_pipeline_neu.py', configs=PAPER2_PERSIST, eval_only=True,
                          full='P2_kalman_occ2'),
    'paper2fix': dict(dataset='NEU-DET', script='full_phd_pipeline_neu.py', configs=PAPER2_FIX, eval_only=False, full='full'),
}
CONDS = ('clean', 'dynamic', 'dynamic_occ')


def run_dir(dataset, name, seed):
    return os.path.join(RUNS, '%s_%s_seed%d' % (dataset, name, seed))


def done(dataset, name, seed):
    return os.path.exists(os.path.join(run_dir(dataset, name, seed), 'results.json'))


def run_study(key, seeds, extra=()):
    st = STUDIES[key]
    todo, failed = [], []
    for seed in seeds:
        for item in st['configs']:
            name, flags, src = item[0], item[1], (item[2] if len(item) > 2 else 'full')
            if done(st['dataset'], name, seed):
                print("already done: %s seed %d" % (name, seed))
                continue
            cmd = [sys.executable, os.path.join(HERE, st['script']), '--seeds', str(seed), '--name', name] + flags + list(extra)
            ev = st['eval_only'] or len(item) > 2          # a listed source model means: re-test it, no training
            later = False
            if ev:
                w = os.path.join(run_dir(st['dataset'], src, seed), 'best.pt')
                trained_here = any(len(c) == 2 and c[0] == src for c in st['configs']) and not st['eval_only']
                if not os.path.exists(w):
                    if not trained_here:
                        print("Missing trained model %s -- skipping %s seed %d." % (w, name, seed))
                        continue
                    later = True                           # this study trains it first
                cmd += ['--eval-only', '--weights', w]
            todo.append((name, seed, cmd, ev, later))
    # quick re-tests of existing models first, then training runs, then re-tests of the models just trained
    # (each seed's re-tests run right after that seed's training, so the first results arrive early)
    todo.sort(key=lambda r: (0, r[1], 0) if (r[3] and not r[4]) else (1, r[1], 0 if not r[3] else 1))
    todo = [r[:4] for r in todo]
    print("\n%d runs to do for %s on %s.\n" % (len(todo), key, st['dataset']))
    for k, (name, seed, cmd, _) in enumerate(todo, 1):
        print("=" * 100)
        print("[%d/%d] %s, seed %d  (%s)" % (k, len(todo), name, seed, time.strftime('%H:%M')))
        print("=" * 100, flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=HERE)
        if rc != 0 or not done(st['dataset'], name, seed):
            failed.append((name, seed))
            print("!! %s seed %d did not finish (exit code %s). Start the same command again later to retry it." % (name, seed, rc))
        else:
            print("finished %s seed %d in %.0f min" % (name, seed, (time.time() - t0) / 60))
    summarise(key)
    if failed:
        print("\nRuns that did not finish: %s" % ", ".join("%s seed %d" % f for f in failed))


def mean_sd(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else None
    return m, sd


def summarise(key):
    st = STUDIES[key]
    names = [st['full']] + [c[0] for c in st['configs'] if c[0] != st['full'] and c[0] not in st.get('hide', ())]
    found, sweep_rows = {}, []
    for name in names:
        for path in sorted(glob.glob(os.path.join(RUNS, '%s_%s_seed*' % (st['dataset'], name)))):
            f = os.path.join(path, 'results.json')
            if not os.path.exists(f):
                continue
            m = re.search(r'_seed(\d+)$', path)
            if not m:                                    # e.g. a folder named by mistake; not one of these runs
                continue
            seed = int(m.group(1))
            r = json.load(open(f))
            found.setdefault(name, {})[seed] = r
            for s in r.get('sweep', []):
                sweep_rows.append(dict(config=name, seed=seed, **s))
    ablated = [n for n in names if n != st['full'] and n in found]
    common = set.intersection(*[set(found[n]) for n in ablated]) if ablated else None
    groups = []                       # compare like with like: the full model on the seeds the ablations have
    for name in names:
        if name not in found:
            continue
        seeds = sorted(found[name]) if common is None else sorted(set(found[name]) & common) or sorted(found[name])
        groups.append((name, {k: found[name][k] for k in seeds}))
        if name == st['full'] and common is not None and len(found[name]) > len(seeds):
            groups.append((name + ' (all seeds)', found[name]))
    rows = []
    for name, per_seed in groups:
        row = dict(config=name, seeds=len(per_seed))
        for c in CONDS:
            for m in ('mAP50', 'mAP50_95', 'mAP50_small', 'mAP50_large', 'fps', 'T_f', 'pixel_ratio', 'triage_recall', 'occ_recall',
                      'ece', 'unc_err_spearman'):
                vals = [r['conditions'].get(c, {}).get(m) for r in per_seed.values()]
                mu, sd = mean_sd(vals)
                row['%s/%s' % (c, m)] = mu
                row['%s/%s_sd' % (c, m)] = sd
        rows.append(row)
    if not rows:
        print("No finished runs for %s yet." % key)
        return
    out = os.path.join(RUNS, 'ablation_%s_%s.csv' % (key, st['dataset']))
    cols = list(rows[0].keys())
    with open(out, 'w') as f:
        f.write(','.join(cols) + '\n')
        for r in rows:
            f.write(','.join('' if r.get(c) is None else str(r.get(c)) for c in cols) + '\n')
    if sweep_rows:
        out2 = out.replace('.csv', '_sweep.csv')
        cols2 = list(sweep_rows[0].keys())
        with open(out2, 'w') as f:
            f.write(','.join(cols2) + '\n')
            for r in sweep_rows:
                f.write(','.join(str(r.get(c, '')) for c in cols2) + '\n')
    pct = lambda r, k: '   n/a   ' if r.get(k) is None else ('%5.1f' % (100 * r[k]) + (' ±%4.1f' % (100 * r[k + '_sd']) if r.get(k + '_sd') is not None else '      '))
    print("\nAblation summary, %s (%s): mean ± sd over seeds, in %%" % (key, st['dataset']))
    print("%-24s %5s  %-13s %-13s %-13s %-13s %-13s %-12s %7s %6s" % ('config', 'seeds', 'clean mAP50', 'dyn mAP50', 'dyn mAP50-95', 'occ mAP50', 'hidden found', 'unc-err rho', 'dyn fps', 'tiles'))
    for r in rows:
        fps, tf = r.get('dynamic/fps'), r.get('dynamic/T_f')
        rho, rsd = r.get('dynamic/unc_err_spearman'), r.get('dynamic/unc_err_spearman_sd')
        rho_s = '   n/a' if rho is None else ('%5.2f' % rho + (' ±%4.2f' % rsd if rsd is not None else ''))
        print("%-24s %5d  %-13s %-13s %-13s %-13s %-13s %-12s %7s %6s" % (r['config'], r['seeds'], pct(r, 'clean/mAP50'), pct(r, 'dynamic/mAP50'),
              pct(r, 'dynamic/mAP50_95'), pct(r, 'dynamic_occ/mAP50'), pct(r, 'dynamic_occ/occ_recall'), rho_s, '' if fps is None else '%.2f' % fps,
              '' if tf is None or (isinstance(tf, float) and math.isnan(tf)) else '%.1f' % tf))
    if any(r.get('dynamic/mAP50_small') is not None for r in rows):
        print("\nTiling detail (dynamic condition): defects smaller / larger than the hand-off size d_lim, tile statistics")
        print("%-24s %-13s %-13s %-13s %7s %7s" % ('config', 'small mAP50', 'large mAP50', 'tiles keep', 'tiles', 'pixels'))
        for r in rows:
            tr = r.get('dynamic/triage_recall')
            print("%-24s %-13s %-13s %-13s %7s %7s" % (r['config'], pct(r, 'dynamic/mAP50_small'), pct(r, 'dynamic/mAP50_large'),
                  '   n/a' if tr is None or (isinstance(tr, float) and math.isnan(tr)) else '%5.1f%%' % (100 * tr),
                  '' if r.get('dynamic/T_f') is None else '%.1f' % r['dynamic/T_f'],
                  '' if r.get('dynamic/pixel_ratio') is None else '%.2f' % r['dynamic/pixel_ratio']))
        print("('tiles keep' = share of tile-sized defects that lie whole inside a chosen tile; 'pixels' = tile pixels / frame pixels)")
    if sweep_rows:
        deltas = sorted({r['delta'] for r in sweep_rows})
        print("\nmAP50 (%%) under the dynamic condition at each line speed (px per frame), mean over seeds")
        print("%-24s " % 'config' + ' '.join('%7s' % ('d=%g' % d) for d in deltas))
        for name in names:
            line = []
            for d in deltas:
                v = [r['mAP50'] for r in sweep_rows if r['config'] == name and r['delta'] == d]
                line.append('%7.1f' % (100 * sum(v) / len(v)) if v else '       ')
            if any(x.strip() for x in line):
                print("%-24s " % name + ' '.join(line))
    print("\nWritten to %s" % out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('study', choices=['paper1', 'paper1v2', 'paper1pku', 'paper1v3', 'paper1pkuv3', 'paper1pkufinal', 'paper1gc10final',
                                     'paper2', 'paper2motion', 'paper2persist', 'paper2fix', 'summary'])
    p.add_argument('--seeds', type=int, nargs='+', default=None,
                   help='paper1, paper1v2, paper1pku and paper2fix default: 0 1 2; the other studies default: 0')
    a, extra = p.parse_known_args()
    if a.study == 'summary':
        for k in STUDIES:
            summarise(k)
    else:
        run_study(a.study, a.seeds if a.seeds is not None else
                  ([0, 1, 2] if a.study in ('paper1', 'paper1v2', 'paper1pku', 'paper1v3', 'paper1pkuv3', 'paper1pkufinal',
                                            'paper1gc10final', 'paper2fix') else [0]), extra)
