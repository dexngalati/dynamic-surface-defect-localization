"""Paper 1: paired containment of blur-extended defect boxes, without training.

Keep this file NEXT TO phd_pipeline. Run with the same Python environment as
the experiment. See --help for examples. The pipeline, data and runs are inputs.
"""
import argparse
import csv
import hashlib
import importlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
DATA = {"pku": ("PKU-PCB-full", "full_phd_pipeline_pku_full"),
        "gc10": ("GC10-DET", "full_phd_pipeline_gc10")}
SAVED = {"full": ("full", "velocity"), "size": ("size_overlap", "size"),
         "fixed": ("fixed_overlap", "fixed")}
CONTROLS = ("size_matched", "size", "fixed")
SWEEP = (0, 6, 12, 18, 24, 32)
SHAPES = ("plain", "blur", "context", "blur_context", "kernel", "kernel_context")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dataset", choices=["pku", "gc10", "both"], default="both",
                        help="pku uses only full-resolution board-disjoint PKU-PCB-full")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--conditions", nargs="+", default=["dynamic"],
                        choices=["clean", "dynamic", "dynamic_occ", "sweep"],
                        help="sweep = dynamic render at 0, 6, 12, 18, 24 and 32 px/frame")
    parser.add_argument("--limit", type=int, default=0, help="First N test images for a smoke test (0 = all)")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--check-plan", action="store_true",
                        help="Also run original detect_frame on the first tiled frame per seed/dataset\n"
                             "and require exactly the same tiles for all three archived rules.")
    parser.add_argument("--pipeline", type=Path, default=HERE / "phd_pipeline")
    parser.add_argument("--output", type=Path, default=HERE / "blur_containment_results",
                        help="Parent of a NEW timestamped directory outside phd_pipeline")
    a = parser.parse_args()
    if a.limit < 0 or min(a.seeds) < 0:
        parser.error("Limit and seed must be nonnegative.")
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.conditions)) != len(a.conditions):
        parser.error("Each seed and condition must be specified only once.")
    a.pipeline = a.pipeline.resolve()
    a.output = a.output.resolve()
    if not (a.pipeline / "phd_core.py").is_file():
        parser.error(f"Could not find phd_core.py in {a.pipeline}")
    if a.output.is_relative_to(a.pipeline):
        parser.error("Choose an output directory outside the original pipeline.")
    return a


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


class Tables:
    """Stream new CSV files only; retain just the short paired summary for aggregation."""
    def __init__(self, root, stack):
        self.root, self.stack = root, stack
        self.writers, self.files, self.pairs = {}, [], []
        self.warnings = []

    def add(self, name, row):
        if name not in self.writers:
            f = self.stack.enter_context((self.root / (name + ".csv")).open("x", newline="", encoding="utf-8"))
            self.files.append(f)
            self.writers[name] = csv.DictWriter(f, fieldnames=list(row))
            self.writers[name].writeheader()
        self.writers[name].writerow(row)
        if name == "paired":
            self.pairs.append(row)

    def flush(self):
        for f in self.files:
            f.flush()


def load_run(pc, runs, name, seed, device):
    import torch
    # P1v3 is evaluation-only. It reused the full training run for this seed.
    checkpoint = runs / f"{name}_full_seed{seed}" / "best.pt"
    policies, references, provenance = {}, {}, {}
    common = None
    for rule, (suffix, mode) in SAVED.items():
        folder = runs / f"{name}_P1v3_{suffix}_seed{seed}"
        raw = read_json(folder / "config.json")
        ref = read_json(folder / "results.json")
        if (raw["name"], raw["seed"], raw["overlap"]) != (name, seed, mode):
            raise ValueError(f"Mismatched experiment: {folder}")
        # config.json was saved BEFORE validation calibration.
        for field in ("theta_obj", "theta_s", "conf_thr", "split_px"):
            raw[field] = ref[field]
        raw["pretrained"] = False  # Strict checkpoint load supplies the backbone too.
        cfg = pc.Cfg(**raw)
        if (cfg.tiling, cfg.triage, cfg.velocity, cfg.test_images) != ("adaptive", "objectness", "est", 0):
            raise ValueError(f"Expected full-test, estimated-speed objectness planning: {folder}")
        # Detection confidence is applied downstream of planning, so it may differ.
        same = {k: v for k, v in raw.items() if k not in ("run_name", "overlap", "conf_thr")}
        if common is not None and same != common:
            diff = [k for k in set(same) | set(common) if same.get(k) != common.get(k)]
            raise ValueError(f"Cannot share the global pass: {folder}, differences {diff}")
        common = same
        policies[rule] = (cfg, pc.CostModel(**ref["cost"]))
        references[rule] = ref
        provenance[rule] = dict(folder=folder.name, cost=ref["cost"], theta_obj=cfg.theta_obj,
                                config_sha256=digest(folder / "config.json"),
                                results_sha256=digest(folder / "results.json"))
    # Isolate the overlap term: identical calibrated cost function and selector.
    policies["size_matched"] = (policies["size"][0], policies["full"][1])
    cfg = policies["full"][0]
    pc.seed_everything(seed)
    model = pc.Detector(cfg)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    meta = dict(dataset=name, seed=seed, checkpoint=str(checkpoint), sha256=digest(checkpoint),
                exposure=cfg.exposure, margin=cfg.margin, d_max=cfg.d_max, plan_ds=cfg.plan_ds,
                fixed_overlap=cfg.fixed_overlap, settings=provenance)
    return model, policies, references, meta


def global_plans(pc, model, frames, estimated, policies):
    """Same global branch as phd_core.detect_frame. Local detection cannot change the tile plan."""
    import torch
    import torch.nn.functional as F
    cfg = policies["full"][0]
    _, _, h, w = frames.shape
    g = pc.global_scale(h, w, cfg)
    if g >= 1.0:  # As in pc.summarize: single-pass images have no local triage statistic.
        return None
    device = next(model.parameters()).device
    x = F.interpolate(torch.from_numpy(frames).to(device), scale_factor=g, mode="area")
    hv, wv = (math.ceil(n / cfg.stride) for n in x.shape[-2:])
    x = pc._pad_canvas(x, pc.PAD_VALUE / 255.0, cfg.s_net)[None]
    _, out = model.infer(x, torch.tensor([estimated * g], device=device),
                         torch.tensor([pc.blur_len(estimated, cfg) * g], device=device), return_out=True)
    scores = pc.objectness_map(model, out, cfg)[..., :hv, :wv]
    limit = pc.local_limit(cfg, g)
    return {key: pc.plan_tiles(scores, g / cfg.stride, h, w, estimated, c, cost,
                               theta=c.theta_obj, d_lim=limit)
            for key, (c, cost) in policies.items()}


def verify_plans(pc, model, frames, estimated, policies, plans):
    for key in SAVED:
        cfg, cost = policies[key]
        ref = pc.detect_frame(model, frames, estimated, cfg, cost, want_maps=False)["plan"]
        for field in ("tiles", "s", "o", "T_f", "d_lim"):
            if plans[key][field] != ref[field]:
                raise RuntimeError(f"Plan check failed for {key}: {field}")
    print("  Plan check passed for full, size and fixed.", flush=True)


def kernel_radius(pc, ell):
    """Actual outermost nonzero horizontal tap of the renderer, in pixels."""
    kernel = pc.motion_kernel(ell)
    if kernel is None:
        return 0
    taps = kernel[0]
    return max(abs(i - len(taps) // 2) for i, value in enumerate(taps) if value > 0)


def footprints(box, ell, margin, radius):
    # Ell and margin are TOTAL lengths across two edges, not per-side pads.
    x1, y1, x2, y2 = map(float, box)
    def expand(dx, dy):
        return x1 - dx, y1 - dy, x2 + dx, y2 + dy
    m, b = margin / 2, ell / 2
    return {"plain": expand(0, 0), "blur": expand(b, 0), "context": expand(m, m),
            "blur_context": expand(b + m, m), "kernel": expand(radius, 0),
            "kernel_context": expand(radius + m, m)}


def contained(box, tiles):
    """Touching a tile edge is allowed. Different tiles cannot cover different parts."""
    x1, y1, x2, y2 = box
    return any(x <= x1 and y <= y1 and x + side >= x2 and y + side >= y2
               for x, y, side in tiles)


def record_box(tables, counts, row, shapes, plans, w, h):
    for shape, box in shapes.items():
        inside = 0 <= box[0] and 0 <= box[1] and box[2] <= w and box[3] <= h
        row[shape + "_in_frame"] = int(inside)
        hits = {k: int(inside and contained(box, p["tiles"])) for k, p in plans.items()}
        for rule, hit in hits.items():
            row[shape + "_" + rule] = hit
        for scope in (("all", "in_frame") if inside else ("all",)):
            c = counts[shape, scope]
            c["n"] += 1
            c.update(hits)
            for control in CONTROLS:
                c[control + "_win"] += hits["full"] > hits[control]
                c[control + "_loss"] += hits["full"] < hits[control]
    tables.add("boxes", row)


def report(tables, key, counts, totals, n_images, refs, speed, complete):
    n = totals["tiled"]
    if not n:
        raise ValueError("No tiled images. Check the dataset, native resolution and --limit.")
    tiles = {k: totals[k] / n for k in (*SAVED, "size_matched")}
    for rule, mean_tiles in tiles.items():
        row = dict(**key, rule=rule, images=n_images, tiled_frames=n,
                   eligible=counts["plain", "all"]["n"], tiles_per_frame=mean_tiles,
                   mean_overlap_px=totals[rule + "_o"] / n)
        for shape in SHAPES:
            for scope in ("all", "in_frame"):
                c = counts[shape, scope]
                prefix = shape if scope == "all" else shape + "_in_frame"
                row[prefix + "_n"] = c["n"]
                row[prefix + "_hits"] = c[rule]
                row[prefix + "_pct"] = 100 * c[rule] / c["n"] if c["n"] else None
        tables.add("summary", row)
        if complete and rule in refs:
            if speed is None:
                old = refs[rule]["conditions"][key["condition"]]
            else:
                old = next((r for r in refs[rule].get("sweep", []) if r["delta"] == speed), {})
            for metric, value in (("T_f", mean_tiles), ("triage_recall", row["plain_pct"])):
                if metric not in old:
                    continue
                if metric == "triage_recall" and value is not None:
                    value /= 100
                ok = value is not None and math.isclose(value, old[metric], abs_tol=1e-8)
                tables.add("replay_check", dict(**key, rule=rule, metric=metric,
                                               archived=old[metric], measured=value, matches=int(ok)))
                if not ok:
                    msg = f"{key} {rule}: {metric}={value}, archive={old[metric]}"
                    tables.warnings.append(msg)
                    print("  REPLAY DIFFERENCE:", msg, flush=True)

    for (shape, scope), c in counts.items():
        if not c["n"]:
            continue
        for ctl in CONTROLS:
            wins, losses = c[ctl + "_win"], c[ctl + "_loss"]
            better = 100 * (wins - losses) / c["n"]
            pair = dict(**key, footprint=shape, scope=scope, control=ctl, n=c["n"],
                        full_hits=c["full"], control_hits=c[ctl], full_only=wins, control_only=losses,
                        both_hit=c["full"] - wins, both_miss=c["n"] - c["full"] - losses,
                        full_pct=100 * c["full"] / c["n"], control_pct=100 * c[ctl] / c["n"],
                        delta_pp=better, full_tiles=tiles["full"], control_tiles=tiles[ctl],
                        extra_tiles_per_frame=tiles["full"] - tiles[ctl])
            tables.add("paired", pair)
            if shape in ("blur", "blur_context") and scope == "in_frame" and ctl == "size_matched":
                print(f"  {shape}, in frame: full {c['full']}/{c['n']}, size_matched "
                      f"{c[ctl]}/{c['n']}, gain/loss {wins}/{losses}, {better:+.3f} pp", flush=True)
    if not counts["plain", "all"]["n"]:
        print("  No eligible annotations in this subset. Increase --limit.", flush=True)
    tables.flush()


def aggregate(tables):
    groups = defaultdict(list)
    fields = ("dataset", "condition", "footprint", "scope", "control")
    for row in tables.pairs:
        groups[tuple(row[k] for k in fields)].append(row)
    for key, items in groups.items():
        result = dict(zip(fields, key))
        result["n_seeds"] = len(items)
        result["seeds"] = " ".join(str(r["seed"]) for r in items)
        for field in ("full_pct", "control_pct", "delta_pp", "full_tiles", "control_tiles", "extra_tiles_per_frame"):
            values = [r[field] for r in items]
            result[field + "_mean"] = statistics.mean(values)
            result[field + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        tables.add("across_seeds", result)


def evaluate(pc, tables, samples, args, run, condition, speed, check):
    model, policies, refs, meta = run
    cfg = policies["full"][0]
    case = condition if speed is None else f"dynamic_{speed}"
    key = dict(dataset=cfg.name, seed=cfg.seed, condition=case)
    used = samples[:args.limit or None]  # Retain the original test indices for the renderer.
    print(f"{cfg.name}, seed {cfg.seed}, {case}, {len(used)}/{len(samples)} images", flush=True)
    totals, counts = Counter(), defaultdict(Counter)
    for i, sample in enumerate(used):
        world, boxes, labels = pc.load_world(sample, cfg)
        h, w = world.shape[:2]
        rng = pc.test_rng(i, condition, cfg.seed)
        r = pc.render_test_frame(world, boxes, condition, cfg, rng, delta=speed)
        estimated = pc.estimate_delta(r["frames"].transpose(0, 2, 3, 1))
        plans = global_plans(pc, model, r["frames"], estimated, policies)
        if plans is None:
            continue
        if check and not meta.get("plan_check"):
            verify_plans(pc, model, r["frames"], estimated, policies, plans)
            meta["plan_check"] = dict(condition=case, test_index=i, matched=list(SAVED))
        totals["tiled"] += 1
        limit = plans["full"]["d_lim"]
        radius = kernel_radius(pc, r["ell"])
        info = dict(**key, test_index=i, image=Path(sample["img"]).name, width=w, height=h,
                    delta_true=r["delta"], delta_est=estimated, blur_length=r["ell"],
                    kernel_radius=radius, d_lim=limit, margin=cfg.margin)
        eligible = 0
        for j, (box, label) in enumerate(zip(r["boxes"], labels)):
            if max(box[2] - box[0], box[3] - box[1]) >= limit:
                continue
            eligible += 1
            row = dict(**info, box_index=j, defect=cfg.classes[int(label)], x1=box[0], y1=box[1],
                       x2=box[2], y2=box[3])
            shapes = footprints(box, r["ell"], cfg.margin, radius)
            record_box(tables, counts, row, shapes, plans, w, h)
        for rule, plan in plans.items():
            totals[rule] += plan["T_f"]
            totals[rule + "_o"] += plan["o"]
            tables.add("frames", dict(**info, rule=rule, annotated=len(boxes), eligible=eligible,
                                      overlap_px=plan["o"], requested_px=plan["o_required"],
                                      tile_side=plan["s"], tiles=plan["T_f"], dropped=plan["dropped"]))
        del r, world
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(used)}", flush=True)
    report(tables, key, counts, totals, len(used), refs, speed, len(used) == len(samples))


def main():
    args = arguments()
    sys.path.insert(0, str(args.pipeline))
    import torch
    import phd_core as pc
    if Path(pc.__file__).resolve() != (args.pipeline / "phd_core.py").resolve():
        raise RuntimeError("Unexpected pipeline module.")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Try --device cpu or check your PyTorch environment.")
    root = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True, exist_ok=False)
    print(f"Output: {root}\nDevice: {device}", flush=True)
    manifest = dict(status="running", arguments=vars(args), python=sys.version, torch=torch.__version__,
                    device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                    numpy=pc.np.__version__, opencv=pc.cv2.__version__, script_sha256=digest(Path(__file__)),
                    core_sha256=digest(Path(pc.__file__)), runs=[], splits={})
    def save():
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    save()
    with ExitStack() as stack, torch.no_grad():
        tables = Tables(root, stack)
        manifest["replay_differences"] = tables.warnings
        for tag in (DATA if args.dataset == "both" else [args.dataset]):
            name, module = DATA[tag]
            loader = importlib.import_module(module)
            samples = loader.build_splits(str(args.pipeline / name))["test"]
            manifest["splits"][name] = dict(test_images=len(samples), loader_sha256=digest(Path(loader.__file__)),
                                             annotations=sum(len(s["boxes"]) for s in samples))
            for seed in args.seeds:
                run = load_run(pc, args.pipeline / "runs", name, seed, device)
                for rule, ref in run[2].items():
                    expected = int(ref["conditions"]["dynamic"]["n_images"])
                    if len(samples) != expected:
                        raise ValueError(f"{name} {rule}: found {len(samples)} test images, expected {expected}")
                manifest["runs"].append(run[3])
                save()
                for cond in args.conditions:
                    for speed in SWEEP if cond == "sweep" else (None,):
                        evaluate(pc, tables, samples, args, run, "dynamic" if cond == "sweep" else cond,
                                 speed, args.check_plan)
                        save()
                del run
        aggregate(tables)
    manifest["status"] = "completed_with_replay_differences" if tables.warnings else "completed"
    save()
    print(f"Done. Results: {root}")
    if tables.warnings:
        print("Review replay_check.csv before interpreting these results.")
    elif "replay_check" in tables.writers:
        print("All available full-test replay checks matched.")
    else:
        print("Subset only. No comparison to archived full-test metrics.")


if __name__ == "__main__":
    main()
