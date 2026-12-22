"""Target-start variants of accuracy-optimized deduplication on one <base, target> pair
(the Greedy-1 and IAOD-T baselines; public validation set).

The pass starts from the target and replaces its blocks by the nearest base block in descending
saliency.  Step 1 (pass1.tsv) is the single greedy pass, reported as Greedy-1.  Steps 2 and 3
shortlist the k best-measured replacements and replay them from the original target
(pass3_k*.tsv), reported as IAOD-T.

Run from the repository root with the usual DP_Dedup arguments (--task_type ...), e.g.
    IAOD_JSON=pairs/vit_s0_t1.json IAOD_OUT=runs/target_start/vit_s0_t1 \
        python accuracy_optimized/iaod_target_start.py --task_type vision_vit \
        --output_dir runs/target_start/vit_s0_t1/hf

Environment variables:
  IAOD_JSON     pair json: entry "0" = base model, entry "1" = target model
  IAOD_OUT      output directory (pass1.tsv, pass3_k*.tsv, results.json)
  IAOD_K        comma list of shortlist sizes, default "15,30"
  IAOD_MARGIN   margin added to the floor (accept needs acc > floor), default 0
  IAOD_FLOOR    "max" (default): floor = max(u_target, u_base), the utility floor of IAOD;
                "target": floor = u_target
  IAOD_CEILING  "0" (default): no ceiling; "1": also require acc <= u_base
  IAOD_SMOKE    if > 0, probe only this many blocks in step 1 (smoke test)
The defaults are the setting reported in the paper.  Step 1 is resumable from pass1.tsv.
"""
import os, sys, json, time
os.environ["WANDB_DISABLED"] = "true"
os.environ["TQDM_DISABLE"] = "1"
sys.path.insert(0, os.getcwd())
import numpy as np

JSON_PATH = os.environ["IAOD_JSON"]
OUT = os.environ["IAOD_OUT"]
KS = [int(x) for x in os.environ.get("IAOD_K", "15,30").split(",") if x]
MARGIN = float(os.environ.get("IAOD_MARGIN", "0"))
CEIL = os.environ.get("IAOD_CEILING", "0") == "1"
FLOOR_MODE = os.environ.get("IAOD_FLOOR", "max")
assert FLOOR_MODE in ("target", "max"), FLOOR_MODE
SMOKE = int(os.environ.get("IAOD_SMOKE", "0"))
os.makedirs(OUT, exist_ok=True)


def load_models_info(model_args):
    return list(json.load(open(JSON_PATH)).values())


import utils.common as common  # noqa: E402
common.load_models_info = load_models_info
from utils.parse_args import parse_args  # noqa: E402
from utils.blocker import block_model_1d  # noqa: E402
from utils.common import (  # noqa: E402
    load_model, merge_model_storage, merge_base_model_storage,
    separate_blocks, compute_compression_ratio, set_model_args,
)


# cache loaded models per path: the stock vision evaluate() reloads the checkpoint from disk on
# every call; reconstruct_weight() rewrites every blocked parameter, so a cached model is safe.
_MODEL_CACHE = {}
def _cached_load_model(model_info):
    key = model_info["model_path"]
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = load_model(model_info)
    return _MODEL_CACHE[key]
import vision_task_utils.evaluate as _vev  # noqa: E402
_vev.load_model = _cached_load_model


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t_start = time.time()
    model_args, data_args, training_args = parse_args()
    infos = load_models_info(model_args)
    base_info, tgt_info = infos[0], infos[1]
    log(f"base={base_info['model_path']} target={tgt_info['model_path']}")

    # ---- block storages -------------------------------------------------
    base_model = load_model(base_info)[0]
    base_storage = block_model_1d(model_args.block_size, base_model)
    n_base = base_storage["blocks"].shape[0]
    base_model_storage = merge_base_model_storage(
        {"blocks": None, "untouched_weights": None}, base_storage)
    del base_model

    model, eval_fn, sens_fn = load_model(tgt_info)
    cur_storage = block_model_1d(model_args.block_size, model)
    set_model_args(model_args, model, cur_storage)
    storage = merge_model_storage(base_model_storage, cur_storage)
    start, end = storage["model_range"][1], storage["model_range"][2]
    n_tgt = end - start
    base_blocks = storage["blocks"][:n_base]
    log(f"n_base_blocks={n_base} n_target_blocks={n_tgt} block_size={model_args.block_size}")

    def evaluate(info, constitution):
        data_args.task_name = info["task_name"]
        model_args.model_name_or_path = info["model_path"]
        t0 = time.time()
        acc = eval_fn(data_args, model_args, training_args, info, constitution, storage)
        return float(acc), time.time() - t0

    identity = list(range(start, end))

    # ---- original utilities (measured, not taken from the json) ---------
    u_tgt, dt = evaluate(tgt_info, identity)
    log(f"target original acc={u_tgt:.5f} ({dt:.1f}s)")
    u_base, dt = evaluate(base_info, None)
    log(f"base original acc={u_base:.5f} ({dt:.1f}s)")
    floor = (max(u_tgt, u_base) if FLOOR_MODE == "max" else u_tgt) + MARGIN
    ceiling = u_base if CEIL else 1.0
    log(f"floor={floor:.5f} (mode={FLOOR_MODE}) ceiling={ceiling:.5f} (enforced={CEIL})")

    # ---- saliency order (descending) -------------------------------------
    data_args.task_name = tgt_info["task_name"]
    model_args.model_name_or_path = tgt_info["model_path"]
    measures, _ = sens_fn(tgt_info, training_args.sensitivity_measure,
                          skip_embeds=False, return_n_embed_blocks=False)
    block_sens = np.linalg.norm(measures, axis=1)
    n_zero = int(np.sum(np.all(measures == 0, axis=1)))
    order = [int(start + i) for i in np.argsort(-block_sens, kind="stable")]
    log(f"saliency computed ({training_args.sensitivity_measure}); all-zero blocks={n_zero}")

    def nearest_base(i):
        d = np.linalg.norm(base_blocks - storage["blocks"][i], axis=1)
        return int(np.argmin(d)), float(d.min())

    def accept(acc):
        return acc > floor and acc <= ceiling

    # ---- Step 1: measuring pass -----------------------------------------
    p1_path = os.path.join(OUT, "pass1.tsv")
    done = {}
    if os.path.exists(p1_path):
        for line in open(p1_path):
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            done[int(f[1])] = (int(f[2]), float(f[3]), f[4] == "1")
        log(f"resuming step 1: {len(done)} probes already logged")
    else:
        with open(p1_path, "w") as fh:
            fh.write("# rank\ti\tj\tacc\tkept\tdist\tsec\n")

    cur = identity.copy()
    kept, score, pair = [], {}, {}
    n_eval1, t_eval1 = 0, 0.0
    todo = order[:SMOKE] if SMOKE else order
    for rank, i in enumerate(todo):
        if i in done:
            j, acc, ok = done[i]
            dist, dt = float("nan"), 0.0
        else:
            j, dist = nearest_base(i)
            temp = [j if c == i else c for c in cur]
            acc, dt = evaluate(tgt_info, temp)
            n_eval1 += 1
            t_eval1 += dt
            ok = accept(acc)
            with open(p1_path, "a") as fh:
                fh.write(f"{rank}\t{i}\t{j}\t{acc:.6f}\t{int(ok)}\t{dist:.4f}\t{dt:.1f}\n")
        score[i], pair[i] = acc, j
        if ok:
            cur = [j if c == i else c for c in cur]
            kept.append(i)
        log(f"step1 {rank+1}/{len(todo)} block {i}->{j} acc={acc:.5f} {'KEPT' if ok else 'rolled back'} (kept so far {len(kept)})")
    n_new1, _ = separate_blocks(cur, n_base)
    cr1 = compute_compression_ratio(n_new1, model_args.block_size,
                                    model_args.untouched_weights, model_args.n_original_weights)
    acc1 = score[kept[-1]] if kept else u_tgt
    log(f"step1 done: acc={acc1:.5f} kept={len(kept)} n_new_blocks={n_new1} cr={cr1:.4f} evals={n_eval1} ({t_eval1/60:.1f} min)")

    results = {
        "base": base_info["model_path"], "target": tgt_info["model_path"],
        "u_target": u_tgt, "u_base": u_base, "floor": floor, "ceiling": ceiling,
        "margin": MARGIN, "ceiling_enforced": CEIL, "floor_mode": FLOOR_MODE, "n_base_blocks": n_base,
        "n_target_blocks": n_tgt, "all_zero_saliency_blocks": n_zero,
        "step1": {"acc": acc1, "kept": kept, "n_kept": len(kept), "n_new_blocks": n_new1,
                  "cr": cr1, "n_evals": len(todo), "eval_seconds": t_eval1},
        "shortlists": {},
    }

    # ---- Step 2 + 3 for each k ----------------------------------------------
    rejected = [i for i in todo if i not in kept]
    kept_sorted = sorted(kept, key=lambda i: -score[i])
    rej_sorted = sorted(rejected, key=lambda i: -score[i])
    for k in KS:
        S = set(kept_sorted[:k] + rej_sorted[:max(0, k - len(kept_sorted))])
        cur = identity.copy()
        acc_cur, n_eval3, t_eval3, accepted = u_tgt, 0, 0.0, []
        p3_path = os.path.join(OUT, f"pass3_k{k}.tsv")
        with open(p3_path, "w") as fh:
            fh.write("# i\tj\tscore_step1\tacc\taccepted\tsec\n")
        for i in order:
            if i not in S:
                continue
            j = pair[i]
            temp = [j if c == i else c for c in cur]
            acc, dt = evaluate(tgt_info, temp)
            n_eval3 += 1
            t_eval3 += dt
            ok = accept(acc)
            if ok:
                cur, acc_cur = temp, acc
                accepted.append(i)
            with open(p3_path, "a") as fh:
                fh.write(f"{i}\t{j}\t{score[i]:.6f}\t{acc:.6f}\t{int(ok)}\t{dt:.1f}\n")
            log(f"step3 k={k} block {i}->{j} acc={acc:.5f} {'ACCEPT' if ok else 'reject'}")
        n_new3, _ = separate_blocks(cur, n_base)
        cr3 = compute_compression_ratio(n_new3, model_args.block_size,
                                        model_args.untouched_weights, model_args.n_original_weights)
        log(f"k={k}: acc={acc_cur:.5f} accepted={len(accepted)} n_new_blocks={n_new3} cr={cr3:.4f} evals={n_eval3} ({t_eval3/60:.1f} min)")
        results["shortlists"][str(k)] = {
            "shortlist": sorted(S), "acc": acc_cur, "accepted": accepted,
            "n_accepted": len(accepted), "n_new_blocks": n_new3, "cr": cr3,
            "n_evals": n_eval3, "eval_seconds": t_eval3,
            "total_validations": len(todo) + n_eval3,
        }
        results["step1_scores"] = {str(i): score[i] for i in todo}
        results["wall_seconds"] = time.time() - t_start
        json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    log(f"all done in {(time.time()-t_start)/60:.1f} min; results in {OUT}/results.json")


if __name__ == "__main__":
    main()
