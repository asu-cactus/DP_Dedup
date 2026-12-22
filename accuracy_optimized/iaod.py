"""IAOD: Iterative Accuracy-Optimized Deduplication of one <base, target> pair (public validation set).

The deduplicated target starts as the base model: every target position is mapped to the base
block at the same position and the base's untouched weights (biases, LayerNorms, parameters
smaller than a block) are used.  Candidates are the target's blocks plus one extra candidate U,
the target's own untouched weights; they are restored one at a time in descending saliency.
A restore is accepted when it raises the objective
    S(M') = ALPHA * acc(M') + BETA * (1 - CR(M'))      CR = stored params / target params
and the accuracy is strictly above the base (the utility floor, plus IAOD_MARGIN).

Step 1 is the measuring pass over all blocks from the base; it records the accuracy after every
accepted restore, which gives the candidate ladder used by Fair Cluster Selection (fcs.py).
Steps 2 and 3 are the optional refinement: shortlist the k best-measured restores and replay
them from the base.

Run from the repository root with the usual DP_Dedup arguments (--task_type ...), e.g.
    IAOD_JSON=pairs/vit_s0_t1.json IAOD_OUT=runs/iaod/vit_s0_t1 \
        python accuracy_optimized/iaod.py --task_type vision_vit --output_dir runs/iaod/vit_s0_t1/hf

Environment variables:
  IAOD_JSON    pair json: entry "0" = base model, entry "1" = target model (see make_pairs.py)
  IAOD_OUT     output directory (pass1.tsv, pass3_k*.tsv, results.json)
  IAOD_K       comma list of shortlist sizes for the refinement, default "15,30"
  IAOD_ALPHA   accuracy weight, default 0.9
  IAOD_BETA    storage weight, default 0.1
  IAOD_MARGIN  margin added to the floor, default 0
  IAOD_SMOKE   if > 0, probe only this many blocks in step 1 (smoke test)
Step 1 is resumable: rows already in pass1.tsv are replayed, not re-evaluated.
"""
import os, sys, json, time
os.environ["WANDB_DISABLED"] = "true"
os.environ["TQDM_DISABLE"] = "1"
sys.path.insert(0, os.getcwd())
import numpy as np

JSON_PATH = os.environ["IAOD_JSON"]
OUT = os.environ["IAOD_OUT"]
KS = [int(x) for x in os.environ.get("IAOD_K", "15,30").split(",") if x]
ALPHA = float(os.environ.get("IAOD_ALPHA", "0.9"))
BETA = float(os.environ.get("IAOD_BETA", "0.1"))
MARGIN = float(os.environ.get("IAOD_MARGIN", "0"))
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
    log(f"base={base_info['model_path']} target={tgt_info['model_path']} alpha={ALPHA} beta={BETA} margin={MARGIN}")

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
    assert n_base == n_tgt, (n_base, n_tgt)
    base_blocks = storage["blocks"][:n_base]
    base_untouched = base_storage["untouched_weights"]
    tgt_untouched = storage["untouched_weights"][-1]
    assert set(base_untouched) == set(tgt_untouched), "untouched parameter names differ"
    n_untouched = int(model_args.untouched_weights)
    n_orig = int(model_args.n_original_weights)
    bs = int(model_args.block_size)
    log(f"n_base_blocks={n_base} n_target_blocks={n_tgt} block_size={bs} "
        f"untouched_params={n_untouched} ({n_untouched/bs:.2f} blocks) target_params={n_orig}")

    def evaluate(info, constitution, own_u=True):
        data_args.task_name = info["task_name"]
        model_args.model_name_or_path = info["model_path"]
        storage["untouched_weights"][-1] = tgt_untouched if own_u else base_untouched
        t0 = time.time()
        acc = eval_fn(data_args, model_args, training_args, info, constitution, storage)
        storage["untouched_weights"][-1] = tgt_untouched
        return float(acc), time.time() - t0

    identity = list(range(start, end))
    all_base = list(range(n_base))                     # position-wise base blocks
    U = -1                                             # pseudo-candidate: target's untouched weights

    def stored_params(constitution, own_u):
        n_new, _ = separate_blocks(constitution, n_base)
        return n_new, n_new * bs + (n_untouched if own_u else 0)

    def cr_of(constitution, own_u):
        return stored_params(constitution, own_u)[1] / n_orig

    def objective(acc, constitution, own_u):
        return ALPHA * acc + BETA * (1.0 - cr_of(constitution, own_u))

    u_tgt, dt = evaluate(tgt_info, identity)
    log(f"target original acc={u_tgt:.5f} ({dt:.1f}s)")
    u_base, dt = evaluate(base_info, None)
    log(f"base original acc={u_base:.5f} ({dt:.1f}s)")
    u_hybrid, dt = evaluate(tgt_info, all_base, own_u=True)
    log(f"all-base blocks + target untouched weights: acc={u_hybrid:.5f} ({dt:.1f}s)")
    u_start, dt = evaluate(tgt_info, all_base, own_u=False)
    log(f"all-base blocks + base untouched weights: acc={u_start:.5f} ({dt:.1f}s)  [should equal base acc]")
    floor = u_base + MARGIN

    # saliency of the target blocks (descending)
    data_args.task_name = tgt_info["task_name"]
    model_args.model_name_or_path = tgt_info["model_path"]
    measures, _ = sens_fn(tgt_info, training_args.sensitivity_measure,
                          skip_embeds=False, return_n_embed_blocks=False)
    block_sens = np.linalg.norm(measures, axis=1)
    n_zero = int(np.sum(np.all(measures == 0, axis=1)))
    order = [int(start + i) for i in np.argsort(-block_sens, kind="stable")]
    # informational: how often the L2-nearest base block is the same position
    same_pos = sum(int(np.argmin(np.linalg.norm(base_blocks - storage["blocks"][i], axis=1))) == i - start
                   for i in identity)
    log(f"saliency computed ({training_args.sensitivity_measure}); all-zero blocks={n_zero}; "
        f"L2-nearest base block is same position for {same_pos}/{n_tgt} blocks")

    def restore(cur, own_u, c):
        """state after restoring candidate c (a target block index or U)."""
        if c == U:
            return cur, True
        pos = c - start
        return [c if p == pos else x for p, x in enumerate(cur)], own_u

    def accept(acc, acc_cur, c):
        cost = BETA * ((n_untouched if c == U else bs) / n_orig)   # storage price of restoring c
        gain = ALPHA * (acc - acc_cur) - cost
        return (gain > 0 and acc > floor), gain

    # ---- Step 1: measuring pass from the base --------------------------------
    p1_path = os.path.join(OUT, "pass1.tsv")
    done = {}
    if os.path.exists(p1_path):
        for line in open(p1_path):
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            done[int(f[1])] = (float(f[2]), float(f[3]), f[4] == "1")
        log(f"resuming step 1: {len(done)} probes already logged")
    else:
        with open(p1_path, "w") as fh:
            fh.write("# rank\ti\tacc\tgain\taccepted\tsec\n")

    cur, own_u = all_base.copy(), False
    acc_cur = u_start
    kept, gain_of, acc_of = [], {}, {}
    n_eval1, t_eval1 = 0, 0.0
    cands = [U] + (order[:SMOKE] if SMOKE else order)   # untouched weights probed first
    todo = cands
    for rank, i in enumerate(todo):
        if i in done:
            acc, gain, ok = done[i]
            dt = 0.0
        else:
            tc, tu = restore(cur, own_u, i)
            acc, dt = evaluate(tgt_info, tc, tu)
            n_eval1 += 1
            t_eval1 += dt
            ok, gain = accept(acc, acc_cur, i)
            with open(p1_path, "a") as fh:
                fh.write(f"{rank}\t{i}\t{acc:.6f}\t{gain:.6f}\t{int(ok)}\t{dt:.1f}\n")
        gain_of[i], acc_of[i] = gain, acc
        if ok:
            cur, own_u = restore(cur, own_u, i)
            acc_cur = acc
            kept.append(i)
        log(f"step1 {rank+1}/{len(todo)} restore {'U' if i == U else 'block '+str(i)} acc={acc:.5f} gain={gain:+.5f} "
            f"{'KEPT' if ok else 'rolled back'} (kept {len(kept)}, acc_cur {acc_cur:.5f})")
    n_new1, _ = stored_params(cur, own_u)
    cr1 = cr_of(cur, own_u)
    own_u1 = own_u
    log(f"step1 done: acc={acc_cur:.5f} kept={len(kept)} n_new_blocks={n_new1} own_untouched={own_u} cr={cr1:.4f} "
        f"score={objective(acc_cur, cur, own_u):.5f} evals={n_eval1} ({t_eval1/60:.1f} min)")

    results = {
        "base": base_info["model_path"], "target": tgt_info["model_path"],
        "alpha": ALPHA, "beta": BETA, "margin": MARGIN,
        "u_target": u_tgt, "u_base": u_base, "u_all_base_blocks_target_untouched": u_hybrid,
        "u_start": u_start, "floor": floor,
        "n_base_blocks": n_base, "n_target_blocks": n_tgt, "untouched_params": n_untouched,
        "target_params": n_orig, "all_zero_saliency_blocks": n_zero,
        "nearest_is_same_position": same_pos,
        "score_base": objective(u_base, all_base, False), "score_target": objective(u_tgt, identity, True),
        "step1": {"acc": acc_cur, "kept": kept, "n_kept": len(kept), "n_new_blocks": n_new1,
                  "own_untouched": own_u1, "cr": cr1, "score": objective(acc_cur, cur, own_u1),
                  "n_evals": len(todo), "eval_seconds": t_eval1},
        "shortlists": {},
    }

    # ---- Step 2 + 3 ---------------------------------------------------------------
    rejected = [i for i in todo if i not in kept]
    kept_sorted = sorted(kept, key=lambda i: -gain_of[i])
    rej_sorted = sorted(rejected, key=lambda i: -gain_of[i])
    for k in KS:
        S = set(kept_sorted[:k] + rej_sorted[:max(0, k - len(kept_sorted))])
        cur, own_u = all_base.copy(), False
        acc_cur, n_eval3, t_eval3, accepted = u_start, 0, 0.0, []
        p3_path = os.path.join(OUT, f"pass3_k{k}.tsv")
        with open(p3_path, "w") as fh:
            fh.write("# i\tgain_step1\tacc\tgain\taccepted\tsec\n")
        for i in cands:
            if i not in S:
                continue
            tc, tu = restore(cur, own_u, i)
            acc, dt = evaluate(tgt_info, tc, tu)
            n_eval3 += 1
            t_eval3 += dt
            ok, gain = accept(acc, acc_cur, i)
            if ok:
                cur, own_u, acc_cur = tc, tu, acc
                accepted.append(i)
            with open(p3_path, "a") as fh:
                fh.write(f"{i}\t{gain_of[i]:.6f}\t{acc:.6f}\t{gain:.6f}\t{int(ok)}\t{dt:.1f}\n")
            log(f"step3 k={k} restore {'U' if i == U else 'block '+str(i)} acc={acc:.5f} gain={gain:+.5f} {'ACCEPT' if ok else 'reject'}")
        n_new3, _ = stored_params(cur, own_u)
        cr3 = cr_of(cur, own_u)
        log(f"k={k}: acc={acc_cur:.5f} accepted={len(accepted)} n_new_blocks={n_new3} own_untouched={own_u} cr={cr3:.4f} "
            f"score={objective(acc_cur, cur, own_u):.5f} evals={n_eval3} ({t_eval3/60:.1f} min)")
        results["shortlists"][str(k)] = {
            "shortlist": sorted(S), "acc": acc_cur, "accepted": accepted,
            "n_accepted": len(accepted), "n_new_blocks": n_new3, "own_untouched": own_u, "cr": cr3,
            "score": objective(acc_cur, cur, own_u),
            "n_evals": n_eval3, "eval_seconds": t_eval3,
            "total_validations": len(todo) + n_eval3,
        }
        results["step1_gains"] = {str(i): gain_of[i] for i in todo}
        results["step1_accs"] = {str(i): acc_of[i] for i in todo}
        results["wall_seconds"] = time.time() - t_start
        json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    log(f"all done in {(time.time()-t_start)/60:.1f} min; results in {OUT}/results.json")


if __name__ == "__main__":
    main()
