"""Merging baselines (Model Soups, Task Arithmetic, TIES, logits Ensemble) on one <base, target> pair json,
evaluated with the same DP_Dedup evaluator and data as iaod.py, so the numbers are directly comparable.

alpha = weight on the BASE model: merged = (1 - alpha) * target + alpha * base   (alpha in MERGE_ALPHAS);
for Task Arithmetic the same grid is the scaling lambda of the summed task vectors (0.5 = plain average).
Task Arithmetic / TIES use the pretrained initialisation as reference (timm vit_large_patch16_224 ImageNet
weights with a zero head for ViT; roberta-base for RoBERTa); TIES keeps the top TIES_KEEP fraction of each
delta tensor by magnitude and drops entries whose sign disagrees with the weighted sum.
Ensemble averages the two models' logits: (1 - alpha) * logits_target + alpha * logits_base.

Env: MERGE_JSON (pair json as for iaod.py), MERGE_OUT (dir), MERGE_ALPHAS (default 0.1..0.9),
MERGE_METHODS (default soup,task_arith,ties,ensemble), TIES_KEEP (0.2),
MERGE_SAVE=<dir>: also save the best-alpha Model Soups model there (input of merge-then-deduplicate),
MERGE_EVAL=<ckpt path or HF dir>: evaluate that single model with the target's task and exit (for Fine-tune).
Run from the repository root with the usual DP_Dedup arguments (--task_type ...), e.g.
    MERGE_JSON=pairs/vit_s0_t1.json MERGE_OUT=runs/merge/vit_s0_t1 \
        python accuracy_optimized/merge_baselines.py --task_type vision_vit --output_dir runs/merge/vit_s0_t1/hf
"""
import os, sys, json, time, shutil
os.environ["WANDB_DISABLED"] = "true"
os.environ["TQDM_DISABLE"] = "1"
sys.path.insert(0, os.getcwd())
import numpy as np
import torch

JSON_PATH = os.environ["MERGE_JSON"]
OUT = os.environ["MERGE_OUT"]
ALPHAS = [float(x) for x in os.environ.get("MERGE_ALPHAS", "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9").split(",") if x]
METHODS = [m for m in os.environ.get("MERGE_METHODS", "soup,task_arith,ties,ensemble").split(",") if m]
TIES_KEEP = float(os.environ.get("TIES_KEEP", "0.2"))
EVAL_ONLY = os.environ.get("MERGE_EVAL")
SAVE_DIR = os.environ.get("MERGE_SAVE")   # if set, the best-alpha Soups model is saved there (for merge-then-dedup)
os.makedirs(OUT, exist_ok=True)


def load_models_info(model_args):
    return list(json.load(open(JSON_PATH)).values())


import utils.common as common  # noqa: E402
common.load_models_info = load_models_info
from utils.parse_args import parse_args  # noqa: E402
from utils.common import load_model  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def is_float(t):
    return isinstance(t, torch.Tensor) and t.dtype.is_floating_point


def state_of(info):
    m = load_model(info)[0]
    sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    del m
    return sd


def reference_state(info):
    if info["task_name"] == "CIFAR100":
        import timm
        from opacus.validators import ModuleValidator
        net = timm.create_model("vit_large_patch16_224", pretrained=True, num_classes=100)
        net = ModuleValidator.fix(net)
        ref = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        for k in ref:
            if k.startswith("head."):
                ref[k] = torch.zeros_like(ref[k])
        del net
    else:
        from text_task_utils.models import RobertaForPromptFinetuning
        m = RobertaForPromptFinetuning.from_pretrained("roberta-base")
        ref = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        del m
    return ref


def mergeable(k, t, b, ref=None):
    if not (is_float(t[k]) and k in b and b[k].shape == t[k].shape):
        return False
    return ref is None or (k in ref and ref[k].shape == t[k].shape)


def soup(t, b, a):
    return {k: ((1 - a) * t[k] + a * b[k]) if mergeable(k, t, b) else t[k] for k in t}


def task_arith(t, b, ref, lam):
    """Task Arithmetic: reference + lam * (tau_target + tau_base); lam = 0.5 is the plain average of the two
    models (identical to Soups at alpha 0.5), lam > 0.5 extrapolates. (With convex weights on the two task
    vectors TA would coincide with Soups for every alpha, since the reference cancels.)"""
    out = {}
    for k in t:
        if mergeable(k, t, b, ref):
            out[k] = ref[k] + lam * ((t[k] - ref[k]) + (b[k] - ref[k]))
        else:
            out[k] = t[k]
    return out


def keep_top(d, frac):
    if frac >= 1.0 or d.numel() == 0:
        return d
    flat = d.abs().flatten()
    kk = max(1, int(frac * flat.numel()))
    if kk >= flat.numel():
        return d
    thr = torch.topk(flat, kk, largest=True, sorted=False).values.min()
    return d * (d.abs() >= thr)


def ties(t, b, ref, a, frac):
    out = {}
    for k in t:
        if mergeable(k, t, b, ref):
            d1 = keep_top(t[k] - ref[k], frac)
            d2 = keep_top(b[k] - ref[k], frac)
            s = torch.sign((1 - a) * d1 + a * d2)
            d1 = d1 * (torch.sign(d1) == s)
            d2 = d2 * (torch.sign(d2) == s)
            out[k] = ref[k] + (1 - a) * d1 + a * d2
        else:
            out[k] = t[k]
    return out


def main():
    model_args, data_args, training_args = parse_args()
    infos = load_models_info(model_args)
    base_info, tgt_info = infos[0], infos[1]
    task = tgt_info["task_name"]
    _, eval_fn, _ = load_model(tgt_info) if task != "CIFAR100" else (None, None, None)
    if task == "CIFAR100":
        from vision_task_utils.evaluate import evaluate as eval_fn  # noqa: F811

    def evaluate_path(path):
        info = dict(tgt_info, model_path=path)
        data_args.task_name = task
        model_args.model_name_or_path = path
        t0 = time.time()
        acc = eval_fn(data_args, model_args, training_args, info, None, None)
        return float(acc), time.time() - t0

    tmp = os.path.join(OUT, "tmp_merged.pt") if task == "CIFAR100" else os.path.join(OUT, "tmp_merged")

    def evaluate_state(sd):
        if task == "CIFAR100":
            torch.save(sd, tmp)
        else:
            os.makedirs(tmp, exist_ok=True)
            shutil.copy(os.path.join(tgt_info["model_path"], "config.json"), os.path.join(tmp, "config.json"))
            torch.save(sd, os.path.join(tmp, "pytorch_model.bin"))
        return evaluate_path(tmp)

    if EVAL_ONLY:
        acc, dt = evaluate_path(EVAL_ONLY)
        log(f"eval {EVAL_ONLY}: acc={acc:.5f} ({dt:.1f}s)")
        json.dump({"path": EVAL_ONLY, "acc": acc, "target": tgt_info["model_path"], "base": base_info["model_path"]},
                  open(os.path.join(OUT, "eval.json"), "w"), indent=1)
        return

    log(f"base={base_info['model_path']} target={tgt_info['model_path']} alphas={ALPHAS} methods={METHODS}")
    res = {"base": base_info["model_path"], "target": tgt_info["model_path"], "alphas": ALPHAS,
           "ties_keep": TIES_KEEP, "grid": {}, "best": {}}
    rpath = os.path.join(OUT, "results.json")
    if os.path.exists(rpath):  # resume after preemption: keep finished grid points
        old = json.load(open(rpath))
        if old.get("base") == res["base"] and old.get("target") == res["target"] and old.get("alphas") == ALPHAS:
            res.update({k: old[k] for k in ("u_t", "u_b", "grid") if k in old}); res["best"] = {}
            log(f"resuming: {sum(len(g) for g in res['grid'].values())} grid points already done")
    if "u_t" not in res:
        u_t, dt = evaluate_path(tgt_info["model_path"]); log(f"target original acc={u_t:.5f} ({dt:.1f}s)"); res["u_t"] = u_t
    if "u_b" not in res:
        u_b, dt = evaluate_path(base_info["model_path"]); log(f"base original acc={u_b:.5f} ({dt:.1f}s)"); res["u_b"] = u_b

    t_sd = state_of(tgt_info); b_sd = state_of(base_info)
    ref = reference_state(tgt_info) if any(m in METHODS for m in ("task_arith", "ties")) else None
    if ref is not None:
        n_m = sum(mergeable(k, t_sd, b_sd, ref) for k in t_sd)
        log(f"reference loaded: {n_m}/{len(t_sd)} tensors mergeable against it")

    for m in [x for x in METHODS if x != "ensemble"]:
        res["grid"].setdefault(m, {})
        for a in ALPHAS:
            if str(a) in res["grid"][m]:
                continue
            if m == "soup":
                sd = soup(t_sd, b_sd, a)
            elif m == "task_arith":
                sd = task_arith(t_sd, b_sd, ref, a)
            elif m == "ties":
                sd = ties(t_sd, b_sd, ref, a, TIES_KEEP)
            else:
                raise ValueError(m)
            acc, dt = evaluate_state(sd); del sd
            res["grid"][m][str(a)] = acc
            log(f"{m} alpha={a}: acc={acc:.5f} ({dt:.1f}s)")
            json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    if "ensemble" in METHODS and len(res["grid"].get("ensemble", {})) < len(ALPHAS):
        res["grid"]["ensemble"] = {}
        lt, lb, labels = ensemble_logits(tgt_info, base_info, model_args, data_args, training_args, eval_fn)
        for a in ALPHAS:
            mix = (1 - a) * lt + a * lb
            acc = float((mix.argmax(axis=1) == labels).mean())
            res["grid"]["ensemble"][str(a)] = acc
            log(f"ensemble alpha={a}: acc={acc:.5f}")

    for m, g in res["grid"].items():
        a_best = max(g, key=g.get)
        res["best"][m] = {"alpha": float(a_best), "acc": g[a_best]}
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    if SAVE_DIR and "soup" in res["best"]:
        a = res["best"]["soup"]["alpha"]; sd = soup(t_sd, b_sd, a)
        name = os.path.basename(os.path.normpath(OUT))
        os.makedirs(SAVE_DIR, exist_ok=True)
        if task == "CIFAR100":
            dst = os.path.join(SAVE_DIR, f"soup_{name}.pt"); torch.save(sd, dst)
        else:
            dst = os.path.join(SAVE_DIR, f"soup_{name}"); os.makedirs(dst, exist_ok=True)
            for f in os.listdir(tgt_info["model_path"]):
                if f.endswith(".json") and f != "final_results.json":
                    shutil.copy(os.path.join(tgt_info["model_path"], f), dst)
            torch.save(sd, os.path.join(dst, "pytorch_model.bin"))
        res["soup_saved"] = {"alpha": a, "path": dst}
        json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
        log(f"saved best Soups model (alpha={a}) to {dst}")
    if task == "CIFAR100" and os.path.exists(tmp):
        os.remove(tmp)
    elif os.path.isdir(tmp):
        shutil.rmtree(tmp)
    log("done: " + " ".join(f"{m}={v['acc']:.4f}@{v['alpha']}" for m, v in res["best"].items()))


def ensemble_logits(tgt_info, base_info, model_args, data_args, training_args, eval_fn):
    """Logits of target and base on the evaluation set used by the evaluator, plus labels."""
    device = torch.device("cuda")
    if tgt_info["task_name"] == "CIFAR100":
        from vision_task_utils.dataset import load_vision_dataset
        testset = load_vision_dataset(data_args.dataset_name)
        loader = torch.utils.data.DataLoader(testset, batch_size=16, shuffle=False, num_workers=4)
        out = []
        for info in (tgt_info, base_info):
            m = load_model(info)[0].to(device).eval()
            L, Y = [], []
            with torch.no_grad():
                for x, y in loader:
                    L.append(m(x.to(device)).float().cpu().numpy()); Y.append(y.numpy())
            out.append(np.concatenate(L)); labels = np.concatenate(Y)
            del m; torch.cuda.empty_cache()
        return out[0], out[1], labels
    # RoBERTa prompt fine-tuning: rebuild the evaluator's dataset and run Trainer.predict for each model
    from transformers import AutoTokenizer, Trainer
    from text_task_utils.models import RobertaForPromptFinetuning
    data_args.task_name = tgt_info["task_name"]
    model_args.model_name_or_path = tgt_info["model_path"]
    eval_dataset, config = eval_fn(data_args, model_args, training_args, tgt_info, None, None, return_dataset=True)
    assert getattr(eval_dataset, "num_sample", 1) == 1
    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name or tgt_info["model_path"], use_fast=False)
    out = []; labels = None
    for info in (tgt_info, base_info):
        model = RobertaForPromptFinetuning.from_pretrained(info["model_path"], config=config, cache_dir=model_args.cache_dir)
        model.label_word_list = torch.tensor(eval_dataset.label_word_list).long().cuda()
        model.model_args = model_args; model.data_args = data_args; model.tokenizer = tokenizer
        p = Trainer(model=model, args=training_args, eval_dataset=eval_dataset).predict(eval_dataset)
        out.append(np.asarray(p.predictions)); labels = np.asarray(p.label_ids)
        del model; torch.cuda.empty_cache()
    return out[0], out[1], labels


if __name__ == "__main__":
    main()
