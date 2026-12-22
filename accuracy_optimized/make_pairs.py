"""Write the <base, target> pair jsons read by iaod.py, iaod_target_start.py and merge_baselines.py.

Each json has entry "0" (the base model) and entry "1" (the target model) in the DP_Dedup
model-info format.  Three sets of pairs are used in the paper:

  main      base = highest-epsilon model of the cluster, targets = the other four
            (vit_s{seed}_t{eps}, rob_s{seed}_t{eps})
  ablation  every other model of the cluster as base (vit_s{seed}_b{base}_t{eps}, ...)
  merged    base = highest-epsilon model, target = the pair's best Model Soups model saved by
            merge_baselines.py with MERGE_SAVE (mtd_vit_s{seed}_t{eps}, ...)

Usage:
  python accuracy_optimized/make_pairs.py --set main --out pairs \
      --vit "models/vit_eps{eps}_seed{seed}.pt" \
      --roberta "models/qnli_seed{seed}_eps{eps}/"
For --set merged also pass --merged-dir (the MERGE_SAVE directory).
"""
import argparse, json, os

p = argparse.ArgumentParser()
p.add_argument("--set", choices=["main", "ablation", "merged"], default="main")
p.add_argument("--out", default="pairs")
p.add_argument("--vit", help="path pattern of the ViT/CIFAR100 state dicts, with {eps} and {seed}")
p.add_argument("--roberta", help="path pattern of the RoBERTa/QNLI model directories, with {eps} and {seed}")
p.add_argument("--merged-dir", help="directory holding soup_<pair>.pt / soup_<pair>/ (for --set merged)")
p.add_argument("--vit-seeds", default="0,1,3")
p.add_argument("--roberta-seeds", default="1,2,3")
a = p.parse_args()

CLUSTERS = []
if a.vit:
    CLUSTERS.append(("vit", "CIFAR100", a.vit, [1, 2, 3, 4, 5], [int(s) for s in a.vit_seeds.split(",")], ".pt"))
if a.roberta:
    CLUSTERS.append(("rob", "qnli", a.roberta, [3, 4, 5, 6, 7], [int(s) for s in a.roberta_seeds.split(",")], ""))
assert CLUSTERS, "pass --vit and/or --roberta"
os.makedirs(a.out, exist_ok=True)


def info(path, task, budget, allowed):
    return {"model_path": path, "task_name": task, "acc_drop_threshold": 0.0, "original_acc": 0.0,
            "budget": float(budget), "allowed_budget": float(allowed)}


names = []
for kind, task, pattern, eps, seeds, ext in CLUSTERS:
    top = eps[-1]
    for seed in seeds:
        if a.set == "ablation":
            combos = [(b, t) for b in eps[:-1] for t in eps if t != b]
        else:
            combos = [(top, t) for t in eps[:-1]]
        for b, t in combos:
            name = f"{kind}_s{seed}_t{t}" if b == top else f"{kind}_s{seed}_b{b}_t{t}"
            base = info(pattern.format(eps=b, seed=seed), task, b, b)
            if a.set == "merged":
                assert a.merged_dir, "--set merged needs --merged-dir"
                target = info(os.path.join(a.merged_dir, f"soup_{name}{ext}"), task, t + b, b)
                name = "mtd_" + name
            else:
                target = info(pattern.format(eps=t, seed=seed), task, t, b)
            json.dump({"0": base, "1": target}, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
            names.append(name)
print("\n".join(names))
