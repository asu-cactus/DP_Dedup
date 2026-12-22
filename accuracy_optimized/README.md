# Accuracy-Optimized Deduplication (IAOD and FCS)

This directory holds the code for the accuracy-optimized deduplication
part of the journal version of *Privacy and Accuracy-Aware AI/ML Model Deduplication*.

The storage-optimized algorithms in the rest of this repository treat accuracy as a
constraint and replace a model's blocks by blocks of a **lower**-budget base. The
accuracy-optimized problem asks the converse question: can block replacement against a
**higher**-budget base raise a target model's accuracy while still saving storage?

- **IAOD** (Iterative Accuracy-Optimized Deduplication, `iaod.py`) starts from the base model
  and restores the target's most salient blocks one at a time. A restore is kept when it
  raises `alpha * accuracy + beta * (1 - C.R.)` and the accuracy stays above the base.
- **FCS** (Fair Cluster Selection, `fcs.py`) picks, for every target of a cluster, one of the
  candidates IAOD recorded or the original target, so that the accuracies of the deduplicated
  models increase with their privacy budgets and the summed objective is maximal.

## Files

| File | Purpose |
|---|---|
| `iaod.py` | IAOD on one <base, target> pair |
| `fcs.py` | Fair Cluster Selection over the runs of `iaod.py`; also the two sequential selection rules and a brute-force check |
| `iaod_target_start.py` | target-start baselines: Greedy-1 and IAOD-T |
| `merge_baselines.py` | merging baselines (Ensemble, Model Soups, Task Arithmetic, TIES) and evaluation of a fine-tuned model |
| `make_pairs.py` | writes the pair json files |
| `run_pair.sh` | runs one step on one pair with the right task arguments |
| `run_all.sh` | runs one step on every pair of a directory, one after another |
| `convert_vit_ckpt.py` | extracts the model state dict from a ViT training checkpoint |

## Run the experiments

Set up the environment and datasets as described in the top-level README. All commands run
from the repository root.

### 1. Train the models

The experiments use two clusters, each trained with three seeds:

| Cluster | Model and data | Privacy budgets | Base | Seeds |
|---|---|---|---|---|
| D1 | ViT-L/16 on CIFAR100 | 1, 2, 3, 4, 5 | 5 | 0, 1, 3 |
| D2 | RoBERTa-base on QNLI | 3, 4, 5, 6, 7 | 7 | 1, 2, 3 |

Train them with the fastDP examples as in the top-level README, with the seed fixed per run
(10 epochs for ViT, 6 epochs for RoBERTa). A ViT training checkpoint stores the weights under
`model_state`; extract the state dict with

```
python accuracy_optimized/convert_vit_ckpt.py <checkpoint> models/vit_eps5_seed0.pt
```

### 2. Write the pair files

```
python accuracy_optimized/make_pairs.py --set main --out pairs \
    --vit "models/vit_eps{eps}_seed{seed}.pt" \
    --roberta "models/qnli_seed{seed}_eps{eps}/"
```

This writes 24 pairs: `vit_s{seed}_t{eps}.json` and `rob_s{seed}_t{eps}.json`, with the
highest-budget model of each cluster as base.

### 3. Run IAOD

```
accuracy_optimized/run_pair.sh iaod pairs/vit_s0_t1.json runs/iaod/vit_s0_t1
```

or all pairs, one after another:

```
accuracy_optimized/run_all.sh iaod pairs runs/iaod
```

One pair evaluates the model once per block, about
290 evaluations (4 to 5 hours for ViT-L and about 1 hour for RoBERTa-base on one GPU). The
measuring pass is resumable: rerun the same command after an interruption. Outputs per pair:

- `results.json`: accuracies of the base and the target, the accepted restores and the accuracy
  measured after each probe.
- `pass1.tsv`: one line per probed block.
- `pass3_k*.tsv`: the optional refinement over the `k` best-measured restores.

The objective weights are set with `IAOD_ALPHA` (default 0.9) and `IAOD_BETA` (default 0.1).

### 4. Run Fair Cluster Selection

```
python accuracy_optimized/fcs.py runs/iaod
```

This groups the pairs into clusters by name (`vit_s0_t1` ... `vit_s0_t4` form one cluster of one
seed), selects one candidate or the original for every target, and prints the served accuracy
and compression ratio of each target and of the cluster. It needs no GPU.

### 5. Baselines

```
# Greedy-1 and IAOD-T
accuracy_optimized/run_pair.sh target_start pairs/vit_s0_t1.json runs/target_start/vit_s0_t1

# Ensemble, Model Soups, Task Arithmetic and TIES over a weight grid;
# MERGE_SAVE keeps the best Model Soups model for merge-then-deduplicate
MERGE_SAVE=models/merged accuracy_optimized/run_pair.sh merge pairs/vit_s0_t1.json runs/merge/vit_s0_t1
```

Fine-tune is a model trained from the pretrained initialization under the composed budget
`eps_target + eps_base` with the same recipe as step 1. Evaluate it with the same evaluator:

```
MERGE_EVAL=<fine-tuned model> accuracy_optimized/run_pair.sh merge pairs/vit_s0_t1.json runs/finetune/vit_s0_t1
```

### 6. Base-model ablation and merge-then-deduplicate

```
python accuracy_optimized/make_pairs.py --set ablation --out pairs_ablation --vit ... --roberta ...
python accuracy_optimized/make_pairs.py --set merged --out pairs_merged --merged-dir models/merged --vit ... --roberta ...
```

Run `iaod` and then `fcs.py` on these pairs as in steps 3 and 4.


## Notes

- **Validation data.** All accuracies are measured on the public validation set, so IAOD
  adds no privacy cost for the data owner. The privacy budget of a deduplicated model is the
  composed budget `eps_target + eps_base`.
- **Fair Cluster Selection.** A target that no restore lifts above the base, or that the
  fairness ordering excludes, is served as its original model and counts C.R. 1.
- **Compression ratio.** C.R. is the fraction of the target's parameters stored in blocks of
  its own. The cluster C.R. printed by `fcs.py` also stores the base in full.
- **Block counts.** With the default block size, ViT-L/16 has 288 blocks and RoBERTa-base 277.
