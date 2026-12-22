"""Fair Cluster Selection (FCS) for accuracy-optimized deduplication.

IAOD produces, for every target of a cluster, a ladder of candidates: the model after each
accepted restore, with its accuracy and compression ratio.  FCS picks one candidate per target,
or the original target (C.R. 1), so that

  * the accuracies of the deduplicated choices strictly increase with the targets' epsilon
    (the fairness rule; originals are outside the chain), and
  * the sum of  alpha * acc + beta * (1 - C.R.)  over the targets is maximal.

A candidate is a tuple (kind, acc, cr) with kind "dedup" or "orig".  Targets are passed in
ascending epsilon order.
"""
import itertools

ALPHA, BETA = 0.9, 0.1


def score(acc, cr, alpha=ALPHA, beta=BETA):
    """Objective of one served model."""
    return alpha * acc + beta * (1.0 - cr)


def ladder(u_start, kept, step1_accs, n_blocks, floor=None):
    """Candidates recorded by iaod.py step 1: the state after each accepted restore.

    u_start     accuracy of the start state (the base model)
    kept        accepted candidates in the order they were accepted
    step1_accs  accuracy measured when each candidate was probed (keys are str(candidate))
    n_blocks    number of blocks of the target
    floor       optional extra admissibility bound (used when the base is weaker than the target)
    """
    out, acc = [], u_start
    for i, b in enumerate(kept):
        a = step1_accs[str(b)]
        if a > acc:
            acc = a
            if floor is None or a >= floor:
                out.append(("dedup", a, (i + 1) / n_blocks))
    return out


def fcs(cands, score_fn=score):
    """Joint selection by dynamic programming over the targets in epsilon order.

    The state is the accuracy of the last deduplicated choice; serving an original leaves it
    unchanged, and a deduplicated candidate must be strictly more accurate than it.
    Returns the chosen candidate of every target.
    """
    states = {None: (0.0, [])}
    for options in cands:
        nxt = {}
        for last, (value, chosen) in states.items():
            for c in options:
                kind, acc, cr = c
                if kind == "dedup":
                    if last is not None and not last < acc:
                        continue
                    key = acc
                else:
                    key = last
                v = value + score_fn(acc, cr)
                if key not in nxt or v > nxt[key][0]:
                    nxt[key] = (v, chosen + [c])
        states = nxt
    return max(states.values(), key=lambda x: x[0])[1]


def fcs_bruteforce(cands, score_fn=score):
    """Exhaustive reference implementation of fcs(), for checking small clusters."""
    best = None
    for chosen in itertools.product(*cands):
        accs = [a for kind, a, _ in chosen if kind == "dedup"]
        if all(accs[i] < accs[i + 1] for i in range(len(accs) - 1)):
            v = sum(score_fn(a, cr) for _, a, cr in chosen)
            if best is None or v > best[0]:
                best = (v, list(chosen))
    return best[1]


def sequential(cands, topdown=False, score_fn=score):
    """Sequential selection rules compared with the joint choice.

    bottom-up (topdown=False): targets in ascending epsilon, each deduplicated choice becomes
    the floor of the next; top-down: descending epsilon, each becomes the ceiling of the next.
    """
    order = range(len(cands) - 1, -1, -1) if topdown else range(len(cands))
    chosen, last = [None] * len(cands), None
    for j in order:
        ok = [c for c in cands[j]
              if c[0] != "dedup" or last is None or (c[1] < last if topdown else c[1] > last)]
        c = max(ok, key=lambda c: score_fn(c[1], c[2]))
        chosen[j] = c
        if c[0] == "dedup":
            last = c[1]
    return chosen


def main(argv):
    """Apply FCS to the runs of iaod.py.

        python accuracy_optimized/fcs.py <runs dir> [alpha beta]

    <runs dir> holds one sub-directory per pair with the results.json written by iaod.py.
    Pairs are grouped into clusters by their name: <cluster>_s<seed>_t<eps> (and, for other
    bases, <cluster>_s<seed>_b<base>_t<eps>); every group is one cluster of one seed.
    """
    import glob, json, os, re, statistics

    runs = argv[1]
    alpha, beta = (float(argv[2]), float(argv[3])) if len(argv) > 3 else (ALPHA, BETA)
    groups = {}
    for path in sorted(glob.glob(os.path.join(runs, "*", "results.json"))):
        name = os.path.basename(os.path.dirname(path))
        m = re.match(r"(.+_s\d+(?:_b\d+)?)_t(\d+)$", name)
        if m:
            groups.setdefault(m.group(1), []).append((int(m.group(2)), name, json.load(open(path))))
    if not groups:
        sys.exit(f"no <cluster>_s<seed>_t<eps>/results.json under {runs}")
    for group, members in sorted(groups.items()):
        members.sort()
        cands = []
        for _, _, r in members:
            floor = max(r["u_base"], r["u_target"])   # a served model must beat base and original
            cands.append([("orig", r["u_target"], 1.0)]
                         + ladder(r["u_start"], r["step1"]["kept"], r["step1_accs"], r["n_target_blocks"], floor))
        chosen = fcs(cands, lambda acc, cr: score(acc, cr, alpha, beta))
        print(f"{group}: base accuracy {members[0][2]['u_base']:.4f}")
        for (eps, name, r), (kind, acc, cr) in zip(members, chosen):
            what = "original" if kind == "orig" else f"deduplicated, {round(cr * r['n_target_blocks'])} blocks kept"
            print(f"  eps={eps}: original {r['u_target']:.4f} -> served {acc:.4f}  C.R. {cr:.3f}  ({what})")
        print(f"  mean accuracy {statistics.mean(a for _, a, _ in chosen):.4f} "
              f"(originals {statistics.mean(r['u_target'] for _, _, r in members):.4f}), "
              f"cluster C.R. with the base stored in full {(1 + sum(cr for _, _, cr in chosen)) / (1 + len(chosen)):.3f}")


if __name__ == "__main__":
    import sys
    main(sys.argv)
