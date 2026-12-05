import numpy as np
import pandas as pd


def edit_counts(reference, prediction):
    """Minimum edit distance with deterministic tie-breaking (substitute, delete, insert)."""
    table = [[(0, 0, j) for j in range(len(prediction) + 1)]]
    for i, truth in enumerate(reference, 1):
        row = [(0, i, 0)]
        for j, guess in enumerate(prediction, 1):
            s, d, k = table[i - 1][j - 1]
            ds, dd, di = table[i - 1][j]
            ins, ind, ini = row[j - 1]
            row.append(min([(s + (truth != guess), d, k), (ds, dd + 1, di),
                            (ins, ind, ini + 1)], key=sum))
        table.append(row)
    return table[-1][-1]


def prediction_row(sample, prediction, **extra):
    substitutions, deletions, insertions = edit_counts(sample.label, prediction)
    return dict(sample=sample.key, domain=sample.domain, reference=sample.label,
                prediction=prediction, length=len(sample.label), exact=sample.label == prediction,
                repeated=any(x == y for x, y in zip(sample.label, sample.label[1:])),
                substitutions=substitutions, deletions=deletions, insertions=insertions,
                edits=substitutions + deletions + insertions, **extra)


def summarize(frame, groups=("model", "domain")):
    summary = frame.groupby(list(groups)).agg(
        n=("exact", "size"), exact_match=("exact", "mean"), edits=("edits", "sum"),
        digits=("length", "sum"), substitutions=("substitutions", "sum"),
        deletions=("deletions", "sum"), insertions=("insertions", "sum"))
    return summary.assign(cer=summary.edits / summary.digits)


def paired_interval(baseline, candidate, seed, replicates=2000):
    merged = baseline.merge(candidate, on="sample", suffixes=("_base", "_new"), validate="one_to_one")
    if len(merged) == 0 or len(merged) != len(baseline) or len(merged) != len(candidate):
        raise ValueError("A paired comparison requires identical nonempty sample sets")
    if not (merged.reference_base == merged.reference_new).all():
        raise ValueError("References disagree across models")
    difference = merged.exact_new.astype(float).to_numpy() - merged.exact_base.astype(float).to_numpy()
    rng = np.random.default_rng(seed)
    # This interval resamples image pairs conditional on the trained checkpoints.
    estimates = [rng.choice(difference, len(difference), replace=True).mean() for _ in range(replicates)]
    return dict(n=len(difference), delta=difference.mean(),
                low=np.quantile(estimates, 0.025), high=np.quantile(estimates, 0.975))
