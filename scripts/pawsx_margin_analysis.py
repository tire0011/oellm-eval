"""Offline PAWS-X margin analysis for issue #181. Standard library only."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

LANGS = ("deu", "eng", "fra", "spa")
SUFFIXES = ("", "_cased", "_cased_comma")


def auc(labels, scores):
    """Mann-Whitney ROC-AUC with average ranks for ties."""
    pairs = sorted(zip(scores, labels))
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Both classes required")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(y for _, y in pairs[i:j])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def loglik(value):
    return float(value[0] if isinstance(value, (list, tuple)) else value)


def load(root, task, expected):
    files = sorted(root.rglob(f"samples_{task}_2*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"{task}: expected one file, found {files}; isolate intended run")
    rows = {}
    with files[0].open(encoding="utf-8") as handle:
        for line in handle:
            r = json.loads(line)
            key = r["doc_id"]
            y = int(r["target"])
            no, yes = map(loglik, r["filtered_resps"])
            margin = yes - no
            if key in rows or y not in (0, 1) or not math.isfinite(margin):
                raise ValueError(f"{task}: invalid or duplicate sample {key}")
            if int((margin > 0) == bool(y)) != r["acc"]:
                raise ValueError(f"{task}: prediction/accuracy mismatch at {key}")
            doc = r["doc"]
            rows[key] = (y, margin, doc["sentence1"],
                         doc.get("sentence2_cased", doc["sentence2"]))
    if len(rows) != expected:
        raise ValueError(f"{task}: expected {expected}, found {len(rows)}")
    print(f"Source: {files[0]}")
    return rows


def metrics(labels, margins):
    preds = [int(m > 0) for m in margins]
    tpr = mean(p for p, y in zip(preds, labels) if y)
    tnr = mean(1-p for p, y in zip(preds, labels) if not y)
    return dict(auc=auc(labels, margins),
                acc=mean(p == y for p, y in zip(preds, labels)),
                balanced_acc=(tpr+tnr)/2, pred_yes=mean(preds),
                mean_margin=mean(margins),
                mean_positive_margin=mean(m for m,y in zip(margins,labels) if y),
                mean_negative_margin=mean(m for m,y in zip(margins,labels) if not y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected", type=int, default=2000)
    args = parser.parse_args()
    summary = {s: [] for s in SUFFIXES}
    for lang in LANGS:
        variants = [load(args.root, f"pawsx_{lang}_Latn{s}", args.expected)
                    for s in SUFFIXES]
        base = variants[0]
        ids = sorted(base)
        labels = [base[i][0] for i in ids]
        for s, rows in zip(SUFFIXES, variants):
            if rows.keys() != base.keys():
                raise ValueError(f"{lang}{s}: sample IDs differ")
            for i in ids:
                if rows[i][0] != base[i][0] or rows[i][2] != base[i][2]:
                    raise ValueError(f"{lang}{s}: label or sentence1 mismatch at {i}")
                if s and rows[i][3] and base[i][3] and (
                    rows[i][3][1:] != base[i][3][1:]
                    or rows[i][3][0].lower() != base[i][3][0].lower()
                ):
                    raise ValueError(f"{lang}{s}: sentence2 mismatch at {i}")
            margins = [rows[i][1] for i in ids]
            result = metrics(labels, margins)
            summary[s].append(result)
            delta = result["auc"] - summary[""][-1]["auc"]
            print(lang, s or "original",
                  " ".join(f"{k}={v:.6f}" for k,v in result.items()),
                  f"delta_auc={delta:+.6f}")
    print("Macro averages (languages not assumed independent):")
    for s, results in summary.items():
        print(s or "original", " ".join(
            f"{k}={mean(r[k] for r in results):.6f}" for k in results[0]))
    print("Cross-language alignment not verified; no pooled significance claim.")


if __name__ == "__main__":
    assert auc([0, 1], [0, 1]) == 1
    assert auc([0, 1], [1, 0]) == 0
    assert auc([0, 1], [0, 0]) == .5
    main()
