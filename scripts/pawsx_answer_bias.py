"""Yes/No answer bias of the PAWS-X tasks (issue #181).

For every pawsx_<lang>_Latn[_cased] samples file under OUTPUT_DIR, prints how often
the model picked "Yes" (choice 1), how often "Yes" is correct, and the accuracy on
paraphrase pairs (label 1) and non-paraphrase pairs (label 0).

Usage: python scripts/pawsx_answer_bias.py OUTPUT_DIR
"""

import json
import sys
from pathlib import Path

LANGS = ["deu", "eng", "fra", "spa"]


def loglik(resp) -> float:
    # lm_eval stores each choice as [loglikelihood, is_greedy] (sometimes as strings)
    return float(resp[0] if isinstance(resp, (list, tuple)) else resp)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    for lang in LANGS:
        for suffix in ["", "_cased"]:
            task = f"pawsx_{lang}_Latn{suffix}"
            files = sorted(out.rglob(f"samples_{task}_2*.jsonl"))
            if not files:
                sys.exit(f"no samples file for {task} under {out}")
            with open(files[-1], encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            preds, labels = [], []
            for r in rows:
                no, yes = (loglik(x) for x in r["filtered_resps"])
                preds.append(int(yes > no))
                labels.append(int(r["target"]))
            n = len(rows)
            pos = [p for p, y in zip(preds, labels) if y == 1]
            neg = [p for p, y in zip(preds, labels) if y == 0]
            print(
                f"{task:22s} n={n}  pred_yes={sum(preds) / n:.3f}  "
                f"gold_yes={sum(labels) / n:.3f}  "
                f"acc_label1={sum(pos) / len(pos):.3f}  "
                f"acc_label0={1 - sum(neg) / len(neg):.3f}"
            )


if __name__ == "__main__":
    main()
