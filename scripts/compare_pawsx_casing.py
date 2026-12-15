"""Compare PAWS-X accuracy of the current prompt with the *_cased variant (issue #181).

Reads the per-sample logs that `lm_eval --log_samples --output_path DIR` writes for
pawsx_<lang>_Latn and pawsx_<lang>_Latn_cased, and prints accuracy for both
variants on the same pairs, overall and for pairs whose second sentence starts with
a proper name (heuristic: its capitalised first word also appears inside sentence 1,
not as its first word, or its first two words, both capitalised, appear in sentence 1).

Usage: python scripts/compare_pawsx_casing.py OUTPUT_DIR [VARIANT_SUFFIX]
(VARIANT_SUFFIX defaults to _cased; use _cased_comma for the comma variant.)
"""

import json
import sys
from pathlib import Path

LANGS = ["deu", "eng", "fra", "spa"]


def load(output_dir: Path, task: str) -> dict:
    files = sorted(output_dir.rglob(f"samples_{task}_2*.jsonl"))
    if not files:
        sys.exit(f"no samples file for {task} under {output_dir}")
    with open(files[-1], encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {r["doc_id"]: r for r in rows}


def is_proper_name(doc: dict) -> bool:
    words2 = doc["sentence2_cased"].split()
    words1 = doc["sentence1"].split()
    first = words2[0].strip(".,;:\"'()")
    if not first[:1].isupper():
        return False
    if first in words1[1:]:
        return True
    return (
        len(words2) > 1
        and words2[1][:1].isupper()
        and f"{words2[0]} {words2[1]}" in doc["sentence1"]
    )


def stats(pairs):
    n = len(pairs)
    if n == 0:
        return "n=0"
    old = sum(o for o, _ in pairs) / n
    new = sum(c for _, c in pairs) / n
    only_old = sum(1 for o, c in pairs if o and not c)
    only_new = sum(1 for o, c in pairs if c and not o)
    return (
        f"n={n:5d}  old={old:.4f}  cased={new:.4f}  delta={new - old:+.4f}  "
        f"only_old={only_old}  only_cased={only_new}"
    )


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    suffix = sys.argv[2] if len(sys.argv) == 3 else "_cased"
    all_pairs, all_names = [], []
    for lang in LANGS:
        old = load(out, f"pawsx_{lang}_Latn")
        new = load(out, f"pawsx_{lang}_Latn{suffix}")
        ids = sorted(old.keys() & new.keys())
        pairs = [(old[i]["acc"], new[i]["acc"]) for i in ids]
        names = [p for i, p in zip(ids, pairs) if is_proper_name(new[i]["doc"])]
        all_pairs += pairs
        all_names += names
        print(f"{lang}  all          {stats(pairs)}")
        print(f"{lang}  proper-name  {stats(names)}")
    print(f"ALL  all          {stats(all_pairs)}")
    print(f"ALL  proper-name  {stats(all_names)}")


if __name__ == "__main__":
    main()
