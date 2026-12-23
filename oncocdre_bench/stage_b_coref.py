import argparse
import json

from . import config, metrics
from .loader import load_split
from .candidates import heuristic_coref


def eval_split(split, data_root):
    cases = load_split(split, data_root)
    gold, pred = {}, {}
    for case in cases:
        cid = case.case_id
        hc = heuristic_coref(case)
        for e in case.all_entities():
            m = (cid, e.doc_id, e.id)
            if e.canonical_id:
                gold[m] = (cid, e.canonical_id)
            pred[m] = (cid, hc[e.key])
    pred_on_gold = {m: pred[m] for m in gold}
    r = metrics.bcubed_coref(gold, pred_on_gold)
    return r, len(cases), len(gold)


def main():
    ap = argparse.ArgumentParser(description="Setting-B cross-segment coref baseline (B-cubed).")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    r, ncase, nment = eval_split(args.split, args.data_root)
    print(f"[coref/{args.split}] B-cubed  P={r['P']:.4f}  R={r['R']:.4f}  F1={r['F1']:.4f}  "
          f"(cases={ncase}, gold-mentions={nment})", flush=True)
    if args.out:
        json.dump({"split": args.split, "bcubed": r}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
