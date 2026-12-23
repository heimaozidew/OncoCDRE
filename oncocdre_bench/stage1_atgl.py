from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from oncocdre_bench import config, metrics
from oncocdre_bench.loader import load_split
from oncocdre_bench.stage1_atlop import (
    ATLOP, ATLoss, SegmentDataset, collate, NUM_CLASS, ID2REL,
)
from oncocdre_bench.atgloss import ATGLoss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, decoder):
    model.eval()
    gold, pred = set(), set()
    with torch.no_grad():
        for batch in loader:
            logits, labels = model(batch["input_ids"].to(device),
                                   batch["attention_mask"].to(device), batch["meta"])
            if logits is None:
                continue
            phat = decoder(logits)
            p = 0
            for ex in batch["meta"]:
                for key in ex.get("_keys", []):
                    for rid in range(1, NUM_CLASS):
                        if labels[p, rid] > 0.5:
                            gold.add((ID2REL[rid], *key))
                        if phat[p, rid] > 0.5:
                            pred.add((ID2REL[rid], *key))
                    p += 1
    return metrics.relation_prf(gold, pred, config.INTRA_RELATIONS)


def main():
    ap = argparse.ArgumentParser(description="ATLOP-head single-document ATGL experiment")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--classifier-lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p-weight", type=float, default=16.5)
    ap.add_argument("--num-labels", type=int, default=4)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.encoder)
    splits = {name: load_split(name, args.data_root) for name in ("train", "dev", "test")}
    datasets = {name: SegmentDataset(cases, tok, args.max_len) for name, cases in splits.items()}
    print("segments " + " ".join(f"{k}={len(v)}" for k, v in datasets.items()), flush=True)
    pad_id = tok.pad_token_id
    loaders = {name: DataLoader(ds, batch_size=args.bs, shuffle=(name == "train"),
                                collate_fn=lambda b: collate(b, pad_id))
               for name, ds in datasets.items()}

    model = ATLOP(args.encoder, block=args.block).to(device)
    crit = ATGLoss(args.p_weight)
    decoder = lambda logits: crit.get_label(logits, num_labels=args.num_labels)
    enc_params = list(model.encoder.parameters())
    clf_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr},
                             {"params": clf_params, "lr": args.classifier_lr}])
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    total_steps = len(loaders["train"]) * args.epochs
    scheduler = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup_ratio), total_steps)
    best_dev, best_epoch = -1.0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in loaders["train"]:
            ids, am = batch["input_ids"].to(device), batch["attention_mask"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, labels = model(ids, am, batch["meta"])
                if logits is None:
                    continue
                loss = crit(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            total += loss.item()
            n += 1
        dev = evaluate(model, loaders["dev"], device, decoder)
        print(f"epoch {ep:2d} loss={total/max(n,1):.4f} dev_micro-F1={dev['micro']['F1']:.4f} "
              f"dev_macro-F1={dev['macro_F1']:.4f} n_pred={dev['micro']['n_pred']}", flush=True)
        if dev["micro"]["F1"] > best_dev:
            best_dev, best_epoch = dev["micro"]["F1"], ep
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location=device))
    test = evaluate(model, loaders["test"], device, decoder)
    result = {"encoder": args.encoder, "seed": args.seed, "loss": "ATGLoss",
              "p_weight": args.p_weight, "num_labels": args.num_labels,
              "best_dev_epoch": best_epoch, "dev_micro_F1": best_dev,
              "test_micro_F1": test["micro"]["F1"], "test_macro_F1": test["macro_F1"],
              "test_micro": test["micro"],
              "test_per_type": {k: v["F1"] for k, v in test["per_type"].items()}}
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"TEST micro-F1={test['micro']['F1']:.4f} macro-F1={test['macro_F1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
