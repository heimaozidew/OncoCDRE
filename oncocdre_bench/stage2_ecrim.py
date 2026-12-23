from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from . import candidates, config, metrics
from .loader import load_split
from .stage1_atlop import ATLoss
from .stage2_kg import (CROSS2ID, ID2CROSS, NUM_CLASS, CaseDataset, FocalLoss,
                        evaluate, set_seed, to_tensors)


class Stage2ECRIM(nn.Module):


    def __init__(self, encoder_path, n_layers=3, nhead=8, num_class=NUM_CLASS,
                 dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_path)
        h = self.encoder.config.hidden_size
        self.h = h
        self.Wu = nn.Linear(h, h)
        self.Wv = nn.Linear(h, h)
        self.Wr = nn.Linear(h, h)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=nhead, dim_feedforward=2 * h, dropout=dropout,
            batch_first=True, activation="gelu")
        self.attn = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cls = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(h, num_class))

    def encode_nodes(self, seg_ids, seg_mask, node_seg, node_tok, device):
        hid = self.encoder(input_ids=seg_ids,
                           attention_mask=seg_mask).last_hidden_state
        feats = []
        for i in range(len(node_seg)):
            s, toks = node_seg[i], node_tok[i]
            if toks:
                idx = torch.tensor(toks, device=device)
                feats.append(torch.logsumexp(hid[s].index_select(0, idx), 0))
            else:
                feats.append(hid[s, 0])
        return torch.stack(feats)

    def forward(self, ex, device):
        seg_ids = ex["seg_ids"].to(device)
        seg_mask = ex["seg_mask"].to(device)
        x = self.encode_nodes(seg_ids, seg_mask, ex["node_seg"], ex["node_tok"], device)
        pairs = ex["pairs"].to(device)
        e_u, e_v = x[pairs[:, 0]], x[pairs[:, 1]]
        r = F.relu(self.Wr(self.drop(F.relu(self.Wu(e_u) + self.Wv(e_v)))))
        r = self.attn(r.unsqueeze(0)).squeeze(0)
        return self.cls(r)


def main():
    ap = argparse.ArgumentParser(description="Stage-2 ECRIM-style cross-candidate RE.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--encoder", required=True, help="local HF encoder dir")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--accum", type=int, default=4, help="cases per optimizer step")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--n-layers", type=int, default=3, help="Transformer layers")
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--max-seg-dist", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", default="runs/s2_ecrim")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-eval", type=int, default=0, help="debug: cap dev/test cases")
    ap.add_argument("--loss", choices=["atloss", "focal"], default="atloss")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default="")
    args = ap.parse_args()
    decode = FocalLoss.get_label if args.loss == "focal" else ATLoss.get_label
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.encoder)
    pad_id = tok.pad_token_id
    train_cases = load_split("train", args.data_root)
    if args.limit_train:
        train_cases = train_cases[:args.limit_train]
    type_pairs = candidates.family_b_type_pairs(
        candidates.mine_type_templates(load_split("train", args.data_root)))


    dev_cases = load_split("dev", args.data_root)
    test_cases = load_split("test", args.data_root)
    if args.limit_eval:
        dev_cases = dev_cases[:args.limit_eval]
        test_cases = test_cases[:args.limit_eval]
    ds_tr = CaseDataset(train_cases, tok, type_pairs, args.max_len, args.max_seg_dist)
    ds_dev = CaseDataset(dev_cases, tok, type_pairs, args.max_len, args.max_seg_dist)
    ds_te = CaseDataset(test_cases, tok, type_pairs, args.max_len, args.max_seg_dist)
    print(f"cases(with cands)  train={len(ds_tr)} dev={len(ds_dev)} test={len(ds_te)}",
          flush=True)

    model = Stage2ECRIM(args.encoder, n_layers=args.n_layers, nhead=args.nhead).to(device)

    if args.eval_only:
        ckpt = args.ckpt or os.path.join(args.out, "best.pt")
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"[eval-only] loaded {ckpt}", flush=True)
        for sname, ds in [("dev", ds_dev), ("test", ds_te)]:
            r = evaluate(model, ds, pad_id, device, decode)
            print(f"=== {sname} ===  micro-F1={r['micro']['F1']:.4f} "
                  f"macro-F1={r['macro_F1']:.4f}", flush=True)
        return

    crit = FocalLoss(args.gamma) if args.loss == "focal" else ATLoss()
    enc_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr},
                             {"params": head_params, "lr": args.head_lr}])
    total_steps = (len(ds_tr) // args.accum + 1) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        opt, int(total_steps * args.warmup_ratio), total_steps)

    best_dev, best = -1.0, {}
    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(ds_tr.examples)))
        random.shuffle(order)
        tot, n = 0.0, 0
        opt.zero_grad()
        for step, gi in enumerate(order):
            t = to_tensors(ds_tr.examples[gi], pad_id)
            logits = model(t, device)
            loss = crit(logits, t["labels"].to(device)) / args.accum
            loss.backward()
            tot += loss.item() * args.accum; n += 1
            if (step + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); scheduler.step(); opt.zero_grad()
        dev = evaluate(model, ds_dev, pad_id, device, decode)
        print(f"epoch {ep:2d}  loss={tot/max(n,1):.4f}  "
              f"dev micro-F1={dev['micro']['F1']:.4f} macro-F1={dev['macro_F1']:.4f} "
              f"(n_pred={dev['micro']['n_pred']} n_gold={dev['micro']['n_gold']})",
              flush=True)
        if dev["micro"]["F1"] > best_dev:
            best_dev = dev["micro"]["F1"]; best = {"epoch": ep}
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    test = evaluate(model, ds_te, pad_id, device, decode)
    result = {"encoder": args.encoder, "best_dev_epoch": best.get("epoch"),
              "dev_micro_F1": best_dev, "test_micro_F1": test["micro"]["F1"],
              "test_macro_F1": test["macro_F1"],
              "test_per_type": {k: v["F1"] for k, v in test["per_type"].items()}}
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== TEST (Stage-2 ECRIM-style cross-candidate RE, decoupled) ===")
    print(f"micro-F1={test['micro']['F1']:.4f}  macro-F1={test['macro_F1']:.4f}")
    for k, v in sorted(test["per_type"].items(), key=lambda x: -x[1]["F1"]):
        print(f"  {k:18s} F1={v['F1']:.4f} (P={v['P']:.3f} R={v['R']:.3f} n={v['n_gold']})")


if __name__ == "__main__":
    main()
