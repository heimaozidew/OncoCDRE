from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoConfig, AutoModel, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from . import config, metrics
from .loader import load_split, reback_span

REL2ID = {r: i + 1 for i, r in enumerate(config.INTRA_RELATIONS)}
ID2REL = {i: r for r, i in REL2ID.items()}
NUM_CLASS = len(config.INTRA_RELATIONS) + 1


class SegmentDataset(Dataset):
    def __init__(self, cases, tokenizer, max_len=512):
        self.tok = tokenizer
        self.max_len = max_len
        self.examples = []
        for c in cases:
            for sd in c.sub_documents:
                if len(sd.entities) < 2:
                    continue
                self.examples.append(self._build(sd))

    def _build(self, sd):
        enc = self.tok(sd.text, max_length=self.max_len, truncation=True,
                       return_offsets_mapping=True)
        offsets = enc["offset_mapping"]

        ent_tokens = []
        for e in sd.entities:
            span = reback_span(e, sd.text, policy="first")
            toks = []
            if span:
                cs, ce = span
                for ti, (a, b) in enumerate(offsets):
                    if a == b == 0:
                        continue
                    if a < ce and b > cs:
                        toks.append(ti)
            ent_tokens.append(toks)

        eid2idx = {e.id: i for i, e in enumerate(sd.entities)}
        pair_labels = {}
        for r in sd.intra_relations:
            if r.head_id in eid2idx and r.tail_id in eid2idx:
                key = (eid2idx[r.head_id], eid2idx[r.tail_id])
                pair_labels.setdefault(key, set()).add(REL2ID[r.type])
        return {
            "doc_id": sd.doc_id,
            "input_ids": enc["input_ids"],
            "ent_tokens": ent_tokens,
            "ent_ids": [e.id for e in sd.entities],
            "pair_labels": pair_labels,
        }

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, attn_mask = [], []
    for b in batch:
        ids = b["input_ids"]
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attn_mask.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "meta": batch,
    }


class ATLoss(nn.Module):
    def forward(self, logits, labels):
        logits = logits.float()
        th = torch.zeros_like(labels)
        th[:, 0] = 1.0
        lab = labels.clone()
        lab[:, 0] = 0.0
        p_mask = lab + th
        n_mask = 1 - lab
        l1 = -(F.log_softmax(logits - (1 - p_mask) * 1e30, dim=-1) * lab).sum(1)
        l2 = -(F.log_softmax(logits - (1 - n_mask) * 1e30, dim=-1) * th).sum(1)
        return (l1 + l2).mean()

    @staticmethod
    def get_label(logits):
        logits = logits.float()
        th = logits[:, 0].unsqueeze(1)
        out = (logits > th).float()
        out[:, 0] = 0.0
        return out


class ATLOP(nn.Module):
    def __init__(self, encoder_path, num_class=NUM_CLASS, block=64):
        super().__init__()
        self.cfg = AutoConfig.from_pretrained(encoder_path)
        self.cfg.output_attentions = True
        self.encoder = AutoModel.from_pretrained(encoder_path, config=self.cfg)
        h = self.cfg.hidden_size
        self.block = block
        self.head = nn.Linear(2 * h, h)
        self.tail = nn.Linear(2 * h, h)
        self.bilinear = nn.Linear(h * block, num_class)
        self.h = h

    def encode(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        H = out.last_hidden_state
        A = out.attentions[-1].mean(dim=1)
        return H, A

    def _entity_repr(self, H_b, A_b, ent_tokens, device):

        embs, atts = [], []
        L, h = H_b.size(0), H_b.size(1)
        for toks in ent_tokens:
            if toks:
                idx = torch.tensor(toks, device=device)
                embs.append(torch.logsumexp(H_b[idx], dim=0))
                atts.append(A_b[idx].mean(dim=0))
            else:
                embs.append(H_b[0])
                atts.append(A_b[0])
        return torch.stack(embs), torch.stack(atts)

    def forward(self, input_ids, attention_mask, meta):
        device = input_ids.device
        H, A = self.encode(input_ids, attention_mask)
        all_logits, all_labels = [], []
        for b, ex in enumerate(meta):
            ents = ex["ent_tokens"]
            E = len(ents)
            if E < 2:
                continue
            e_emb, e_att = self._entity_repr(H[b], A[b], ents, device)

            hs, ts, ctx, keys = [], [], [], []
            pair_att = e_att.unsqueeze(1) * e_att.unsqueeze(0)
            pair_att = pair_att / (pair_att.sum(-1, keepdim=True) + 1e-20)
            ctx_all = torch.matmul(pair_att, H[b])
            labels = torch.zeros((E * (E - 1), NUM_CLASS), device=device)
            p = 0
            for i in range(E):
                for j in range(E):
                    if i == j:
                        continue
                    hs.append(e_emb[i]); ts.append(e_emb[j]); ctx.append(ctx_all[i, j])
                    lab = ex["pair_labels"].get((i, j))
                    if lab:
                        for rid in lab:
                            labels[p, rid] = 1.0
                    else:
                        labels[p, 0] = 1.0
                    keys.append((ex["doc_id"], ex["ent_ids"][i], ex["ent_ids"][j]))
                    p += 1
            hs = torch.stack(hs); ts = torch.stack(ts); ctx = torch.stack(ctx)
            zh = torch.tanh(self.head(torch.cat([hs, ctx], dim=-1)))
            zt = torch.tanh(self.tail(torch.cat([ts, ctx], dim=-1)))

            b1 = zh.view(-1, self.h // self.block, self.block)
            b2 = zt.view(-1, self.h // self.block, self.block)
            bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(-1, self.h * self.block)
            logits = self.bilinear(bl)
            all_logits.append(logits); all_labels.append(labels)
            ex["_keys"] = keys
        if not all_logits:
            return None, None
        return torch.cat(all_logits), torch.cat(all_labels)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def evaluate(model, loader, device):
    model.eval()
    gold, pred = set(), set()
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            logits, labels = model(ids, am, batch["meta"])
            if logits is None:
                continue
            phat = ATLoss.get_label(logits)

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
    ap = argparse.ArgumentParser(description="Stage-1 ATLOP intra-document RE.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--encoder", required=True, help="local HF encoder dir")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--classifier-lr", type=float, default=1e-4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", default="runs/stage1")
    ap.add_argument("--dump-intra", default="", help="dump per-doc predicted intra triples to {prefix}_{split}.json (cascade)")
    ap.add_argument("--limit-train", type=int, default=0, help="debug: cap train cases")
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 autocast")
    ap.add_argument("--warmup-ratio", type=float, default=0.06,
                    help="linear warmup fraction of total steps (0 = no scheduler)")
    ap.add_argument("--eval-only", action="store_true",
                    help="load a checkpoint and report dev+test only (no training)")
    ap.add_argument("--ckpt", default="", help="checkpoint path for --eval-only")
    args = ap.parse_args()
    use_amp = not args.no_amp
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.encoder)
    train_cases = load_split("train", args.data_root)
    if args.limit_train:
        train_cases = train_cases[:args.limit_train]
    dev_cases = load_split("dev", args.data_root)
    test_cases = load_split("test", args.data_root)

    ds_tr = SegmentDataset(train_cases, tok, args.max_len)
    ds_dev = SegmentDataset(dev_cases, tok, args.max_len)
    ds_te = SegmentDataset(test_cases, tok, args.max_len)
    print(f"segments  train={len(ds_tr)} dev={len(ds_dev)} test={len(ds_te)}")

    pad_id = tok.pad_token_id
    dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True,
                       collate_fn=lambda b: collate(b, pad_id))
    dl_dev = DataLoader(ds_dev, batch_size=args.bs, shuffle=False,
                        collate_fn=lambda b: collate(b, pad_id))
    dl_te = DataLoader(ds_te, batch_size=args.bs, shuffle=False,
                       collate_fn=lambda b: collate(b, pad_id))

    model = ATLOP(args.encoder, block=args.block).to(device)

    if args.eval_only:
        ckpt = args.ckpt or os.path.join(args.out, "best.pt")
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"[eval-only] loaded {ckpt}", flush=True)
        out = {"ckpt": ckpt}
        for sname, dl in [("dev", dl_dev), ("test", dl_te)]:
            r = evaluate(model, dl, device)
            print(f"=== {sname} ===  micro-F1={r['micro']['F1']:.4f} "
                  f"macro-F1={r['macro_F1']:.4f}", flush=True)
            for k, v in sorted(r["per_type"].items(), key=lambda x: -x[1]["F1"]):
                print(f"  {k:14s} F1={v['F1']:.4f} (P={v['P']:.3f} "
                      f"R={v['R']:.3f} n={v['n_gold']})")
            out[sname] = {"micro_F1": r["micro"]["F1"], "macro_F1": r["macro_F1"],
                          "per_type": {k: v["F1"] for k, v in r["per_type"].items()}}
        with open(os.path.join(args.out, "eval_result.json"), "w") as f:
            json.dump(out, f, indent=2)
        if args.dump_intra:
            for sname, dl in [("dev", dl_dev), ("test", dl_te)]:
                bydoc = {}
                model.eval()
                with torch.no_grad():
                    for batch in dl:
                        ids = batch["input_ids"].to(device); am = batch["attention_mask"].to(device)
                        logits, _ = model(ids, am, batch["meta"])
                        if logits is None:
                            continue
                        phat = ATLoss.get_label(logits); p = 0
                        for ex in batch["meta"]:
                            for key in ex.get("_keys", []):
                                doc_id, hh, tt = key
                                for rid in range(1, NUM_CLASS):
                                    if phat[p, rid] > 0.5:
                                        bydoc.setdefault(doc_id, []).append([hh, tt, ID2REL[rid]])
                                p += 1
                with open(f"{args.dump_intra}_{sname}.json", "w") as f:
                    json.dump(bydoc, f)
                print(f"[dump-intra] {sname}: {sum(len(v) for v in bydoc.values())} triples / {len(bydoc)} docs", flush=True)
        return
    crit = ATLoss()
    enc_params = list(model.encoder.parameters())
    clf_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": args.lr},
         {"params": clf_params, "lr": args.classifier_lr}])
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    total_steps = len(dl_tr) * args.epochs
    scheduler = None
    if args.warmup_ratio > 0:
        scheduler = get_linear_schedule_with_warmup(
            opt, int(total_steps * args.warmup_ratio), total_steps)
        print(f"lr scheduler: linear warmup {int(total_steps*args.warmup_ratio)} "
              f"/ {total_steps} steps -> decay to 0", flush=True)

    best_dev, best = -1.0, {}
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in dl_tr:
            ids = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits, labels = model(ids, am, batch["meta"])
                if logits is None:
                    continue
                loss = crit(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            if scheduler is not None:
                scheduler.step()
            tot += loss.item(); n += 1
        dev = evaluate(model, dl_dev, device)
        print(f"epoch {ep:2d}  loss={tot/max(n,1):.4f}  "
              f"dev micro-F1={dev['micro']['F1']:.4f} macro-F1={dev['macro_F1']:.4f} "
              f"(n_pred={dev['micro']['n_pred']} n_gold={dev['micro']['n_gold']})",
              flush=True)
        if dev["micro"]["F1"] > best_dev:
            best_dev = dev["micro"]["F1"]
            best = {"epoch": ep, "dev": dev}
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))


    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    test = evaluate(model, dl_te, device)
    result = {
        "encoder": args.encoder, "seed": args.seed,
        "best_dev_epoch": best.get("epoch"),
        "dev_micro_F1": best_dev,
        "test_micro_F1": test["micro"]["F1"],
        "test_macro_F1": test["macro_F1"],
        "test_micro": test["micro"],
        "test_per_type": {k: v["F1"] for k, v in test["per_type"].items()},
    }
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== TEST (decoupled, gold entities) ===")
    print(f"micro-F1={test['micro']['F1']:.4f}  macro-F1={test['macro_F1']:.4f}")
    for k, v in sorted(test["per_type"].items(), key=lambda x: -x[1]["F1"]):
        print(f"  {k:14s} F1={v['F1']:.4f} (P={v['P']:.3f} R={v['R']:.3f} n={v['n_gold']})")


if __name__ == "__main__":
    main()
