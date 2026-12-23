from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from . import candidates, config, metrics
from .loader import load_split
from .stage1_atlop import ATLoss

CROSS2ID = {r: i + 1 for i, r in enumerate(config.CROSS_RELATIONS)}
ID2CROSS = {i: r for r, i in CROSS2ID.items()}
NUM_CLASS = len(config.CROSS_RELATIONS) + 1


def window_mark(text, mention, win=200):

    pos = text.find(mention)
    if pos < 0:
        return mention
    s, e = pos, pos + len(mention)
    l, r = max(0, s - win), min(len(text), e + win)
    return text[l:s] + " @ " + mention + " @ " + text[e:r]


def snippet(text, mention, win=120):

    pos = text.find(mention)
    if pos < 0:
        return ""
    s, e = pos, pos + len(mention)
    l, r = max(0, s - win), min(len(text), e + win)
    return text[l:r].strip()


def build_mention_graph(case):

    adj = defaultdict(set)
    by_canon = defaultdict(list)
    for e in case.all_entities():
        if e.canonical_id:
            by_canon[e.canonical_id].append(e.key)
    for _, keys in by_canon.items():
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                adj[keys[i]].add(keys[j]); adj[keys[j]].add(keys[i])
    for sd in case.sub_documents:
        for r in sd.intra_relations:
            h, t = (sd.doc_id, r.head_id), (sd.doc_id, r.tail_id)
            adj[h].add(t); adj[t].add(h)
    return adj


def bridging_path(adj, head, tail, max_hops):

    if head == tail or tail in adj.get(head, ()):
        return []
    prev = {head: None}
    q = deque([(head, 0)])
    while q:
        u, d = q.popleft()
        if d >= max_hops:
            continue
        for v in adj.get(u, ()):
            if v in prev:
                continue
            prev[v] = u
            if v == tail:
                path, cur = [], u
                while cur is not None and cur != head:
                    path.append(cur); cur = prev[cur]
                return list(reversed(path))
            q.append((v, d + 1))
    return []


def mine_evidence(case, adj, idx, seg_text, head, tail, max_hops, topk, win_ev):

    bridge = bridging_path(adj, head, tail, max_hops)
    extra = [n for n in (adj.get(head, set()) | adj.get(tail, set()))
             if n not in (head, tail) and n not in bridge]
    order = {sd.doc_id: sd.order_index for sd in case.sub_documents}
    ranked = bridge + sorted(extra, key=lambda k: order.get(k[0], 0))
    out, seen = [], set()
    for k in ranked:
        if k in seen or k not in idx:
            continue
        seen.add(k)
        sn = snippet(seg_text.get(k[0], ""), idx[k].text, win_ev)
        if sn:
            out.append(sn)
        if len(out) >= topk:
            break
    return " ; ".join(out)


class MrcodDataset(Dataset):
    def __init__(self, cases, tokenizer, type_pairs, max_len=384, max_seg_dist=3,
                 win=200, win_ev=100, max_hops=3, topk_ev=3, neg_ratio=0):
        self.tok = tokenizer
        self.max_len = max_len
        self.win = win
        self.win_ev = win_ev
        self.max_hops = max_hops
        self.topk_ev = topk_ev
        self.samples = []
        self.gold = set()
        for case in cases:
            self._build(case, type_pairs, max_seg_dist, neg_ratio)

    def _build(self, case, type_pairs, max_seg_dist, neg_ratio):
        idx = case.entity_index()
        seg_text = {sd.doc_id: sd.text for sd in case.sub_documents}
        order = {sd.doc_id: sd.order_index for sd in case.sub_documents}
        adj = build_mention_graph(case)
        gold = {}
        for cr in case.cross_relations:
            gold.setdefault(frozenset((cr.head_key, cr.tail_key)),
                            set()).add(CROSS2ID.get(cr.type))
            self.gold.add((cr.type, frozenset((cr.head_key, cr.tail_key))))
        cands = candidates.gen_candidates(case, type_pairs,
                                          max_seg_dist=max_seg_dist)["union"]
        pos, neg = [], []
        for fs in cands:
            a, b = tuple(fs)
            if a not in idx or b not in idx:
                continue
            head, tail = (a, b) if order[a[0]] <= order[b[0]] else (b, a)
            hm = window_mark(seg_text[head[0]], idx[head].text, self.win)
            tm = window_mark(seg_text[tail[0]], idx[tail].text, self.win)
            ev = mine_evidence(case, adj, idx, seg_text, head, tail,
                               self.max_hops, self.topk_ev, self.win_ev)
            text_a = hm if not ev else (hm + " [unused1] " + ev)
            lab = [0.0] * NUM_CLASS
            g = gold.get(fs)
            if g:
                for t in g:
                    if t:
                        lab[t] = 1.0
            if sum(lab) == 0:
                lab[0] = 1.0
            rec = {"a": text_a, "b": tm, "label": lab, "fs": fs}
            (pos if g else neg).append(rec)
        if neg_ratio > 0 and neg:
            random.shuffle(neg)
            neg = neg[: max(len(pos) * neg_ratio, 1)]
        self.samples.extend(pos + neg)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        enc = self.tok(s["a"], s["b"], max_length=self.max_len, truncation=True)
        return {"input_ids": enc["input_ids"], "label": s["label"], "fs": s["fs"]}


def collate(batch, pad_id):
    maxL = max(len(b["input_ids"]) for b in batch)
    ids, mask = [], []
    for b in batch:
        p = maxL - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * p)
        mask.append([1] * len(b["input_ids"]) + [0] * p)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float),
        "fs": [b["fs"] for b in batch],
    }


class MrcodModel(nn.Module):
    def __init__(self, encoder_path, num_class=NUM_CLASS, dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_path)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(h, num_class)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.cls(self.drop(h))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def evaluate(model, dataset, pad_id, device, bs=64):
    model.eval()
    dl = DataLoader(dataset, batch_size=bs, shuffle=False,
                    collate_fn=lambda b: collate(b, pad_id))
    pred = set()
    with torch.no_grad():
        for batch in dl:
            logits = model(batch["input_ids"].to(device),
                           batch["attention_mask"].to(device))
            phat = ATLoss.get_label(logits)
            for i, fs in enumerate(batch["fs"]):
                for c in range(1, NUM_CLASS):
                    if phat[i, c] > 0.5:
                        pred.add((ID2CROSS[c], fs))
    return metrics.relation_prf(dataset.gold, pred, config.CROSS_RELATIONS)


def main():
    ap = argparse.ArgumentParser(description="Stage-2 MR.CoD-style evidence text-pair RE.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--neg-ratio", type=int, default=12, help="train negatives per positive")
    ap.add_argument("--win", type=int, default=200, help="char window around head/tail")
    ap.add_argument("--win-ev", type=int, default=100, help="char window around bridge mention")
    ap.add_argument("--max-hops", type=int, default=3, help="BFS hop cap for bridging path")
    ap.add_argument("--topk-ev", type=int, default=3, help="max bridging snippets per pair")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-seg-dist", type=int, default=3)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", default="runs/s2_mrcod")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-eval", type=int, default=0, help="debug: cap dev/test cases")
    args = ap.parse_args()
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

    common = dict(max_len=args.max_len, max_seg_dist=args.max_seg_dist, win=args.win,
                  win_ev=args.win_ev, max_hops=args.max_hops, topk_ev=args.topk_ev)
    dev_cases = load_split("dev", args.data_root)
    test_cases = load_split("test", args.data_root)
    if args.limit_eval:
        dev_cases = dev_cases[:args.limit_eval]
        test_cases = test_cases[:args.limit_eval]
    ds_tr = MrcodDataset(train_cases, tok, type_pairs, neg_ratio=args.neg_ratio, **common)
    ds_dev = MrcodDataset(dev_cases, tok, type_pairs, neg_ratio=0, **common)
    ds_te = MrcodDataset(test_cases, tok, type_pairs, neg_ratio=0, **common)
    print(f"samples  train={len(ds_tr)} dev={len(ds_dev)} test={len(ds_te)}", flush=True)

    model = MrcodModel(args.encoder).to(device)
    crit = ATLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    dl_tr = DataLoader(ds_tr, batch_size=args.bs, shuffle=True,
                       collate_fn=lambda b: collate(b, pad_id))
    total_steps = len(dl_tr) * args.epochs
    sched = get_linear_schedule_with_warmup(
        opt, int(total_steps * args.warmup_ratio), total_steps)

    best_dev, best = -1.0, {}
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in dl_tr:
            opt.zero_grad()
            logits = model(batch["input_ids"].to(device),
                           batch["attention_mask"].to(device))
            loss = crit(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item(); n += 1
        if ep % args.eval_every == 0 or ep == args.epochs:
            dev = evaluate(model, ds_dev, pad_id, device, args.bs * 2)
            print(f"epoch {ep:2d}  loss={tot/max(n,1):.4f}  "
                  f"dev micro-F1={dev['micro']['F1']:.4f} macro-F1={dev['macro_F1']:.4f} "
                  f"(n_pred={dev['micro']['n_pred']} n_gold={dev['micro']['n_gold']})",
                  flush=True)
            if dev["micro"]["F1"] > best_dev:
                best_dev = dev["micro"]["F1"]; best = {"epoch": ep}
                torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
        else:
            print(f"epoch {ep:2d}  loss={tot/max(n,1):.4f}  (eval skipped)", flush=True)

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    test = evaluate(model, ds_te, pad_id, device, args.bs * 2)
    result = {"encoder": args.encoder, "best_dev_epoch": best.get("epoch"),
              "dev_micro_F1": best_dev, "test_micro_F1": test["micro"]["F1"],
              "test_macro_F1": test["macro_F1"],
              "test_per_type": {k: v["F1"] for k, v in test["per_type"].items()}}
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== TEST (Stage-2 MR.CoD-style evidence text-pair, decoupled) ===")
    print(f"micro-F1={test['micro']['F1']:.4f}  macro-F1={test['macro_F1']:.4f}")
    for k, v in sorted(test["per_type"].items(), key=lambda x: -x[1]["F1"]):
        print(f"  {k:18s} F1={v['F1']:.4f} (P={v['P']:.3f} R={v['R']:.3f} n={v['n_gold']})")


if __name__ == "__main__":
    main()
