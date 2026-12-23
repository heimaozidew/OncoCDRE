import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from . import config, metrics
from .loader import load_split, reback_span

LABELS = ["O"] + [f"{p}-{t}" for t in config.ENTITY_TYPES for p in ("B", "I")]
LAB2ID = {l: i for i, l in enumerate(LABELS)}
NUM_LAB = len(LABELS)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class SegDataset(Dataset):


    def __init__(self, cases, tok, max_len=512):
        self.ex = []
        for case in cases:
            for sd in case.sub_documents:
                if not sd.text:
                    continue
                enc = tok(sd.text, truncation=True, max_length=max_len,
                          return_offsets_mapping=True)
                offs = enc["offset_mapping"]
                labels = [LAB2ID["O"]] * len(offs)
                for e in sd.entities:
                    span = reback_span(e, sd.text, policy="first")
                    if span is None or e.type not in config.ENTITY_TYPES:
                        continue
                    s, en = span
                    tok_idx = [i for i, (cs, ce) in enumerate(offs)
                               if cs < ce and cs < en and ce > s]
                    if not tok_idx:
                        continue
                    labels[tok_idx[0]] = LAB2ID[f"B-{e.type}"]
                    for i in tok_idx[1:]:
                        labels[i] = LAB2ID[f"I-{e.type}"]
                for i, (cs, ce) in enumerate(offs):
                    if cs == ce:
                        labels[i] = -100
                gold = [{"type": e.type, "text": e.text} for e in sd.entities]
                self.ex.append({"input_ids": enc["input_ids"],
                                "labels": labels, "offsets": offs,
                                "text": sd.text, "gold": gold})

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        return self.ex[i]


def collate(batch, pad_id):
    mx = max(len(b["input_ids"]) for b in batch)
    ids, am, lab = [], [], []
    for b in batch:
        n = len(b["input_ids"]); pad = mx - n
        ids.append(b["input_ids"] + [pad_id] * pad)
        am.append([1] * n + [0] * pad)
        lab.append(b["labels"] + [-100] * pad)
    return (torch.tensor(ids), torch.tensor(am), torch.tensor(lab), batch)


class NERTagger(nn.Module):
    def __init__(self, enc_path, n_lab=NUM_LAB, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(enc_path)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.clf = nn.Linear(h, n_lab)

    def forward(self, ids, am):
        H = self.encoder(input_ids=ids, attention_mask=am).last_hidden_state
        return self.clf(self.drop(H))


def decode(pred_ids, offsets, text):
    spans, cur = [], None
    for i, (cs, ce) in enumerate(offsets):
        if cs == ce:
            continue
        lab = LABELS[pred_ids[i]]
        if lab == "O":
            if cur:
                spans.append(cur); cur = None
        elif lab.startswith("B-"):
            if cur:
                spans.append(cur)
            cur = {"type": lab[2:], "cs": cs, "ce": ce}
        else:
            t = lab[2:]
            if cur and cur["type"] == t:
                cur["ce"] = ce
            else:
                if cur:
                    spans.append(cur)
                cur = {"type": t, "cs": cs, "ce": ce}
    if cur:
        spans.append(cur)
    return [{"type": sp["type"], "text": text[sp["cs"]:sp["ce"]]} for sp in spans]


@torch.no_grad()
def evaluate(model, ds, pad_id, device, bs=16):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False,
                    collate_fn=lambda b: collate(b, pad_id))
    gold_all, pred_all = [], []
    for ids, am, _, meta in dl:
        logits = model(ids.to(device), am.to(device))
        pred = logits.argmax(-1).cpu().numpy()
        for k, b in enumerate(meta):
            pred_all.extend(decode(pred[k], b["offsets"], b["text"]))
            gold_all.extend(b["gold"])
    micro = metrics.ner_prf(gold_all, pred_all, "relaxed")

    f1s = []
    for t in config.ENTITY_TYPES:
        g = [e for e in gold_all if e["type"] == t]
        p = [e for e in pred_all if e["type"] == t]
        if not g and not p:
            continue
        f1s.append(metrics.ner_prf(g, p, "relaxed")["F1"])
    macro = sum(f1s) / len(f1s) if f1s else 0.0
    return {"micro": micro, "macro_F1": macro}


def main():
    ap = argparse.ArgumentParser(description="Setting-B 14-type NER baseline.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", default="runs/sb_ner")
    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.encoder)
    pad_id = tok.pad_token_id
    ds_tr = SegDataset(load_split("train", args.data_root), tok, args.max_len)
    ds_dev = SegDataset(load_split("dev", args.data_root), tok, args.max_len)
    ds_te = SegDataset(load_split("test", args.data_root), tok, args.max_len)
    print(f"segments  train={len(ds_tr)} dev={len(ds_dev)} test={len(ds_te)}", flush=True)

    model = NERTagger(args.encoder).to(device)
    dl = DataLoader(ds_tr, batch_size=args.bs, shuffle=True,
                    collate_fn=lambda b: collate(b, pad_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = len(dl) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * args.warmup_ratio), total)
    crit = nn.CrossEntropyLoss(ignore_index=-100)

    best_dev, best = -1.0, {}
    for ep in range(1, args.epochs + 1):
        model.train(); tot = n = 0
        for ids, am, lab, _ in dl:
            logits = model(ids.to(device), am.to(device))
            loss = crit(logits.view(-1, NUM_LAB), lab.to(device).view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item(); n += 1
        dev = evaluate(model, ds_dev, pad_id, device, args.bs)
        print(f"epoch {ep:2d}  loss={tot/max(n,1):.4f}  "
              f"dev micro-F1={dev['micro']['F1']:.4f} macro-F1={dev['macro_F1']:.4f}", flush=True)
        if dev["micro"]["F1"] > best_dev:
            best_dev = dev["micro"]["F1"]; best = {"epoch": ep}
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    test = evaluate(model, ds_te, pad_id, device, args.bs)
    result = {"encoder": args.encoder, "best_dev_epoch": best.get("epoch"),
              "dev_micro_F1": best_dev,
              "test_micro_F1": test["micro"]["F1"], "test_macro_F1": test["macro_F1"],
              "test_micro_P": test["micro"]["P"], "test_micro_R": test["micro"]["R"]}
    json.dump(result, open(os.path.join(args.out, "result.json"), "w"), indent=2)
    print(f"NER test micro-F1={test['micro']['F1']:.4f}  macro-F1={test['macro_F1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
