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

TYPES = config.ENTITY_TYPES
T2ID = {t: i + 1 for i, t in enumerate(TYPES)}
ID2T = {i + 1: t for i, t in enumerate(TYPES)}
NUM_CLS = len(TYPES) + 1


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class SegDataset(Dataset):
    def __init__(self, cases, tok, max_len=480, max_span=20):
        self.ex = []
        self.max_span = max_span
        for case in cases:
            for sd in case.sub_documents:
                if not sd.text:
                    continue
                enc = tok(sd.text, truncation=True, max_length=max_len,
                          return_offsets_mapping=True)
                offs = enc["offset_mapping"]
                real = [i for i, (a, b) in enumerate(offs) if a < b]
                if not real:
                    continue
                gold = {}
                for e in sd.entities:
                    if e.type not in T2ID:
                        continue
                    sp = reback_span(e, sd.text, "first")
                    if sp is None:
                        continue
                    cs, ce = sp
                    toks = [i for i in real if offs[i][0] < ce and offs[i][1] > cs]
                    if not toks or (toks[-1] - toks[0] + 1) > max_span:
                        continue
                    gold[(toks[0], toks[-1])] = T2ID[e.type]
                self.ex.append({"input_ids": enc["input_ids"], "offsets": offs,
                                "real": real, "gold": gold,
                                "gold_ent": [{"type": e.type, "text": e.text} for e in sd.entities],
                                "text": sd.text})

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        return self.ex[i]


def enumerate_spans(real, max_span):
    out = []
    for a in range(len(real)):
        for b in range(a, min(a + max_span, len(real))):
            out.append((real[a], real[b]))
    return out


class PLMarkerNER(nn.Module):
    def __init__(self, enc_path, n_cls=NUM_CLS, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(enc_path)
        self.emb = self.encoder.get_input_embeddings()
        h = self.encoder.config.hidden_size

        self.marker = nn.Embedding(2, h)
        self.drop = nn.Dropout(dropout)
        self.clf = nn.Linear(4 * h, n_cls)
        self.h = h

    def _base_marker_token(self):

        return None

    def forward_group(self, input_ids, spans, device, group=256):

        L = len(input_ids)
        ids = torch.tensor(input_ids, device=device)
        text_emb = self.emb(ids)
        all_logits = []
        for c0 in range(0, len(spans), group):
            chunk = spans[c0:c0 + group]
            K = len(chunk)
            N = L + 2 * K

            sm = self.marker(torch.zeros(K, dtype=torch.long, device=device))
            em = self.marker(torch.ones(K, dtype=torch.long, device=device))
            inp = torch.cat([text_emb, sm, em], dim=0).unsqueeze(0)

            pos = list(range(L)) + [s for (s, e) in chunk] + [e for (s, e) in chunk]
            pos = torch.tensor(pos, device=device).unsqueeze(0)

            am = torch.zeros(N, N, device=device)
            am[:L, :L] = 1
            for k in range(K):
                si = L + k; ei = L + K + k
                am[si, :L] = 1; am[si, si] = 1; am[si, ei] = 1
                am[ei, :L] = 1; am[ei, ei] = 1; am[ei, si] = 1
            am = am.unsqueeze(0)
            tti = torch.zeros((1, N), dtype=torch.long, device=device)
            out = self.encoder(inputs_embeds=inp, attention_mask=am,
                               position_ids=pos, token_type_ids=tti).last_hidden_state[0]
            sm_h = out[L:L + K]
            em_h = out[L + K:L + 2 * K]
            st_h = out[torch.tensor([s for (s, e) in chunk], device=device)]
            en_h = out[torch.tensor([e for (s, e) in chunk], device=device)]
            feat = self.drop(torch.cat([sm_h, em_h, st_h, en_h], dim=-1))
            all_logits.append(self.clf(feat))
        return torch.cat(all_logits, dim=0)


def decode(span_logits, spans, offsets, text):
    pred = span_logits.argmax(-1).cpu().numpy()
    ents = []
    for k, (s, e) in enumerate(spans):
        c = int(pred[k])
        if c == 0:
            continue
        cs, ce = offsets[s][0], offsets[e][1]
        ents.append({"type": ID2T[c], "text": text[cs:ce]})
    return ents


@torch.no_grad()
def evaluate(model, ds, device, max_span, max_segs=None):
    model.eval()
    gold_all, pred_all = [], []
    items = ds.ex[:max_segs] if max_segs else ds.ex
    for b in items:
        spans = enumerate_spans(b["real"], max_span)
        logits = model.forward_group(b["input_ids"], spans, device)
        pred_all.extend(decode(logits, spans, b["offsets"], b["text"]))
        gold_all.extend(b["gold_ent"])
    micro = metrics.ner_prf(gold_all, pred_all, "relaxed")
    f1s = []
    for t in TYPES:
        g = [e for e in gold_all if e["type"] == t]; p = [e for e in pred_all if e["type"] == t]
        if g or p:
            f1s.append(metrics.ner_prf(g, p, "relaxed")["F1"])
    macro = sum(f1s) / len(f1s) if f1s else 0.0
    return micro, macro


def main():
    ap = argparse.ArgumentParser(description="Setting-B PL-Marker (levitated markers) NER.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=480)
    ap.add_argument("--max-span", type=int, default=20)
    ap.add_argument("--neg-per-pos", type=int, default=40)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", default="runs/sb_ner_plm")
    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.encoder)
    ds_tr = SegDataset(load_split("train", args.data_root), tok, args.max_len, args.max_span)
    ds_dev = SegDataset(load_split("dev", args.data_root), tok, args.max_len, args.max_span)
    ds_te = SegDataset(load_split("test", args.data_root), tok, args.max_len, args.max_span)
    print(f"segments  train={len(ds_tr)} dev={len(ds_dev)} test={len(ds_te)}", flush=True)

    model = PLMarkerNER(args.encoder).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = len(ds_tr) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(steps * args.warmup_ratio), steps)
    crit = nn.CrossEntropyLoss()

    best_dev, best = -1.0, {}
    order = list(range(len(ds_tr)))
    for ep in range(1, args.epochs + 1):
        model.train(); random.shuffle(order); tot = n = 0
        for idx in order:
            b = ds_tr[idx]
            spans = enumerate_spans(b["real"], args.max_span)
            labels = [b["gold"].get(sp, 0) for sp in spans]
            pos = [i for i, l in enumerate(labels) if l > 0]
            neg = [i for i, l in enumerate(labels) if l == 0]
            random.shuffle(neg)
            keep = pos + neg[:max(1, len(pos) * args.neg_per_pos)]
            if not keep:
                continue
            sub = [spans[i] for i in keep]
            lab = torch.tensor([labels[i] for i in keep], device=device)
            logits = model.forward_group(b["input_ids"], sub, device)
            loss = crit(logits, lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item(); n += 1
        micro, macro = evaluate(model, ds_dev, device, args.max_span, max_segs=250)
        print(f"epoch {ep:2d}  loss={tot/max(n,1):.4f}  dev micro-F1={micro['F1']:.4f} macro-F1={macro:.4f}", flush=True)
        if micro["F1"] > best_dev:
            best_dev = micro["F1"]; best = {"epoch": ep}
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    micro, macro = evaluate(model, ds_te, device, args.max_span)
    result = {"encoder": args.encoder, "best_dev_epoch": best.get("epoch"),
              "test_exact_micro_F1": micro["F1"], "test_exact_micro_P": micro["P"],
              "test_exact_micro_R": micro["R"], "test_exact_macro_F1": macro}
    json.dump(result, open(os.path.join(args.out, "result.json"), "w"), indent=2)
    print(f"PL-Marker NER  test exact micro-F1={micro['F1']:.4f}  macro-F1={macro:.4f}", flush=True)


if __name__ == "__main__":
    main()
