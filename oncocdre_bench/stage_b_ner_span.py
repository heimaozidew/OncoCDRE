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


class SpanDataset(Dataset):
    def __init__(self, cases, tok, max_len=512, max_span=20):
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

                gold_tok = {}
                gold_ent = []
                for e in sd.entities:
                    gold_ent.append({"type": e.type, "text": e.text})
                    if e.type not in T2ID:
                        continue
                    sp = reback_span(e, sd.text, "first")
                    if sp is None:
                        continue
                    cs, ce = sp
                    toks = [i for i in real if offs[i][0] < ce and offs[i][1] > cs]
                    if not toks or (toks[-1] - toks[0] + 1) > max_span:
                        continue
                    gold_tok[(toks[0], toks[-1])] = T2ID[e.type]
                self.ex.append({"input_ids": enc["input_ids"], "offsets": offs,
                                "real": real, "gold_tok": gold_tok,
                                "gold_ent": gold_ent, "text": sd.text})

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        return self.ex[i]


def enumerate_spans(real, max_span):

    spans = []
    for a in range(len(real)):
        for b in range(a, min(a + max_span, len(real))):
            spans.append((real[a], real[b]))
    return spans


def collate(batch, pad_id):
    mx = max(len(b["input_ids"]) for b in batch)
    ids, am = [], []
    for b in batch:
        n = len(b["input_ids"]); pad = mx - n
        ids.append(b["input_ids"] + [pad_id] * pad)
        am.append([1] * n + [0] * pad)
    return torch.tensor(ids), torch.tensor(am), batch


class SpanNER(nn.Module):
    def __init__(self, enc_path, max_span=20, width_dim=64, n_cls=NUM_CLS, dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(enc_path)
        h = self.encoder.config.hidden_size
        self.width_emb = nn.Embedding(max_span + 1, width_dim)
        self.drop = nn.Dropout(dropout)
        self.clf = nn.Sequential(nn.Linear(2 * h + width_dim, h), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(h, n_cls))

    def encode(self, ids, am):
        return self.encoder(input_ids=ids, attention_mask=am).last_hidden_state

    def score_spans(self, H_b, spans):

        s_idx = torch.tensor([s for s, _ in spans], device=H_b.device)
        e_idx = torch.tensor([e for _, e in spans], device=H_b.device)
        w = torch.clamp(e_idx - s_idx, max=self.width_emb.num_embeddings - 1)
        rep = torch.cat([H_b[s_idx], H_b[e_idx], self.width_emb(w)], dim=-1)
        return self.clf(self.drop(rep))


def decode_spans(scores, spans, offsets, text):
    pred_ids = scores.argmax(-1).cpu().numpy()
    ents, raw = [], []
    for k, (s, e) in enumerate(spans):
        c = int(pred_ids[k])
        if c == 0:
            continue
        cs, ce = offsets[s][0], offsets[e][1]
        ents.append({"type": ID2T[c], "text": text[cs:ce]})
        raw.append((ID2T[c], cs, ce))
    return ents, raw


def partial_prf(gold_raw, pred_raw):

    tp = 0
    used = [False] * len(pred_raw)
    for (gt, gs, ge) in gold_raw:
        for j, (pt, ps, pe) in enumerate(pred_raw):
            if used[j] or pt != gt:
                continue
            if ps < ge and pe > gs:
                used[j] = True; tp += 1; break
    P = tp / len(pred_raw) if pred_raw else 0.0
    R = tp / len(gold_raw) if gold_raw else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return {"P": P, "R": R, "F1": F}


@torch.no_grad()
def evaluate(model, ds, pad_id, device, max_span, bs=8):
    model.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=lambda b: collate(b, pad_id))
    gold_all, pred_all = [], []
    gold_raw_all, pred_raw_all = [], []
    for ids, am, meta in dl:
        H = model.encode(ids.to(device), am.to(device))
        for k, b in enumerate(meta):
            spans = enumerate_spans(b["real"], max_span)
            sc = torch.cat([model.score_spans(H[k], spans[ci:ci + 4096])
                            for ci in range(0, len(spans), 4096)], 0)
            ents, raw = decode_spans(sc, spans, b["offsets"], b["text"])
            pred_all.extend(ents); gold_all.extend(b["gold_ent"])
            pred_raw_all.extend([(t, cs, ce) for (t, cs, ce) in raw])

            for e in b["gold_ent"]:
                gold_raw_all.append((e["type"], -1, -1))
    exact = metrics.ner_prf(gold_all, pred_all, "relaxed")

    f1s = []
    for t in TYPES:
        g = [e for e in gold_all if e["type"] == t]
        p = [e for e in pred_all if e["type"] == t]
        if not g and not p:
            continue
        f1s.append(metrics.ner_prf(g, p, "relaxed")["F1"])
    macro = sum(f1s) / len(f1s) if f1s else 0.0
    return exact, macro, f1s


@torch.no_grad()
def evaluate_partial(model, ds, pad_id, device, max_span, bs=8):

    model.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=lambda b: collate(b, pad_id))
    TP = NP = NG = 0
    for ids, am, meta in dl:
        H = model.encode(ids.to(device), am.to(device))
        for k, b in enumerate(meta):
            spans = enumerate_spans(b["real"], max_span)
            sc = torch.cat([model.score_spans(H[k], spans[ci:ci + 4096])
                            for ci in range(0, len(spans), 4096)], 0)
            _, praw = decode_spans(sc, spans, b["offsets"], b["text"])

            graw = [(ID2T[tid], b["offsets"][s][0], b["offsets"][e][1])
                    for (s, e), tid in b["gold_tok"].items()]
            used = [False] * len(praw); tpc = 0
            for (gt, gs, ge) in graw:
                for j, (pt, ps, pe) in enumerate(praw):
                    if used[j] or pt != gt:
                        continue
                    if ps < ge and pe > gs:
                        used[j] = True; tpc += 1; break
            TP += tpc; NP += len(praw); NG += len(graw)
    P = TP / NP if NP else 0.0; R = TP / NG if NG else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return {"P": P, "R": R, "F1": F, "n_gold": NG, "n_pred": NP}


def main():
    ap = argparse.ArgumentParser(description="Setting-B span-based (PURE-style) NER.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-span", type=int, default=20)
    ap.add_argument("--neg-per-pos", type=int, default=40)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", default="runs/sb_ner_span")
    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(args.encoder)
    pad_id = tok.pad_token_id
    ds_tr = SpanDataset(load_split("train", args.data_root), tok, args.max_len, args.max_span)
    ds_dev = SpanDataset(load_split("dev", args.data_root), tok, args.max_len, args.max_span)
    ds_te = SpanDataset(load_split("test", args.data_root), tok, args.max_len, args.max_span)
    print(f"segments  train={len(ds_tr)} dev={len(ds_dev)} test={len(ds_te)}", flush=True)

    model = SpanNER(args.encoder, args.max_span).to(device)
    dl = DataLoader(ds_tr, batch_size=args.bs, shuffle=True, collate_fn=lambda b: collate(b, pad_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total = len(dl) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * args.warmup_ratio), total)
    crit = nn.CrossEntropyLoss()

    best_dev, best = -1.0, {}
    for ep in range(1, args.epochs + 1):
        model.train(); tot = n = 0
        for ids, am, meta in dl:
            H = model.encode(ids.to(device), am.to(device))
            losses = []
            for k, b in enumerate(meta):
                spans = enumerate_spans(b["real"], args.max_span)
                gold = b["gold_tok"]
                labels = [gold.get(sp, 0) for sp in spans]
                pos = [i for i, l in enumerate(labels) if l > 0]
                neg = [i for i, l in enumerate(labels) if l == 0]
                random.shuffle(neg)
                keep = pos + neg[:max(1, len(pos) * args.neg_per_pos)]
                if not keep:
                    continue
                sub = [spans[i] for i in keep]
                lab = torch.tensor([labels[i] for i in keep], device=device)
                sc = model.score_spans(H[k], sub)
                losses.append(crit(sc, lab))
            if not losses:
                continue
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item(); n += 1
        exact, macro, _ = evaluate(model, ds_dev, pad_id, device, args.max_span, args.bs)
        print(f"epoch {ep:2d}  loss={tot/max(n,1):.4f}  dev exact micro-F1={exact['F1']:.4f} macro-F1={macro:.4f}", flush=True)
        if exact["F1"] > best_dev:
            best_dev = exact["F1"]; best = {"epoch": ep}
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    exact, macro, f1s = evaluate(model, ds_te, pad_id, device, args.max_span, args.bs)
    partial = evaluate_partial(model, ds_te, pad_id, device, args.max_span, args.bs)
    per_type = {t: round(f, 4) for t, f in zip([t for t in TYPES], f1s)}
    result = {"encoder": args.encoder, "best_dev_epoch": best.get("epoch"),
              "test_exact_micro_F1": exact["F1"], "test_exact_micro_P": exact["P"],
              "test_exact_micro_R": exact["R"], "test_exact_macro_F1": macro,
              "test_partial_micro_F1": partial["F1"], "test_partial_P": partial["P"],
              "test_partial_R": partial["R"]}
    json.dump(result, open(os.path.join(args.out, "result.json"), "w"), indent=2)
    print(f"NER-span EXACT micro-F1={exact['F1']:.4f} macro-F1={macro:.4f} | "
          f"PARTIAL(overlap) micro-F1={partial['F1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
