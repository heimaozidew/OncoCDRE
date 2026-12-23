from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from . import candidates, config, metrics
from .graph import build_patient_graph
from .loader import load_split, IntraRelation


def _inject_pred_entities(cases, predfile):

    import json as _j
    from .loader import Entity
    pred = _j.load(open(predfile))
    for case in cases:
        for sd in case.sub_documents:
            preds = pred.get(sd.doc_id, [])
            gold_by_sig = {}
            for e in sd.entities:
                gold_by_sig.setdefault((e.type, config.normalize_text(e.text)), []).append(e.id)
            new_ents = []
            for i, (typ, text) in enumerate(preds):
                sig = (typ, config.normalize_text(text))
                if gold_by_sig.get(sig):
                    eid = gold_by_sig[sig].pop(0)
                else:
                    eid = "PE%d" % i
                new_ents.append(Entity(id=eid, type=typ, text=text, canonical_id=None,
                                       temporal_state=None, attributes=None, doc_id=sd.doc_id))
            sd.entities = new_ents
    return cases


def _apply_pred_coref(cases):
    from .candidates import heuristic_coref
    for case in cases:
        hc = heuristic_coref(case)
        for sd in case.sub_documents:
            for e in sd.entities:
                e.canonical_id = hc[e.key]
    return cases


def _inject_pred_intra(cases, predfile):
    import json as _j
    pred = _j.load(open(predfile))
    for case in cases:
        for sd in case.sub_documents:
            tr = pred.get(sd.doc_id, [])
            sd.intra_relations = [IntraRelation(id=f"p{i}", type=r, head_id=h, tail_id=t, doc_id=sd.doc_id)
                                  for i, (h, t, r) in enumerate(tr)]
    return cases
from .stage1_atlop import ATLoss

CROSS2ID = {r: i + 1 for i, r in enumerate(config.CROSS_RELATIONS)}
ID2CROSS = {i: r for r, i in CROSS2ID.items()}
NUM_CLASS = len(config.CROSS_RELATIONS) + 1


ETYPES = [f"intra:{r}" for r in config.INTRA_RELATIONS] + ["coref", "temporal_next"]
ETYPE2ID = {e: i for i, e in enumerate(ETYPES)}


class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, labels):
        logits = logits.float()
        lab = labels.clone()
        lab[:, 0] = 0.0
        ce = F.binary_cross_entropy_with_logits(logits, lab, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * lab + (1 - p) * (1 - lab)
        return (ce * (1 - pt) ** self.gamma).mean()

    @staticmethod
    def get_label(logits):
        out = (torch.sigmoid(logits.float()) > 0.5).float()
        out[:, 0] = 0.0
        return out


class RGCNLayer(nn.Module):
    def __init__(self, in_d, out_d, n_rel, dropout=0.2):
        super().__init__()
        self.self_loop = nn.Linear(in_d, out_d)
        self.rel_w = nn.Parameter(torch.empty(n_rel, in_d, out_d))
        nn.init.xavier_uniform_(self.rel_w)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_type, deg):

        out = self.self_loop(x)
        if edge_index.numel() > 0:
            src = x[edge_index[0]]
            w = self.rel_w[edge_type]
            msg = torch.bmm(src.unsqueeze(1), w).squeeze(1)
            agg = torch.zeros_like(out)
            agg.index_add_(0, edge_index[1], msg)
            out = out + agg / deg.clamp(min=1).unsqueeze(1)
        return self.drop(F.relu(out))


class Stage2KG(nn.Module):
    def __init__(self, encoder_path, n_layers=2, num_class=NUM_CLASS, dropout=0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_path)
        h = self.encoder.config.hidden_size
        self.h = h
        self.layers = nn.ModuleList(
            [RGCNLayer(h, h, len(ETYPES), dropout) for _ in range(n_layers)])
        self.pair = nn.Sequential(
            nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(dropout),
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
        ei = ex["edge_index"].to(device)
        et = ex["edge_type"].to(device)
        deg = ex["deg"].to(device)
        for layer in self.layers:
            x = layer(x, ei, et, deg)
        pairs = ex["pairs"].to(device)
        hi, hj = x[pairs[:, 0]], x[pairs[:, 1]]
        feat = torch.cat([hi, hj, hi * hj], dim=-1)
        return self.pair(feat)


class CaseDataset(Dataset):
    def __init__(self, cases, tokenizer, type_pairs, max_len=512, max_seg_dist=3,
                 use_intra=True):
        self.tok = tokenizer
        self.max_len = max_len
        self.type_pairs = type_pairs
        self.max_seg_dist = max_seg_dist
        self.use_intra = use_intra
        self.examples = [e for e in (self._build(c) for c in cases) if e is not None]

    def _build(self, case):
        g = build_patient_graph(case)
        nodes, node_index = g["nodes"], g["node_index"]
        if len(nodes) < 2:
            return None
        subs = case.sub_documents
        doc_to_seg = {sd.doc_id: i for i, sd in enumerate(subs)}
        doc_order = {sd.doc_id: sd.order_index for sd in subs}

        seg_enc = [self.tok(sd.text, max_length=self.max_len, truncation=True,
                            return_offsets_mapping=True) for sd in subs]
        seg_ids = [e["input_ids"] for e in seg_enc]

        node_seg, node_tok = [], []
        for nd in nodes:
            si = doc_to_seg[nd["doc_id"]]
            text, offs = subs[si].text, seg_enc[si]["offset_mapping"]
            pos = text.find(nd["text"])
            toks = []
            if pos != -1:
                cs, ce = pos, pos + len(nd["text"])
                toks = [ti for ti, (a, b) in enumerate(offs)
                        if not (a == b == 0) and a < ce and b > cs]
            node_seg.append(si)
            node_tok.append(toks)

        e_src, e_dst, e_type = [], [], []
        for e in g["edges"]:
            if e["etype"] not in ETYPE2ID:
                continue
            if not self.use_intra and e["etype"].startswith("intra:"):
                continue
            e_src.append(e["src"]); e_dst.append(e["dst"])
            e_type.append(ETYPE2ID[e["etype"]])

        cands = candidates.gen_candidates(
            case, self.type_pairs, max_seg_dist=self.max_seg_dist)["union"]
        gold = {}
        for cr in case.cross_relations:
            gold.setdefault(frozenset((cr.head_key, cr.tail_key)),
                            set()).add(CROSS2ID.get(cr.type))
        pairs, labels, cand_fs = [], [], []
        for fs in cands:
            a, b = tuple(fs)
            if a not in node_index or b not in node_index:
                continue
            head, tail = (a, b) if doc_order[a[0]] <= doc_order[b[0]] else (b, a)
            pairs.append((node_index[head], node_index[tail]))
            lab = [0] * NUM_CLASS
            for t in gold.get(fs, ()):
                if t:
                    lab[t] = 1
            if sum(lab) == 0:
                lab[0] = 1
            labels.append(lab)
            cand_fs.append(fs)
        if not pairs:
            return None

        gold_tuples = {(cr.type, frozenset((cr.head_key, cr.tail_key)))
                       for cr in case.cross_relations}
        return {
            "seg_ids": seg_ids, "node_seg": node_seg, "node_tok": node_tok,
            "edge": (e_src, e_dst, e_type), "n_nodes": len(nodes),
            "pairs": pairs, "labels": labels, "cand_fs": cand_fs,
            "gold_tuples": gold_tuples,
        }

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def to_tensors(ex, pad_id):

    maxL = max(len(s) for s in ex["seg_ids"])
    ids, mask = [], []
    for s in ex["seg_ids"]:
        pad = maxL - len(s)
        ids.append(s + [pad_id] * pad)
        mask.append([1] * len(s) + [0] * pad)
    src, dst, etype = ex["edge"]
    deg = torch.zeros(ex["n_nodes"])
    for d in dst:
        deg[d] += 1
    return {
        "seg_ids": torch.tensor(ids, dtype=torch.long),
        "seg_mask": torch.tensor(mask, dtype=torch.long),
        "node_seg": ex["node_seg"], "node_tok": ex["node_tok"],
        "edge_index": torch.tensor([src, dst], dtype=torch.long)
        if src else torch.zeros(2, 0, dtype=torch.long),
        "edge_type": torch.tensor(etype, dtype=torch.long)
        if etype else torch.zeros(0, dtype=torch.long),
        "deg": deg,
        "pairs": torch.tensor(ex["pairs"], dtype=torch.long),
        "labels": torch.tensor(ex["labels"], dtype=torch.float),
        "cand_fs": ex["cand_fs"], "gold_tuples": ex["gold_tuples"],
    }


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def evaluate(model, dataset, pad_id, device, decode=ATLoss.get_label):
    model.eval()
    gold_all, pred_all = set(), set()
    with torch.no_grad():
        for ex in dataset.examples:
            t = to_tensors(ex, pad_id)
            logits = model(t, device)
            phat = decode(logits)
            for p, fs in enumerate(t["cand_fs"]):
                for c in range(1, NUM_CLASS):
                    if phat[p, c] > 0.5:
                        pred_all.add((ID2CROSS[c], fs))
            gold_all |= t["gold_tuples"]
    return metrics.relation_prf(gold_all, pred_all, config.CROSS_RELATIONS)


def evaluate_dump(model, dataset, pad_id, device, decode=ATLoss.get_label):
    model.eval()
    gold_all, pred_all = set(), set()
    with torch.no_grad():
        for ex in dataset.examples:
            t = to_tensors(ex, pad_id)
            logits = model(t, device)
            phat = decode(logits)
            for p, fs in enumerate(t["cand_fs"]):
                for c in range(1, NUM_CLASS):
                    if phat[p, c] > 0.5:
                        pred_all.add((ID2CROSS[c], fs))
            gold_all |= t["gold_tuples"]
    return gold_all, pred_all


def main():
    ap = argparse.ArgumentParser(description="Stage-2 KG/R-GCN cross-document RE.")
    ap.add_argument("--data-root", default=config.DEFAULT_DATA_ROOT)
    ap.add_argument("--encoder", required=True, help="local HF encoder dir (node feats)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--accum", type=int, default=4, help="cases per optimizer step")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--gnn-lr", type=float, default=1e-3)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--max-seg-dist", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=66)
    ap.add_argument("--out", default="runs/stage2_rgcn")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--loss", choices=["atloss", "focal"], default="atloss")
    ap.add_argument("--gamma", type=float, default=2.0, help="focal gamma")
    ap.add_argument("--no-intra-edges", action="store_true",
                    help="entity-only graph (drop intra:* edges; D1 ablation)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--cascade-intra", default="", help="prefix of Stage-1 predicted intra dump; replaces gold intra edges at dev/test")
    ap.add_argument("--pred-coref", action="store_true", help="overwrite gold canonical_id with heuristic coref clusters at dev/test (coref-cascade)")
    ap.add_argument("--pred-entities", default="", help="prefix of NER predicted-entity dump; replaces gold entities (end-to-end)")
    ap.add_argument("--dump-cross", default="", help="dump gold/pred cross tuples to PREFIX_{split}.json")
    args = ap.parse_args()
    use_intra = not args.no_intra_edges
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

    ds_tr = CaseDataset(train_cases, tok, type_pairs, args.max_len, args.max_seg_dist,
                        use_intra=use_intra)
    dev_cases = load_split("dev", args.data_root)
    te_cases = load_split("test", args.data_root)
    if args.cascade_intra:
        _inject_pred_intra(dev_cases, args.cascade_intra + "_dev.json")
        _inject_pred_intra(te_cases, args.cascade_intra + "_test.json")
        print(f"[cascade] replaced gold intra edges with Stage-1 preds from {args.cascade_intra}_*.json", flush=True)
    if args.pred_entities:
        _inject_pred_entities(dev_cases, args.pred_entities + "_dev.json")
        _inject_pred_entities(te_cases, args.pred_entities + "_test.json")
        print("[pred-entities] replaced gold entities with NER predictions (matched->gold id)", flush=True)
    if args.pred_coref:
        _apply_pred_coref(dev_cases)
        _apply_pred_coref(te_cases)
        print("[pred-coref] overwrote canonical_id with heuristic clusters at dev/test", flush=True)
    ds_dev = CaseDataset(dev_cases, tok, type_pairs,
                         args.max_len, args.max_seg_dist, use_intra=use_intra)
    ds_te = CaseDataset(te_cases, tok, type_pairs,
                        args.max_len, args.max_seg_dist, use_intra=use_intra)
    print(f"cases(with cands)  train={len(ds_tr)} dev={len(ds_dev)} test={len(ds_te)}",
          flush=True)

    model = Stage2KG(args.encoder, n_layers=args.n_layers).to(device)

    if args.eval_only:
        ckpt = args.ckpt or os.path.join(args.out, "best.pt")
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"[eval-only] loaded {ckpt}", flush=True)
        for sname, ds in [("dev", ds_dev), ("test", ds_te)]:
            r = evaluate(model, ds, pad_id, device, decode)
            if args.dump_cross:
                gg, pp = evaluate_dump(model, ds, pad_id, device, decode)
                with open(f"{args.dump_cross}_{sname}.json", "w") as f:
                    json.dump({"gold": [list(x) for x in gg], "pred": [list(x) for x in pp]}, f)
            print(f"=== {sname} ===  micro-F1={r['micro']['F1']:.4f} "
                  f"macro-F1={r['macro_F1']:.4f}", flush=True)
            for k, v in sorted(r["per_type"].items(), key=lambda x: -x[1]["F1"]):
                print(f"  {k:18s} F1={v['F1']:.4f} (P={v['P']:.3f} "
                      f"R={v['R']:.3f} n={v['n_gold']})")
        return

    crit = FocalLoss(args.gamma) if args.loss == "focal" else ATLoss()
    enc_params = list(model.encoder.parameters())
    gnn_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr},
                             {"params": gnn_params, "lr": args.gnn_lr}])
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
            best_dev = dev["micro"]["F1"]
            best = {"epoch": ep}
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    test = evaluate(model, ds_te, pad_id, device, decode)
    result = {"encoder": args.encoder, "best_dev_epoch": best.get("epoch"),
              "dev_micro_F1": best_dev, "test_micro_F1": test["micro"]["F1"],
              "test_macro_F1": test["macro_F1"],
              "test_per_type": {k: v["F1"] for k, v in test["per_type"].items()}}
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== TEST (Stage-2 cross-doc RE, decoupled) ===")
    print(f"micro-F1={test['micro']['F1']:.4f}  macro-F1={test['macro_F1']:.4f}")
    for k, v in sorted(test["per_type"].items(), key=lambda x: -x[1]["F1"]):
        print(f"  {k:18s} F1={v['F1']:.4f} (P={v['P']:.3f} R={v['R']:.3f} n={v['n_gold']})")


if __name__ == "__main__":
    main()
