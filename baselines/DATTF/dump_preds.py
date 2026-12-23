import argparse, os, json, numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer
from model import DocREModel_KD
from utils import collate_fn_kd, label_collate_fn, get_label_input_ids, set_seed
from prepro import read_docred
from evaluate import to_official_by_doc, official_evaluate_benchmark


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./dataset/redocred")
    p.add_argument("--transformer_type", default="roberta")
    p.add_argument("--model_name_or_path", default="/home/weifuyuan/plm/roberta-large")
    p.add_argument("--config_name", default=""); p.add_argument("--tokenizer_name", default="")
    p.add_argument("--train_file", default="train_annotated.json")
    p.add_argument("--dev_file", default="dev.json"); p.add_argument("--test_file", default="test.json")
    p.add_argument("--max_seq_length", type=int, default=1024)
    p.add_argument("--test_batch_size", type=int, default=2)
    p.add_argument("--num_labels", type=int, default=4); p.add_argument("--num_class", type=int, default=97)
    p.add_argument("--num_attention", type=int, default=6); p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--ratio", type=int, default=128); p.add_argument("--gpu_id", default="0")
    p.add_argument("--gamma_pos", type=float, default=1.0); p.add_argument("--gamma_neg", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--use_diff", action="store_true"); p.add_argument("--diff_weight", type=float, default=1.0)
    p.add_argument("--diff_steps", type=int, default=50); p.add_argument("--diff_dmodel", type=int, default=256)
    p.add_argument("--diff_nlayers", type=int, default=3); p.add_argument("--diff_readout", default="cond")
    p.add_argument("--diff_nsamples", type=int, default=1); p.add_argument("--diff_nojoint", action="store_true")
    p.add_argument("--load_path", required=True)
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--tag", default="run")
    p.add_argument("--out_dir", default="./analysis")
    return p.parse_args()


def main():
    args = build_args()
    args.aux_weight = 1.0
    device = torch.device("cuda:" + args.gpu_id if torch.cuda.is_available() else "cpu")
    args.device = device; args.n_gpu = 1
    os.makedirs(args.out_dir, exist_ok=True)

    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=args.num_class)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    config.cls_token_id = tokenizer.cls_token_id; config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type; config.num_attention = args.num_attention
    config.dropout = args.dropout; config.ratio = args.ratio

    split_file = args.dev_file if args.split == "dev" else args.test_file
    feat_pkl = os.path.join(args.data_dir, "ref/%s_%s.pkl" % (args.split, args.transformer_type))
    features = torch.load(feat_pkl) if os.path.exists(feat_pkl) else read_docred(
        os.path.join(args.data_dir, split_file), tokenizer, max_seq_length=args.max_seq_length)
    train_features = torch.load(os.path.join(args.data_dir, "ref/train_%s.pkl" % args.transformer_type))
    print("[dump] %s features=%d" % (args.split, len(features)))

    bert_model = AutoModel.from_pretrained(args.model_name_or_path, config=config)
    try:
        label_features = get_label_input_ids(args.data_dir, tokenizer)
        label_loader = DataLoader(label_features, batch_size=36, shuffle=False,
                                  collate_fn=label_collate_fn, drop_last=False)
    except Exception:
        label_loader = None

    set_seed(args)
    model = DocREModel_KD(args, config, bert_model, num_labels=args.num_labels)
    if args.use_diff:
        R = args.num_class - 1; cnt = np.zeros(R); tot = 0
        for f in train_features:
            for lab in f['labels']:
                cnt += np.asarray(lab[1:], dtype=np.float64); tot += 1
        marg = np.clip(cnt / max(tot, 1), 1e-4, 1.0)
        model.init_diff_prior(torch.tensor(marg, dtype=torch.float))
    model.to(device)
    model.load_state_dict(torch.load(args.load_path, map_location=device), strict=False)
    model.eval()

    loader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False,
                        collate_fn=collate_fn_kd, drop_last=False)
    diff_probs_all, host_logits_all = [], []
    for batch in loader:
        inputs = {'input_ids': batch[0].to(device), 'attention_mask': batch[1].to(device),
                  'entity_pos': batch[3], 'hts': batch[4], 'mention_pos': batch[5],
                  'mention_hts': batch[6], 'padded_mention': batch[7], 'padded_mention_mask': batch[8],
                  'sentid_mask': batch[9], 'entity_types': batch[11], 'segment_spans': batch[12],
                  'label_loader': label_loader, 'return_diff_probs': True}
        with torch.no_grad():
            probs, logits_classifier = model(**inputs)
        diff_probs_all.append(probs.float().cpu())
        host_logits_all.append(logits_classifier.float().cpu())
    diff_probs = torch.cat(diff_probs_all, 0)
    host_logits = torch.cat(host_logits_all, 0)

    diff_pred = model.loss_fnt.get_label(model._probs_to_atlogits(diff_probs.to(device)),
                                         num_labels=args.num_labels).cpu().numpy()
    host_pred = model.loss_fnt.get_label(host_logits.to(device),
                                         num_labels=args.num_labels).cpu().numpy()

    avg_logits = 0.5 * (model._probs_to_atlogits(diff_probs.to(device)) + host_logits.to(device))
    avg_pred = model.loss_fnt.get_label(avg_logits, num_labels=args.num_labels).cpu().numpy()
    diff_pred[np.isnan(diff_pred)] = 0; host_pred[np.isnan(host_pred)] = 0; avg_pred[np.isnan(avg_pred)] = 0

    ans_diff = to_official_by_doc(diff_pred.astype(np.float32), features)
    ans_host = to_official_by_doc(host_pred.astype(np.float32), features)
    ans_avg = to_official_by_doc(avg_pred.astype(np.float32), features)

    def score(ans):
        r = official_evaluate_benchmark(ans, args.data_dir, args.train_file, split_file)

        return dict(F1=r[0]*100, Ign=r[2]*100, freq=r[6]*100, long_tail=r[7]*100,
                    intra=r[8]*100, inter=r[9]*100, npred=len(ans))

    sd, sh, sa = score(ans_diff), score(ans_host), score(ans_avg)
    print("=== %s  split=%s  ckpt=%s ===" % (args.tag, args.split, os.path.basename(args.load_path)))
    hdr = "%-6s %7s %7s %7s %7s %7s %7s %6s" % ("read", "F1", "Ign", "freq", "LT", "intra", "inter", "npred")
    print(hdr)
    for nm, s in [("diff", sd), ("host", sh), ("avg", sa)]:
        print("%-6s %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f %6d" % (
            nm, s["F1"], s["Ign"], s["freq"], s["long_tail"], s["intra"], s["inter"], s["npred"]))
    print("delta  %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f" % (
        sd["F1"]-sh["F1"], sd["Ign"]-sh["Ign"], sd["freq"]-sh["freq"],
        sd["long_tail"]-sh["long_tail"], sd["intra"]-sh["intra"], sd["inter"]-sh["inter"]))

    out = os.path.join(args.out_dir, "ans_%s_%s.json" % (args.tag, args.split))
    json.dump({"diff": ans_diff, "host": ans_host, "scores": {"diff": sd, "host": sh, "avg": sa}}, open(out, "w"))
    print("[dump] wrote", out)


if __name__ == "__main__":
    main()
