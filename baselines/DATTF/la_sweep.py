import argparse, os, numpy as np, torch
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
    p.add_argument("--train_file", default="train_annotated.json")
    p.add_argument("--dev_file", default="dev.json"); p.add_argument("--test_file", default="test.json")
    p.add_argument("--max_seq_length", type=int, default=1024); p.add_argument("--test_batch_size", type=int, default=2)
    p.add_argument("--num_labels", type=int, default=4); p.add_argument("--num_class", type=int, default=97)
    p.add_argument("--num_attention", type=int, default=6); p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--ratio", type=int, default=128); p.add_argument("--gpu_id", default="0")
    p.add_argument("--gamma_pos", type=float, default=1.0); p.add_argument("--gamma_neg", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--use_diff", action="store_true"); p.add_argument("--diff_weight", type=float, default=1.0)
    p.add_argument("--diff_steps", type=int, default=100); p.add_argument("--diff_dmodel", type=int, default=256)
    p.add_argument("--diff_nlayers", type=int, default=3); p.add_argument("--diff_readout", default="cond")
    p.add_argument("--diff_nsamples", type=int, default=1); p.add_argument("--diff_nojoint", action="store_true")
    p.add_argument("--diff_noprocess", action="store_true")
    p.add_argument("--load_path", required=True)
    return p.parse_args()


def collect(model, features, args, device, label_loader):
    loader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn_kd, drop_last=False)
    probs_all = []
    for batch in loader:
        inputs = {'input_ids': batch[0].to(device), 'attention_mask': batch[1].to(device),
                  'entity_pos': batch[3], 'hts': batch[4], 'mention_pos': batch[5], 'mention_hts': batch[6],
                  'padded_mention': batch[7], 'padded_mention_mask': batch[8], 'sentid_mask': batch[9],
                  'entity_types': batch[11], 'segment_spans': batch[12], 'label_loader': label_loader,
                  'return_diff_probs': True}
        with torch.no_grad():
            probs, _ = model(**inputs)
        probs_all.append(probs.float().cpu())
    return torch.cat(probs_all, 0)


def score(atlogits, log_pi, lam, model, args, features, split_file):
    adj = atlogits.clone()
    adj[:, 1:] = adj[:, 1:] - lam * log_pi.unsqueeze(0)
    pred = model.loss_fnt.get_label(adj.to(next(model.parameters()).device), num_labels=args.num_labels).cpu().numpy()
    pred[np.isnan(pred)] = 0
    ans = to_official_by_doc(pred.astype(np.float32), features)
    r = official_evaluate_benchmark(ans, args.data_dir, args.train_file, split_file)
    return dict(F1=r[0]*100, Ign=r[2]*100, freq=r[6]*100, LT=r[7]*100, intra=r[8]*100, inter=r[9]*100)


def main():
    args = build_args(); args.aux_weight = 1.0
    device = torch.device("cuda:" + args.gpu_id if torch.cuda.is_available() else "cpu"); args.device = device; args.n_gpu = 1
    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=args.num_class)
    tok = AutoTokenizer.from_pretrained(args.model_name_or_path)
    config.cls_token_id = tok.cls_token_id; config.sep_token_id = tok.sep_token_id
    config.transformer_type = args.transformer_type; config.num_attention = args.num_attention
    config.dropout = args.dropout; config.ratio = args.ratio
    dev_f = torch.load(os.path.join(args.data_dir, "ref/dev_%s.pkl" % args.transformer_type))
    test_f = torch.load(os.path.join(args.data_dir, "ref/test_%s.pkl" % args.transformer_type))
    train_features = torch.load(os.path.join(args.data_dir, "ref/train_%s.pkl" % args.transformer_type))
    bert = AutoModel.from_pretrained(args.model_name_or_path, config=config)
    try:
        label_loader = DataLoader(get_label_input_ids(args.data_dir, tok), batch_size=36, shuffle=False,
                                  collate_fn=label_collate_fn, drop_last=False)
    except Exception:
        label_loader = None
    set_seed(args)
    model = DocREModel_KD(args, config, bert, num_labels=args.num_labels)
    R = args.num_class - 1; cnt = np.zeros(R); tot = 0
    for f in train_features:
        for lab in f['labels']:
            cnt += np.asarray(lab[1:], dtype=np.float64); tot += 1
    marg = np.clip(cnt / max(tot, 1), 1e-4, 1.0)
    model.init_diff_prior(torch.tensor(marg, dtype=torch.float))
    model.to(device); model.load_state_dict(torch.load(args.load_path, map_location=device), strict=False); model.eval()

    log_pi = torch.log(model.decoder.m.detach().cpu())
    dev_atl = model._probs_to_atlogits(collect(model, dev_f, args, device, label_loader).to(device)).cpu()
    test_atl = model._probs_to_atlogits(collect(model, test_f, args, device, label_loader).to(device)).cpu()

    grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0]
    print("ckpt=%s" % os.path.basename(args.load_path))
    print("%5s | %7s %7s %7s | %7s %7s %7s" % ("lam", "devF1", "devLT", "devIgn", "testF1", "testLT", "testIgn"))
    dev_rows, test_rows = {}, {}
    for lam in grid:
        d = score(dev_atl, log_pi, lam, model, args, dev_f, args.dev_file)
        t = score(test_atl, log_pi, lam, model, args, test_f, args.test_file)
        dev_rows[lam] = d; test_rows[lam] = t
        print("%5.1f | %7.2f %7.2f %7.2f | %7.2f %7.2f %7.2f" % (lam, d["F1"], d["LT"], d["Ign"], t["F1"], t["LT"], t["Ign"]))
    best_f1 = max(grid, key=lambda l: dev_rows[l]["F1"])
    best_lt = max(grid, key=lambda l: dev_rows[l]["LT"])
    print("--- selected by DEV ---")
    print("best-dev-F1 lam=%.1f -> TEST F1=%.2f LT=%.2f Ign=%.2f (vs lam0 F1=%.2f LT=%.2f)" % (
        best_f1, test_rows[best_f1]["F1"], test_rows[best_f1]["LT"], test_rows[best_f1]["Ign"],
        test_rows[0.0]["F1"], test_rows[0.0]["LT"]))
    print("best-dev-LT lam=%.1f -> TEST F1=%.2f LT=%.2f Ign=%.2f" % (
        best_lt, test_rows[best_lt]["F1"], test_rows[best_lt]["LT"], test_rows[best_lt]["Ign"]))


if __name__ == "__main__":
    main()
