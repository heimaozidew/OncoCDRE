import argparse, os, numpy as np, torch
from types import SimpleNamespace
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer
from model import DocREModel_KD
from prepro import read_docred
from utils import collate_fn_kd
from evaluate import to_official_by_doc, official_evaluate_benchmark


def build_model(args, device):
    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=args.num_class)
    tok = AutoTokenizer.from_pretrained(args.model_name_or_path)
    config.cls_token_id = tok.cls_token_id; config.sep_token_id = tok.sep_token_id
    config.transformer_type = args.transformer_type
    config.num_attention = args.num_attention; config.dropout = args.dropout; config.ratio = args.ratio
    bert = AutoModel.from_pretrained(args.model_name_or_path, config=config)
    margs = SimpleNamespace(gamma_pos=1.0, gamma_neg=1.0, use_diff=True, diff_weight=1.0, aux_weight=1.0,
                            diff_steps=args.diff_steps, diff_dmodel=args.diff_dmodel,
                            diff_nlayers=args.diff_nlayers, diff_readout='cond', diff_nsamples=1)
    model = DocREModel_KD(margs, config, bert, num_labels=args.num_labels)
    sd = torch.load(args.load_path, map_location='cpu')
    model.load_state_dict(sd, strict=False)
    model.to(device); model.eval()
    return model, tok


def load_feats(args, tok, split_file):
    pkl = os.path.join(args.data_dir, 'ref', os.path.splitext(split_file)[0] + '_' + args.transformer_type + '.pkl')
    if os.path.exists(pkl):
        return torch.load(pkl)
    return read_docred(os.path.join(args.data_dir, split_file), tok, max_seq_length=args.max_seq_length)


@torch.no_grad()
def collect(model, features, device, tbs, readout, nsamples):
    model.diff_readout = readout; model.diff_nsamples = nsamples
    loader = DataLoader(features, batch_size=tbs, shuffle=False, collate_fn=collate_fn_kd, drop_last=False)
    out = []
    for batch in loader:
        inputs = {'input_ids': batch[0].to(device), 'attention_mask': batch[1].to(device),
                  'entity_pos': batch[3], 'hts': batch[4], 'return_diff_probs': True}
        probs, _ = model(**inputs)
        out.append(probs.float().cpu())
    return torch.cat(out, 0)


def metrics_at_tau(model, probs, features, data_dir, train_file, truth_file, tau, num_labels):
    P, R = probs.shape
    L = torch.zeros(P, R + 1)
    p = probs.clamp(1e-4, 1 - 1e-4)
    L[:, 1:] = torch.log(p / (1 - p))
    L[:, 0] = float(np.log(tau / (1 - tau)))
    pred = model.loss_fnt.get_label(L, num_labels=num_labels).numpy().astype(np.float32)
    ans = to_official_by_doc(pred, features)
    if len(ans) == 0:
        return 0.0, 0.0, 0.0
    r = official_evaluate_benchmark(ans, data_dir, train_file, truth_file)
    return r[0] * 100, r[2] * 100, r[7] * 100


def sweep(model, dev_probs, dev_feats, test_probs, test_feats, args, tag):
    best_t, best = 0.5, (-1, -1, -1)
    for tau in np.arange(0.10, 0.86, 0.02):
        f1, ign, lt = metrics_at_tau(model, dev_probs, dev_feats, args.data_dir, args.train_file,
                                     args.dev_file, float(tau), args.num_labels)
        if f1 > best[0]:
            best, best_t = (f1, ign, lt), float(tau)
    tf1, tign, tlt = metrics_at_tau(model, test_probs, test_feats, args.data_dir, args.train_file,
                                    args.test_file, best_t, args.num_labels)
    print(f"[{tag:22s}] tau={best_t:.3f} | dev F1={best[0]:.2f} Ign={best[1]:.2f} "
          f"| TEST F1={tf1:.2f} Ign={tign:.2f} LT={tlt:.2f}", flush=True)
    return tf1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--load_path', required=True)
    ap.add_argument('--data_dir', default='./dataset/redocred')
    ap.add_argument('--model_name_or_path', default='/home/weifuyuan/plm/roberta-large')
    ap.add_argument('--transformer_type', default='roberta')
    ap.add_argument('--train_file', default='train_annotated.json')
    ap.add_argument('--dev_file', default='dev.json')
    ap.add_argument('--test_file', default='test.json')
    ap.add_argument('--num_class', type=int, default=97)
    ap.add_argument('--num_labels', type=int, default=4)
    ap.add_argument('--num_attention', type=int, default=6)
    ap.add_argument('--dropout', type=float, default=0.0)
    ap.add_argument('--ratio', type=int, default=128)
    ap.add_argument('--diff_steps', type=int, default=50)
    ap.add_argument('--diff_dmodel', type=int, default=256)
    ap.add_argument('--diff_nlayers', type=int, default=3)
    ap.add_argument('--test_batch_size', type=int, default=2)
    ap.add_argument('--max_seq_length', type=int, default=1024)
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu); device = torch.device('cuda:%d' % args.gpu)
    model, tok = build_model(args, device)
    dev_feats = load_feats(args, tok, args.dev_file)
    test_feats = load_feats(args, tok, args.test_file)

    print('== baseline: cond @ fixed 0.5 (sanity) ==', flush=True)
    dev_c = collect(model, dev_feats, device, args.test_batch_size, 'cond', 1)
    test_c = collect(model, test_feats, device, args.test_batch_size, 'cond', 1)
    bf1, bign, blt = metrics_at_tau(model, test_c, test_feats, args.data_dir, args.train_file, args.test_file, 0.5, args.num_labels)
    print(f"[cond @0.5 (baseline)  ] TEST F1={bf1:.2f} Ign={bign:.2f} LT={blt:.2f}", flush=True)

    print('== threshold + sample-ensemble sweep ==', flush=True)
    sweep(model, dev_c, dev_feats, test_c, test_feats, args, 'cond + thr-tune')
    samp = {}
    for ns in [5, 10, 20]:
        dev_s = collect(model, dev_feats, device, args.test_batch_size, 'sample', ns)
        test_s = collect(model, test_feats, device, args.test_batch_size, 'sample', ns)
        samp[ns] = (dev_s, test_s)
        sweep(model, dev_s, dev_feats, test_s, test_feats, args, f'sample{ns} + thr-tune')

    for ns in [10, 20]:
        dev_s, test_s = samp[ns]
        sweep(model, 0.5 * (dev_c + dev_s), dev_feats, 0.5 * (test_c + test_s), test_feats, args,
              f'cond+sample{ns} + thr')


if __name__ == '__main__':
    main()
