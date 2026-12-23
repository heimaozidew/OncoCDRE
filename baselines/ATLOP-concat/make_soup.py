parse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default=os.path.expanduser("~/Baseline/ATLOP/runs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["uniform", "encoder_only"], default="uniform")
    ap.add_argument("--head_seed", default="seed70", help="encoder_only 模式保留谁的头")
    ap.add_argument("--encoder_prefix", default="model.", help="编码器键前缀（其余视为头）")
    args = ap.parse_args()

    fs = sorted(glob.glob(args.runs_dir + "/seed*/checkpoint/atlop_roberta_redocred_seed*.ckpt"))
    assert len(fs) >= 2, fs
    sds = [torch.load(f, map_location="cpu") for f in fs]
    head_sd = next(torch.load(f, map_location="cpu") for f in fs if args.head_seed in f)
    k0 = list(sds[0].keys())
    out = {}
    n_avg = n_head = 0
    for k in k0:
        t0 = sds[0][k]
        is_enc = k.startswith(args.encoder_prefix)
        if args.mode == "encoder_only" and not is_enc:
            out[k] = head_sd[k]; n_head += 1; continue
        if torch.is_floating_point(t0):
            acc = torch.zeros_like(t0, dtype=torch.float64)
            for s in sds: acc += s[k].double()
            out[k] = (acc/len(sds)).to(t0.dtype); n_avg += 1
        else:
            out[k] = t0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(out, args.out)
    print(f"mode={args.mode} averaged={n_avg} head_kept={n_head} -> {args.out}")

    print("non-encoder keys:", [k for k in k0 if not k.startswith(args.encoder_prefix)])

if __name__ == "__main__":
    main()
