import argparse
import os
import sys
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer


sys.path.insert(0, "/home/weifuyuan/BESC/ATLOP")
from evaluate import official_evaluate_benchmark, to_official_by_doc


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DocREModel
from prepro import read_docred
from utils import set_seed, collate_fn


def run_inference(model, features, device, test_batch_size, num_labels):
    dataloader = DataLoader(features, batch_size=test_batch_size, shuffle=False,
                            collate_fn=collate_fn, drop_last=False)
    preds = []
    model.eval()
    for batch in dataloader:
        inputs = {
            "input_ids": batch[0].to(device),
            "attention_mask": batch[1].to(device),
            "entity_pos": batch[3],
            "hts": batch[4],
        }
        with torch.no_grad():
            pred, *_ = model(**inputs)
            pred = pred.cpu().numpy()
            pred[np.isnan(pred)] = 0
            preds.append(pred)
    preds = np.concatenate(preds, axis=0).astype(np.float32)
    return preds


def evaluate_split(model, features, device, test_batch_size, num_labels,
                   data_dir, train_file, eval_file, tag):
    preds = run_inference(model, features, device, test_batch_size, num_labels)
    pred_result = to_official_by_doc(preds, features)

    re_f1, evi_f1, re_f1_ign, re_f1_ign_dist, re_p, re_r, \
        re_f1_freq, re_f1_long_tail, re_f1_intra, re_f1_inter, \
        re_p_freq, re_r_freq, re_p_long_tail, re_r_long_tail = \
        official_evaluate_benchmark(pred_result, data_dir, train_file, eval_file)

    print(f"\n{'='*50}")
    print(f"[{tag}] Results")
    print(f"{'='*50}")
    print(f"  F1        : {re_f1*100:.2f}")
    print(f"  F1_ign    : {re_f1_ign*100:.2f}")
    print(f"  Precision : {re_p*100:.2f}")
    print(f"  Recall    : {re_r*100:.2f}")
    print(f"  F1_freq   : {re_f1_freq*100:.2f}")
    print(f"  F1_long   : {re_f1_long_tail*100:.2f}")
    print(f"  F1_intra  : {re_f1_intra*100:.2f}")
    print(f"  F1_inter  : {re_f1_inter*100:.2f}")
    print(f"  #preds    : {int(preds.sum())}")
    print(f"{'='*50}\n")

    return pred_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/home/weifuyuan/dataset/ReDocRed")
    parser.add_argument("--transformer_type", default="roberta")
    parser.add_argument("--model_name_or_path",
                        default="/home/weifuyuan/huggingface_models/roberta-large")
    parser.add_argument("--load_path",
                        default="checkpoint/atlop_roberta_redocred.ckpt")
    parser.add_argument("--train_file", default="train_annotated.json")
    parser.add_argument("--dev_file", default="dev.json")
    parser.add_argument("--test_file", default="test.json")
    parser.add_argument("--output_dir", default="result")
    parser.add_argument("--max_seq_length", default=1024, type=int)
    parser.add_argument("--test_batch_size", default=8, type=int)
    parser.add_argument("--num_labels", default=4, type=int)
    parser.add_argument("--num_class", default=97, type=int)
    parser.add_argument("--seed", default=66, type=int)
    parser.add_argument("--gpu_id", default="0")
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    args.device = device
    set_seed(args)

    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=args.num_class)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type

    backbone = AutoModel.from_pretrained(
        args.model_name_or_path,
        from_tf=False,
        config=config,
    )
    model = DocREModel(config, backbone, num_labels=args.num_labels)
    state = torch.load(args.load_path, map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    print(f"Loaded checkpoint: {args.load_path}")

    dev_features = read_docred(
        os.path.join(args.data_dir, args.dev_file), tokenizer,
        max_seq_length=args.max_seq_length)
    test_features = read_docred(
        os.path.join(args.data_dir, args.test_file), tokenizer,
        max_seq_length=args.max_seq_length)

    os.makedirs(args.output_dir, exist_ok=True)


    dev_pred = evaluate_split(
        model, dev_features, device, args.test_batch_size, args.num_labels,
        args.data_dir, args.train_file, args.dev_file, tag="DEV")
    dev_out = os.path.join(args.output_dir, "dev_pred.json")
    with open(dev_out, "w") as fh:
        json.dump(dev_pred, fh, indent=2, ensure_ascii=False)
    print(f"Dev predictions saved to: {dev_out}  ({len(dev_pred)} triples)")


    test_preds_arr = run_inference(model, test_features, device,
                                   args.test_batch_size, args.num_labels)
    test_pred = to_official_by_doc(test_preds_arr, test_features)
    test_out = os.path.join(args.output_dir, "test_pred.json")
    with open(test_out, "w") as fh:
        json.dump(test_pred, fh, indent=2, ensure_ascii=False)
    print(f"Test predictions saved to: {test_out}  ({len(test_pred)} triples)")

    try:
        evaluate_split(
            model, test_features, device, args.test_batch_size, args.num_labels,
            args.data_dir, args.train_file, args.test_file, tag="TEST")
    except Exception as e:
        print(f"[TEST eval skipped — test.json likely has no labels: {e}]")


if __name__ == "__main__":
    main()
