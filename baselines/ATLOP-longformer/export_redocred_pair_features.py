import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer

from evaluation import to_official
from model import DocREModel
from prepro import read_docred
from utils import collate_fn, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export pair-level logits and features on Re-DocRED for downstream PA analysis."
    )
    parser.add_argument("--data_dir", default="/home/weifuyuan/dataset/ReDocRed", type=str)
    parser.add_argument("--transformer_type", default="roberta", type=str)
    parser.add_argument("--model_name_or_path", default="/home/weifuyuan/huggingface_models/roberta-large", type=str)
    parser.add_argument("--load_path", required=True, type=str)
    parser.add_argument("--dev_file", default="dev.json", type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--pred_json", default="", type=str)
    parser.add_argument("--max_seq_length", default=1024, type=int)
    parser.add_argument("--test_batch_size", default=8, type=int)
    parser.add_argument("--num_labels", default=4, type=int)
    parser.add_argument("--num_class", default=97, type=int)
    parser.add_argument("--feature_space", default="compact", choices=["compact", "bilinear", "logits"], type=str)
    parser.add_argument("--seed", default=66, type=int)
    parser.add_argument("--gpu_id", default="0", type=str)
    return parser.parse_args()


def flatten_labels_and_pairs(features: Sequence[Dict]) -> Tuple[np.ndarray, List[Tuple[str, int, int]]]:
    labels: List[List[float]] = []
    pair_keys: List[Tuple[str, int, int]] = []
    for feature in features:
        title = feature["title"]
        labels.extend(feature["labels"])
        pair_keys.extend((title, ht[0], ht[1]) for ht in feature["hts"])
    return np.asarray(labels, dtype=np.float32), pair_keys


def build_model(args: argparse.Namespace, tokenizer) -> DocREModel:
    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=args.num_class)
    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type
    backbone = AutoModel.from_pretrained(args.model_name_or_path, config=config)
    model = DocREModel(config, backbone, num_labels=args.num_labels)
    return model


def load_checkpoint(model: DocREModel, checkpoint_path: str) -> None:
    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
    if any(key.startswith("module.") for key in state):
        state = {key.replace("module.", "", 1): value for key, value in state.items()}
    model.load_state_dict(state, strict=False)


def compute_binary_outcomes(labels: np.ndarray, preds: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    gold_positive = labels[:, 1:].sum(axis=1) > 0
    pred_positive = preds[:, 1:].sum(axis=1) > 0
    outcomes = np.full(labels.shape[0], "TN", dtype=object)
    outcomes[gold_positive & pred_positive] = "TP"
    outcomes[(~gold_positive) & pred_positive] = "FP"
    outcomes[gold_positive & (~pred_positive)] = "FN"
    return gold_positive, pred_positive, outcomes.astype(str)


def run_inference(
    model: DocREModel,
    features: Sequence[Dict],
    device: torch.device,
    test_batch_size: int,
    feature_space: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dataloader = DataLoader(
        features,
        batch_size=test_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
    )
    preds: List[np.ndarray] = []
    logits_list: List[np.ndarray] = []
    feature_list: List[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            outputs = model(
                input_ids=batch[0].to(device),
                attention_mask=batch[1].to(device),
                entity_pos=batch[3],
                hts=batch[4],
                return_logits=True,
                return_features=feature_space != "logits",
                feature_view=feature_space if feature_space in {"compact", "bilinear"} else "compact",
            )
            pred = outputs[0].detach().cpu().numpy().astype(np.float32)
            logits = outputs[1].detach().cpu().numpy().astype(np.float32)
            if feature_space == "logits":
                pair_features = logits.copy()
            else:
                pair_features = outputs[2].detach().cpu().numpy().astype(np.float32)
            pred[np.isnan(pred)] = 0.0
            logits[np.isnan(logits)] = 0.0
            pair_features[np.isnan(pair_features)] = 0.0
            preds.append(pred)
            logits_list.append(logits)
            feature_list.append(pair_features)

    return (
        np.concatenate(preds, axis=0),
        np.concatenate(logits_list, axis=0),
        np.concatenate(feature_list, axis=0),
    )


def ensure_parent(path: str) -> None:
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    args.n_gpu = torch.cuda.device_count()
    args.device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    set_seed(args)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    dev_path = os.path.join(args.data_dir, args.dev_file)
    features = read_docred(dev_path, tokenizer, max_seq_length=args.max_seq_length)
    labels, pair_keys = flatten_labels_and_pairs(features)

    model = build_model(args, tokenizer)
    load_checkpoint(model, args.load_path)
    model.to(args.device)

    preds, logits, pair_features = run_inference(
        model,
        features,
        args.device,
        args.test_batch_size,
        args.feature_space,
    )
    gold_positive, pred_positive, outcomes = compute_binary_outcomes(labels, preds)
    confusion = dict(Counter(outcomes.tolist()))

    titles = np.asarray([title for title, _, _ in pair_keys])
    h_idx = np.asarray([h for _, h, _ in pair_keys], dtype=np.int64)
    t_idx = np.asarray([t for _, _, t in pair_keys], dtype=np.int64)

    ensure_parent(args.output_path)
    np.savez_compressed(
        args.output_path,
        titles=titles,
        h_idx=h_idx,
        t_idx=t_idx,
        labels=labels,
        preds=preds,
        logits=logits,
        features=pair_features,
        gold_positive=gold_positive.astype(np.int8),
        pred_positive=pred_positive.astype(np.int8),
        outcomes=outcomes.astype(str),
        feature_space=np.asarray(args.feature_space),
        checkpoint_path=np.asarray(args.load_path),
    )

    meta = {
        "data_dir": args.data_dir,
        "dev_file": args.dev_file,
        "model_name_or_path": args.model_name_or_path,
        "checkpoint_path": args.load_path,
        "feature_space": args.feature_space,
        "num_pairs": int(labels.shape[0]),
        "num_gold_positive": int(gold_positive.sum()),
        "confusion": confusion,
    }
    meta_path = f"{os.path.splitext(args.output_path)[0]}.json"
    ensure_parent(meta_path)
    with open(meta_path, "w", encoding="utf-8") as file:
        json.dump(meta, file, ensure_ascii=False, indent=2)

    if args.pred_json:
        ensure_parent(args.pred_json)
        official_preds = to_official(preds, features)
        with open(args.pred_json, "w", encoding="utf-8") as file:
            json.dump(official_preds, file, ensure_ascii=False, indent=2)

    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
