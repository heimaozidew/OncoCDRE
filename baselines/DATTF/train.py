import argparse
import os
import math
import numpy as np
import torch

import ujson as json
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.optimization import AdamW,get_linear_schedule_with_warmup

from model import DocREModel_KD
from utils import set_seed, collate_fn, collate_fn_kd, label_collate_fn, get_label_input_ids
from prepro import read_docred
from copy import deepcopy
from evaluate import to_official_by_doc, official_evaluate_benchmark


def get_lr(optimizer):
    lm_lr = optimizer.param_groups[0]['lr']
    classifier_lr = optimizer.param_groups[1]['lr']
    return lm_lr, classifier_lr


def train(args, model, train_features, dev_features, test_features, label_loader, bert_model):
    def finetune(features, optimizer, num_epoch, num_steps, args):
        n_e = 64
        train_scores = []
        dev_scores = []
        best_score = -1

        train_dataloader = DataLoader(features, batch_size=args.train_batch_size, shuffle=True,
                                      collate_fn=collate_fn_kd, drop_last=False)
        train_iterator = range(int(num_epoch))
        total_steps = int(len(train_dataloader) * num_epoch // args.gradient_accumulation_steps)
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                    num_training_steps=total_steps)

        print("Total steps: {}".format(total_steps))
        print("Warmup steps: {}".format(warmup_steps))
        grad_norms = []
        for epoch in train_iterator:
            model.zero_grad()
            for step, batch in enumerate(train_dataloader):
                model.train()
                inputs = {'input_ids': batch[0].to(args.device),
                          'attention_mask': batch[1].to(args.device),
                          'labels': batch[2],
                          'entity_pos': batch[3],
                          'hts': batch[4],
                          'mention_pos': batch[5],
                          'mention_hts': batch[6],
                          'padded_mention': batch[7],
                          'padded_mention_mask': batch[8],
                          'sentid_mask': batch[9],
                          'teacher_logits': batch[10],
                          'entity_types': batch[11],
                          'segment_spans': batch[12],

                          'label_loader': label_loader,
                          }
                pass

                loss = model(**inputs)
                loss = loss / args.gradient_accumulation_steps


                loss.backward()
                if step % args.gradient_accumulation_steps == 0:
                    if args.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                    optimizer.step()
                    lm_lr, classifier_lr = get_lr(optimizer)

                    scheduler.step()
                    model.zero_grad()
                    num_steps += 1
                    if num_steps % 50 == 0:
                        print("DATTF step %d loss %.4f" % (num_steps, loss.item()), flush=True)

                if (step + 1) == len(train_dataloader) - 1 or ((
                                                                       args.evaluation_steps > 0 and num_steps % args.evaluation_steps == 0 and step % args.gradient_accumulation_steps == 0) and num_steps > args.start_steps):
                    dev_score, dev_output = evaluate(args, model, dev_features, label_loader, tag="dev")


                    print(dev_output)
                    train_score = 0
                    train_scores.append(train_score)
                    dev_scores.append(dev_score)
                    lm_lr, classifier_lr = get_lr(optimizer)
                    print('Current Step: {:d},  Current LM lr: {:.5e}, Current Classifier lr: {:.5e}'.format(num_steps,
                                                                                                             lm_lr,
                                                                                                             classifier_lr))

                    if dev_score > best_score:
                        best_score = dev_score
                        pred, logits = report(args, model, test_features, label_loader)
                        with open(args.output_name, "w") as fh:
                            json.dump(pred, fh)
                        if args.save_path != "":
                            torch.save(model.state_dict(), args.save_path + args.name + ".ckpt")
                    if args.save_last != "":
                        torch.save(model.state_dict(), args.save_last + args.name + "_last.ckpt")

        return num_steps, train_scores, dev_scores

    new_layer = ["extractor", "bilinear", "classifier", "feature", "fc_squeeze", "fc_of", "fc_dy", "to_q", "to_kv",
                 "to_out", "decoder", "diff_"]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in new_layer)], },
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in new_layer)],
         "lr": args.classifier_lr},
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    num_steps = 0
    set_seed(args)
    model.zero_grad()
    num_steps, train_scores, dev_scores = finetune(train_features, optimizer, args.num_train_epochs, num_steps, args)


def evaluate(args, model, features, label_loader, tag="dev"):
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn_kd,
                            drop_last=False)
    preds = []

    for batch in dataloader:
        model.eval()

        inputs = {'input_ids': batch[0].to(args.device),
                  'attention_mask': batch[1].to(args.device),
                  'entity_pos': batch[3],
                  'hts': batch[4],
                  'mention_pos': batch[5],
                  'mention_hts': batch[6],
                  'padded_mention': batch[7],
                  'padded_mention_mask': batch[8],
                  'sentid_mask': batch[9],
                  'entity_types': batch[11],
                  'segment_spans': batch[12],
                  'label_loader': label_loader,
                  }
        with torch.no_grad():
            pred, *_ = model(**inputs)
            pred = pred.cpu().numpy()
            pred[np.isnan(pred)] = 0
            preds.append(pred)

    preds = np.concatenate(preds, axis=0).astype(np.float32)
    ans = to_official_by_doc(preds, features)

    if tag == 'dev':
        re_f1, evi_f1, re_f1_ignore_train_annotated, re_f1_ignore_train, re_p, re_r, re_f1_freq, re_f1_long_tail, \
        re_f1_intra, re_f1_inter, re_p_freq, re_r_freq, re_p_long_tail, re_r_long_tail = official_evaluate_benchmark(
            ans, args.data_dir, args.train_file,
            args.dev_file)
    elif tag == 'train':
        re_f1, evi_f1, re_f1_ignore_train_annotated, re_f1_ignore_train, re_p, re_r, re_f1_freq, re_f1_long_tail, re_f1_intra, re_f1_inter, re_p_freq, re_r_freq, re_p_long_tail, re_r_long_tail = official_evaluate_benchmark(
            ans, args.data_dir, args.train_file,
            args.train_file)
    else:
        re_f1, evi_f1, re_f1_ignore_train_annotated, re_f1_ignore_train, re_p, re_r, re_f1_freq, re_f1_long_tail, re_f1_intra, re_f1_inter, re_p_freq, re_r_freq, re_p_long_tail, re_r_long_tail = official_evaluate_benchmark(
            ans, args.data_dir, args.train_file,
            args.test_file)
    output = {
        tag + "_F1": re_f1 * 100,
        tag + "_F1_ign": re_f1_ignore_train_annotated * 100,
        tag + "_f1_freq": re_f1_freq * 100,
        tag + "_f1_long_tail": re_f1_long_tail * 100,
        tag + "_f1_intra": re_f1_intra * 100,
        tag + "_f1_inter": re_f1_inter * 100
    }
    return re_f1, output


def report(args, model, features, label_loader):
    dataloader = DataLoader(features, batch_size=args.test_batch_size, shuffle=False, collate_fn=collate_fn_kd,
                            drop_last=False)
    preds = []
    logits = []
    for batch in dataloader:
        model.eval()

        inputs = {'input_ids': batch[0].to(args.device),
                  'attention_mask': batch[1].to(args.device),
                  'entity_pos': batch[3],
                  'hts': batch[4],
                  'mention_pos': batch[5],
                  'mention_hts': batch[6],
                  'padded_mention': batch[7],
                  'padded_mention_mask': batch[8],
                  'sentid_mask': batch[9],
                  'entity_types': batch[11],
                  'segment_spans': batch[12],
                  'label_loader': label_loader,
                  }

        with torch.no_grad():
            pred, logit = model(**inputs)
            pred = pred.cpu().numpy()
            pred[np.isnan(pred)] = 0
            preds.append(pred)
            logits.append(logit.detach().cpu())

    preds = np.concatenate(preds, axis=0).astype(np.float32)
    preds = to_official_by_doc(preds, features)
    return preds, logits


def get_random_mask(train_features, drop_prob):
    new_features = []
    n_e = 64
    for old_feature in train_features:
        feature = deepcopy(old_feature)
        neg_labels = torch.tensor(feature['labels'])[:, 0]
        neg_index = torch.where(neg_labels == 1)[0]
        pos_index = torch.where(neg_labels == 0)[0]
        perm = torch.randperm(neg_index.size(0))
        sampled_negative_index = neg_index[perm[:int(drop_prob * len(neg_index))]]
        neg_mask = torch.ones(len(feature['labels']))
        neg_mask[sampled_negative_index] = 0

        pad_neg = torch.zeros((n_e, n_e))
        num_e = int(math.sqrt(len(neg_mask)))
        pad_neg[:num_e, :num_e] = neg_mask.view(num_e, num_e)
        feature['negative_mask'] = pad_neg
        new_features.append(feature)
    return new_features


def add_logits_to_features(features, logits):
    new_features = []
    for i, old_feature in enumerate(features):
        new_feature = deepcopy(old_feature)
        new_feature['teacher_logits'] = logits[i]
        assert logits[i].shape[0] == len(new_feature['hts'])
        new_features.append(new_feature)

    return new_features


def create_negative_mask(train_features, drop_prob):
    n_e = 64
    new_features = []
    for old_feature in train_features:
        feature = deepcopy(old_feature)
        neg_labels = np.array(feature['labels'])[:, 0]
        neg_index = np.squeeze(np.argwhere(neg_labels))
        sampled_negative_index = np.random.choice(neg_index, int(drop_prob * len(neg_index)))
        neg_mask = np.ones(len(feature['labels']))
        neg_mask[sampled_negative_index] = 0
        neg_mask = torch.tensor(neg_mask)
        pad_neg = torch.zeros((n_e, n_e))
        num_e = int(math.sqrt(len(neg_mask)))
        pad_neg[:num_e, :num_e] = neg_mask.view(num_e, num_e)
        feature['negative_mask'] = pad_neg
        new_features.append(feature)
    return new_features


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="./dataset/docred", type=str)
    parser.add_argument("--transformer_type", default="bert", type=str, choices=["xlm", "roberta", "bert"])
    parser.add_argument("--model_name_or_path", default="bert-base-cased", type=str)

    parser.add_argument("--train_file", default="train_annotated.json", type=str)
    parser.add_argument("--dev_file", default="dev.json", type=str)
    parser.add_argument("--test_file", default="test.json", type=str)
    parser.add_argument("--save_last", default="", type=str)
    parser.add_argument("--load_path", default="", type=str)
    parser.add_argument("--teacher_path", default="", type=str)
    parser.add_argument("--load_pretrained", default="", type=str)
    parser.add_argument("--knowledge_distil", default="", type=str)
    parser.add_argument("--output_name", default="result.json", type=str)

    parser.add_argument("--config_name", default="", type=str,
                        help="Pretrained config name or path if not the same as model_name")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Pretrained tokenizer name or path if not the same as model_name")
    parser.add_argument("--max_seq_length", default=1024, type=int,
                        help="The maximum total input sequence length after tokenization. Sequences longer "
                             "than this will be truncated, sequences shorter will be padded.")

    parser.add_argument("--train_batch_size", default=4, type=int,
                        help="Batch size for training.")
    parser.add_argument("--test_batch_size", default=8, type=int,
                        help="Batch size for testing.")
    parser.add_argument("--gradient_accumulation_steps", default=1, type=int,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--num_labels", default=4, type=int,
                        help="Max number of labels in prediction.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--classifier_lr", default=1e-4, type=float,
                        help="The initial learning rate for Classifier.")
    parser.add_argument("--adam_epsilon", default=1e-6, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--drop_prob", default=0.0, type=float,
                        help="Negative Sample Discard rate.")
    parser.add_argument("--gamma_pos", default=1.0, type=float,
                        help="Gamma for positive class")
    parser.add_argument("--save_path", default="./save_weight/", type=str)
    parser.add_argument("--gamma_neg", default=1.0, type=float,
                        help="Gamma for negative class")
    parser.add_argument("--drop_FP", default=0.0, type=float,
                        help="Potential FP Discard rate.")
    parser.add_argument("--gpu_id", default="1", type=str)
    parser.add_argument("--drop_FN", default=0.0, type=float,
                        help="Potential FN Discard rate.")
    parser.add_argument("--warmup_ratio", default=0.06, type=float,
                        help="Warm up ratio for Adam.")
    parser.add_argument("--num_train_epochs", default=30.0, type=float,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--evaluation_steps", default=-1, type=int,
                        help="Number of training steps between evaluations.")
    parser.add_argument("--start_steps", default=2000, type=int)
    parser.add_argument("--seed", type=int, default=66,
                        help="random seed for initialization")
    parser.add_argument("--num_class", type=int, default=97,
                        help="Number of relation types in dataset.")
    parser.add_argument("--name", type=str, default="kd")
    parser.add_argument("--ratio", type=int, default=32)
    parser.add_argument("--num_attention", type=int, default=6,
                        help="Number of attention")
    parser.add_argument("--dropout", default=0.0, type=float)

    parser.add_argument("--max_train", type=int, default=-1)
    parser.add_argument("--max_eval", type=int, default=-1)
    parser.add_argument("--use_diff", action="store_true",
                        help="Enable the discrete-diffusion joint relation decoder on top of DAATF.")
    parser.add_argument("--diff_weight", type=float, default=1.0)
    parser.add_argument("--aux_weight", type=float, default=1.0)
    parser.add_argument("--diff_steps", type=int, default=50)
    parser.add_argument("--diff_dmodel", type=int, default=256)
    parser.add_argument("--diff_nlayers", type=int, default=3)
    parser.add_argument("--diff_readout", type=str, default="cond", choices=["cond", "sample"])
    parser.add_argument("--diff_nsamples", type=int, default=1)
    parser.add_argument("--diff_nojoint", action="store_true",
                        help="ablate cross-pair attention (each pair attends only to itself)")
    parser.add_argument("--diff_noprocess", action="store_true",
                        help="E7 control: train head at fixed t=T / zeros input, plain BCE, no denoising curriculum")
    parser.add_argument("--diff_mlp", action="store_true",
                        help="capacity control: per-pair deep MLP readout head (no attention), param-matched to transformer")
    parser.add_argument("--diff_mlp_hidden", type=int, default=1536)
    parser.add_argument("--diff_hmc", action="store_true",
                        help="C-HMCNN coherent hierarchical head: coarse-relation parent supervision + Max-Constraint Loss (long-tail gradient sharing); training-only add-on, leaf readout unchanged")
    parser.add_argument("--diff_hmc_weight", type=float, default=0.5)
    args = parser.parse_args()
    args.name = "seed_" + str(args.seed)
    print(args.name + "\n")


    device = torch.device("cuda:" + args.gpu_id if torch.cuda.is_available() else "cpu")
    args.n_gpu = torch.cuda.device_count()
    args.device = device

    config = AutoConfig.from_pretrained(
        args.config_name if args.config_name else args.model_name_or_path,
        num_labels=args.num_class,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_name if args.tokenizer_name else args.model_name_or_path,
    )

    train_file = os.path.join(args.data_dir, args.train_file)
    dev_file = os.path.join(args.data_dir, args.dev_file)
    test_file = os.path.join(args.data_dir, args.test_file)
    if args.train_file == "train_annotated.json":
        train_out_file = os.path.join(args.data_dir, "ref/train" + "_" + args.transformer_type + ".pkl")
    else:
        train_out_file = os.path.join(args.data_dir, "ref/train_distant" + "_" + args.transformer_type + ".pkl")
    dev_out_file = os.path.join(args.data_dir, "ref/dev" + "_" + args.transformer_type + ".pkl")
    test_out_file = os.path.join(args.data_dir, "ref/test" + "_" + args.transformer_type + ".pkl")
    read = read_docred
    if os.path.exists(train_out_file):
        train_features = torch.load(train_out_file)
        print('Loaded train features')
    else:
        train_features = read(train_file, tokenizer, max_seq_length=args.max_seq_length)
        torch.save(train_features, train_out_file)
        print('Created and saved new train features')

    if os.path.exists(dev_out_file):
        dev_features = torch.load(dev_out_file)
        print('Loaded dev features')
    else:
        dev_features = read(dev_file, tokenizer, max_seq_length=args.max_seq_length)
        torch.save(dev_features, dev_out_file)
        print('Created and saved new dev features')

    if os.path.exists(test_out_file):
        test_features = torch.load(test_out_file)
        print('Loaded test features')
    else:
        test_features = read(test_file, tokenizer, max_seq_length=args.max_seq_length)
        torch.save(test_features, test_out_file)
        print('Created and saved new test features')
    n_e = 64

    bert_model = AutoModel.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
    )

    config.cls_token_id = tokenizer.cls_token_id
    config.sep_token_id = tokenizer.sep_token_id
    config.transformer_type = args.transformer_type
    config.num_attention = args.num_attention
    config.dropout = args.dropout
    config.ratio = args.ratio
    try:
        label_features = get_label_input_ids(args.data_dir, tokenizer)
        label_loader = DataLoader(label_features, batch_size=36, shuffle=False, collate_fn=label_collate_fn,
                                  drop_last=False)
    except Exception as _e:
        print('[diff] get_label_input_ids skipped (unused):', _e)
        label_loader = None

    if getattr(args, 'max_train', -1) > 0:
        train_features = train_features[:args.max_train]; print('[smoke] train ->', len(train_features))
    if getattr(args, 'max_eval', -1) > 0:
        dev_features = dev_features[:args.max_eval]; test_features = test_features[:args.max_eval]
        print('[smoke] dev/test ->', len(dev_features), len(test_features))

    set_seed(args)
    model = DocREModel_KD(args, config, bert_model, num_labels=args.num_labels)
    if getattr(args, 'use_diff', False):
        R = args.num_class - 1
        cnt = np.zeros(R, dtype=np.float64); tot = 0
        for f in train_features:
            for lab in f['labels']:
                cnt += np.asarray(lab[1:], dtype=np.float64); tot += 1
        marg = np.clip(cnt / max(tot, 1), 1e-4, 1.0)
        model.init_diff_prior(torch.tensor(marg, dtype=torch.float))
        print('[diff] R=%d pairs=%d top-marg=%s' % (R, tot, sorted(marg.tolist(), reverse=True)[:5]))
    model.to(device)

    if args.load_pretrained != "":

        model.load_state_dict(torch.load(args.load_pretrained), strict=False)
        print('Loaded from checkpoint')
        dev_score, dev_output = evaluate(args, model, dev_features, label_loader, tag="dev")
        print(dev_output)
        train(args, model, train_features, dev_features, test_features, label_loader, bert_model)
    elif args.knowledge_distil != "":
        print('KD_pretraining')
        student_model = AutoModel.from_pretrained(args.model_name_or_path,
                                                  from_tf=bool(".ckpt" in args.model_name_or_path),
                                                  config=config,
                                                  )
        student_model = DocREModel_KD(args, config, student_model, num_labels=args.num_labels)
        student_model.to(device)
        train(args, student_model, train_features, dev_features, test_features, label_loader, bert_model)
    elif args.teacher_path != "":
        model.load_state_dict(torch.load(args.teacher_path), strict=False)
        dev_score, dev_output = evaluate(args, model, dev_features, label_loader, tag="dev")
        print(dev_output)
        pred, logits = report(args, model, train_features, label_loader)
        new_features = add_logits_to_features(train_features, logits)
        torch.save(new_features, os.path.join(args.data_dir, args.save_path + args.name + "_t.ckpt"))

        with open(args.output_name, "w") as fh:
            json.dump(pred, fh)
    elif args.load_path != "":
        model.load_state_dict(torch.load(args.load_path), strict=False)
        dev_score, dev_output = evaluate(args, model, dev_features, label_loader, tag="dev")
        test_score, test_output = evaluate(args, model, test_features, label_loader, tag="test")
        print(dev_output)
        print(test_output)
        pred, logits = report(args, model, test_features, label_loader)
        with open(args.output_name, "w") as fh:
            json.dump(pred, fh)
    else:
        train(args, model, train_features, dev_features, test_features, label_loader, bert_model)
        test_score, test_output = evaluate(args, model, test_features, label_loader, tag="test")

if __name__ == "__main__":
    main()
