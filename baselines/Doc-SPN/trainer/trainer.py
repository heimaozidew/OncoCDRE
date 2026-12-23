import torch, random, gc
from torch import nn, optim
from tqdm import tqdm
from torch.optim import AdamW
from utils.average_meter import AverageMeter
from utils.functions import formulate_gold
from utils.metric import metric, num_metric, overlap_metric, metric_family

CROSS_TYPES = ["Stable", "Improves", "Progresses", "Resolved", "Recurred",
               "TreatmentResponse", "SideEffect", "Metastasis"]


class Trainer(nn.Module):
    def __init__(self, model, data, args):
        super().__init__()
        self.args = args
        self.model = model
        self.data = data

        no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
        component = ['encoder', 'decoder']
        grouped_params = [
            {
                'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay) and component[0] in n],
                'weight_decay': args.weight_decay,
                'lr': args.encoder_lr
            },
            {
                'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay) and component[0] in n],
                'weight_decay': 0.0,
                'lr': args.encoder_lr
            },
            {
                'params': [p for n, p in self.model.named_parameters() if
                           not any(nd in n for nd in no_decay) and component[1] in n],
                'weight_decay': args.weight_decay,
                'lr': args.decoder_lr
            },
            {
                'params': [p for n, p in self.model.named_parameters() if
                           any(nd in n for nd in no_decay) and component[1] in n],
                'weight_decay': 0.0,
                'lr': args.decoder_lr
            }
        ]
        if args.optimizer == 'Adam':
            self.optimizer = optim.Adam(grouped_params)
        elif args.optimizer == 'AdamW':
            self.optimizer = AdamW(grouped_params)
        else:
            raise Exception("Invalid optimizer.")
        if args.use_gpu:
            self.cuda()

    def train_model(self):
        best_f1 = 0
        best_result_epoch = 0
        best_test = None
        train_loader = self.data.train_loader
        train_num = len(train_loader)
        batch_size = self.args.batch_size
        total_batch = train_num // batch_size + 1

        for epoch in range(self.args.max_epoch):

            self.model.train()
            self.model.zero_grad()
            self.optimizer = self.lr_decay(self.optimizer, epoch, self.args.lr_decay)
            print("=== Epoch %d train ===" % epoch, flush=True)
            avg_loss = AverageMeter()
            random.shuffle(train_loader)
            for batch_id in range(total_batch):
                start = batch_id * batch_size
                end = (batch_id + 1) * batch_size
                if end > train_num:
                    end = train_num
                train_instance = train_loader[start:end]

                if not train_instance:
                    continue
                input_ids, attention_mask, targets, _ = self.model.batchify(train_instance)
                loss, _ = self.model(input_ids, attention_mask, targets)
                avg_loss.update(loss.item(), 1)

                loss.backward()
                if self.args.max_grad_norm != 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                if (batch_id + 1) % self.args.gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    self.model.zero_grad()
                if batch_id % 100 == 0 and batch_id != 0:
                    print("     Instance: %d; loss: %.4f" % (start, avg_loss.avg), flush=True)
            gc.collect()
            torch.cuda.empty_cache()

            print("=== Epoch %d DEV ===" % epoch, flush=True)
            dev_result = self.eval_model(self.data.valid_loader)
            f1 = dev_result['f1']
            if f1 > best_f1:
                best_f1 = f1
                best_result_epoch = epoch
                print("=== Epoch %d TEST (new best dev) ===" % epoch, flush=True)
                test_result = self.eval_model(self.data.test_loader)
                best_test = test_result
                print("BEST so far: dev_f1=%.4f  test_f1=%.4f (epoch %d)" % (best_f1, best_test['f1'], epoch), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        print("Best dev f1 = %f at epoch %d." % (best_f1, best_result_epoch), flush=True)
        if best_test is not None:
            print("FINAL TEST at best-dev epoch %d: all17_f1=%.4f  CROSS_f1=%.4f  INTRA_f1=%.4f  (all17 P=%.4f R=%.4f)" % (
                best_result_epoch, best_test['f1'], best_test['cross_f1'], best_test['intra_f1'],
                best_test['precision'], best_test['recall']), flush=True)


    def eval_model(self, eval_loader):
        self.model.eval()

        prediction, gold = {}, {}
        with torch.no_grad():
            batch_size = self.args.batch_size
            eval_num = len(eval_loader)
            total_batch = eval_num // batch_size + 1
            for batch_id in range(total_batch):
                start = batch_id * batch_size
                end = (batch_id + 1) * batch_size
                if end > eval_num:
                    end = eval_num
                eval_instance = eval_loader[start:end]
                if not eval_instance:
                    continue
                input_ids, attention_mask, target, info = self.model.batchify(eval_instance)
                gold.update(formulate_gold(target, info))

                gen_triples = self.model.gen_triples(input_ids, attention_mask, info)
                prediction.update(gen_triples)

        overlap_metric(prediction, gold)
        print("***************Overall Performance***************")
        result = metric(prediction, gold)

        alpha = self.data.relational_alphabet
        cross_ids = set(alpha.instance2index[t] for t in CROSS_TYPES if t in alpha.instance2index)
        intra_ids = set(alpha.instance2index.values()) - cross_ids
        cross_r = metric_family(prediction, gold, cross_ids, "CROSS-doc(8)")
        intra_r = metric_family(prediction, gold, intra_ids, "INTRA-doc(9)")
        result["cross_f1"], result["intra_f1"] = cross_r["f1"], intra_r["f1"]
        result["cross"], result["intra"] = cross_r, intra_r
        return result

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)

    @staticmethod
    def lr_decay(optimizer, epoch, decay_rate):

        if epoch != 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] = param_group['lr'] * (1 - decay_rate)

        return optimizer
