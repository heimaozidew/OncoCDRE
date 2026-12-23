import torch
import torch.nn as nn

from losses import ATLoss


class DocREModel(nn.Module):
    def __init__(self, config, model, emb_size=768, block_size=64, num_labels=-1):
        super().__init__()
        self.config = config
        self.model = model
        self.hidden_size = config.hidden_size
        self.loss_fnt = ATLoss()
        self.head_extractor = nn.Linear(config.hidden_size, emb_size)
        self.tail_extractor = nn.Linear(config.hidden_size, emb_size)
        self.bilinear = nn.Linear(emb_size * block_size, config.num_labels)
        self.emb_size = emb_size
        self.block_size = block_size
        self.num_labels = num_labels

    def encode(self, input_ids, attention_mask, entity_pos):


        gam = torch.zeros_like(input_ids)
        gam[:, 0] = 1
        out = self.model(input_ids, attention_mask=attention_mask, global_attention_mask=gam)
        return out.last_hidden_state

    def get_ht(self, sequence_output, entity_pos, hts):
        offset = 1
        c = sequence_output.size(1)
        hss, tss = [], []
        for i in range(len(entity_pos)):
            embs = []
            for e in entity_pos[i]:
                me = [sequence_output[i, s + offset] for (s, en) in e if s + offset < c]
                if me:
                    embs.append(torch.logsumexp(torch.stack(me, dim=0), dim=0))
                else:
                    embs.append(torch.zeros(self.hidden_size).to(sequence_output))
            entity_embs = torch.stack(embs, dim=0)
            ht_i = torch.LongTensor(hts[i]).to(sequence_output.device)
            hss.append(torch.index_select(entity_embs, 0, ht_i[:, 0]))
            tss.append(torch.index_select(entity_embs, 0, ht_i[:, 1]))
        return torch.cat(hss, dim=0), torch.cat(tss, dim=0)

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                entity_pos=None, hts=None, instance_mask=None,
                return_logits=False, return_features=False):
        sequence_output = self.encode(input_ids, attention_mask, entity_pos)
        hs, ts = self.get_ht(sequence_output, entity_pos, hts)
        hs = torch.tanh(self.head_extractor(hs))
        ts = torch.tanh(self.tail_extractor(ts))
        b1 = hs.view(-1, self.emb_size // self.block_size, self.block_size)
        b2 = ts.view(-1, self.emb_size // self.block_size, self.block_size)
        bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(-1, self.emb_size * self.block_size)
        logits = self.bilinear(bl)
        output = (self.loss_fnt.get_label(logits, num_labels=self.num_labels),)
        if labels is not None:
            labels = [torch.tensor(label) for label in labels]
            labels = torch.cat(labels, dim=0).to(logits)
            loss = self.loss_fnt(logits.float(), labels.float())
            output = (loss.to(sequence_output),) + output
        return output
