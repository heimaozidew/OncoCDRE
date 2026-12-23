import torch
import torch.nn as nn
from opt_einsum import contract
from long_seq import process_long_input
from losses import balanced_loss as ATLoss
import torch.nn.functional as F


try:
    from allennlp.modules.matrix_attention import DotProductMatrixAttention, CosineMatrixAttention, BilinearMatrixAttention
    from element_wise import ElementWiseMatrixAttention
except Exception:
    DotProductMatrixAttention = CosineMatrixAttention = BilinearMatrixAttention = ElementWiseMatrixAttention = None
from attn_unet import AttentionUNet
from diff_decoder import MultiRelDecoder

class DocREModel(nn.Module):
    def __init__(self, config, args, model, emb_size=768, block_size=64, num_labels=-1):
        super().__init__()
        self.config = config
        self.bert_model = model
        self.hidden_size = config.hidden_size
        self.loss_fnt = ATLoss()

        self.head_extractor = nn.Linear(1 * config.hidden_size + args.unet_out_dim, emb_size)
        self.tail_extractor = nn.Linear(1 * config.hidden_size + args.unet_out_dim, emb_size)


        self.bilinear = nn.Linear(emb_size * block_size, config.num_labels)

        self.emb_size = emb_size
        self.block_size = block_size
        self.num_labels = num_labels

        self.bertdrop = nn.Dropout(0.6)
        self.unet_in_dim = args.unet_in_dim
        self.unet_out_dim = args.unet_in_dim
        self.liner = nn.Linear(config.hidden_size, args.unet_in_dim)
        self.min_height = args.max_height
        self.channel_type = args.channel_type
        self.segmentation_net = AttentionUNet(input_channels=args.unet_in_dim,
                                              class_number=args.unet_out_dim,
                                              down_channel=args.down_dim)


        self.use_diff = getattr(args, 'use_diff', False)
        self.diff_weight = getattr(args, 'diff_weight', 1.0)
        self.aux_weight = getattr(args, 'aux_weight', 1.0)
        self.diff_readout = getattr(args, 'diff_readout', 'cond')
        self.diff_nsamples = getattr(args, 'diff_nsamples', 1)
        self.total_labels = config.num_labels
        if self.use_diff:
            self.R = self.total_labels - 1
            self.decoder = MultiRelDecoder(d_cond=3 * emb_size, num_rel=self.R,
                                           d_model=getattr(args, 'diff_dmodel', 256),
                                           n_layers=getattr(args, 'diff_nlayers', 3),
                                           num_steps=getattr(args, 'diff_steps', 50))
            self.register_buffer('diff_pos_weight', torch.ones(self.R))

    def init_diff_prior(self, marg):

        marg = marg.to(self.decoder.m.device).float().clamp(1e-4, 1.0)
        self.decoder.m.copy_(marg)
        pw = ((1.0 - marg) / marg.clamp_min(1e-3)).clamp(max=20.0)
        self.diff_pos_weight.copy_(pw)

    @torch.no_grad()
    def _diff_readout(self, cond_p, counts):
        device = cond_p.device
        P, R, T = cond_p.size(0), self.R, self.decoder.num_steps
        if self.diff_readout == 'cond':
            y = torch.zeros(P, R, device=device)
            t_pair = torch.full((P,), T, device=device, dtype=torch.long)
            return torch.sigmoid(self.decoder.denoise_logits(y, cond_p, t_pair, counts).float())
        m = self.decoder.m
        acc = torch.zeros(P, R, device=device)
        for _ in range(self.diff_nsamples):
            y = (torch.rand(P, R, device=device) < m.unsqueeze(0)).float()
            for t in range(T, 0, -1):
                t_pair = torch.full((P,), t, device=device, dtype=torch.long)
                p1 = torch.sigmoid(self.decoder.denoise_logits(y, cond_p, t_pair, counts).float())
                if t == 1:
                    acc += p1; break
                ab_t = self.decoder.alpha_bar[t]; ab_tm1 = self.decoder.alpha_bar[t - 1]
                a_t = (ab_t / ab_tm1).clamp(max=1.0); m_r = m.unsqueeze(0); yt = y
                term1_0 = a_t * (yt == 0).float() + (1 - a_t) * (1 - m_r)
                term1_1 = a_t * (yt == 1).float() + (1 - a_t) * m_r
                qbar_0 = ab_tm1 * (1 - p1) + (1 - ab_tm1) * (1 - m_r)
                qbar_1 = ab_tm1 * p1 + (1 - ab_tm1) * m_r
                post1 = term1_1 * qbar_1; post0 = term1_0 * qbar_0
                pnext = post1 / (post0 + post1 + 1e-9)
                y = (torch.rand_like(pnext) < pnext).float()
        return acc / self.diff_nsamples

    def _probs_to_atlogits(self, probs):

        P = probs.size(0)
        L = torch.zeros(P, self.total_labels, device=probs.device, dtype=torch.float)
        p = probs.clamp(1e-4, 1 - 1e-4)
        L[:, 1:] = torch.log(p / (1 - p))
        L[:, 0] = 0.0
        return L

    def encode(self, input_ids, attention_mask,entity_pos):
        config = self.config
        if config.transformer_type == "bert":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id]
        elif config.transformer_type == "roberta":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id, config.sep_token_id]
        sequence_output, attention = process_long_input(self.bert_model, input_ids, attention_mask, start_tokens, end_tokens)
        return sequence_output, attention

    def get_hrt(self, sequence_output, attention, entity_pos, hts):
        offset = 1 if self.config.transformer_type in ["bert", "roberta"] else 0
        bs, h, _, c = attention.size()


        hss, tss, rss = [], [], []
        entity_es = []
        entity_as = []
        for i in range(len(entity_pos)):
            entity_embs, entity_atts = [], []
            for entity_num, e in enumerate(entity_pos[i]):
                if len(e) > 1:
                    e_emb, e_att = [], []
                    for start, end in e:
                        if start + offset < c:

                            e_emb.append(sequence_output[i, start + offset])
                            e_att.append(attention[i, :, start + offset])
                    if len(e_emb) > 0:
                        e_emb = torch.logsumexp(torch.stack(e_emb, dim=0), dim=0)
                        e_att = torch.stack(e_att, dim=0).mean(0)
                    else:
                        e_emb = torch.zeros(self.config.hidden_size).to(sequence_output)
                        e_att = torch.zeros(h, c).to(attention)
                else:
                    start, end = e[0]
                    if start + offset < c:
                        e_emb = sequence_output[i, start + offset]
                        e_att = attention[i, :, start + offset]
                    else:
                        e_emb = torch.zeros(self.config.hidden_size).to(sequence_output)
                        e_att = torch.zeros(h, c).to(attention)
                entity_embs.append(e_emb)
                entity_atts.append(e_att)
            for _ in range(self.min_height-entity_num-1):
                entity_atts.append(e_att)

            entity_embs = torch.stack(entity_embs, dim=0)
            entity_atts = torch.stack(entity_atts, dim=0)


            entity_es.append(entity_embs)
            entity_as.append(entity_atts)
            ht_i = torch.LongTensor(hts[i]).to(sequence_output.device)
            hs = torch.index_select(entity_embs, 0, ht_i[:, 0])
            ts = torch.index_select(entity_embs, 0, ht_i[:, 1])

            hss.append(hs)
            tss.append(ts)
        hss = torch.cat(hss, dim=0)
        tss = torch.cat(tss, dim=0)
        return hss, tss, entity_es, entity_as

    def get_mask(self, ents, bs, ne, run_device):
        ent_mask = torch.zeros(bs, ne, device=run_device)
        rel_mask = torch.zeros(bs, ne, ne, device=run_device)
        for _b in range(bs):
            ent_mask[_b, :len(ents[_b])] = 1
            rel_mask[_b, :len(ents[_b]), :len(ents[_b])] = 1
        return ent_mask, rel_mask


    def get_ht(self, rel_enco, hts):
        htss = []
        for i in range(len(hts)):
            ht_index = hts[i]
            for (h_index, t_index) in ht_index:
                htss.append(rel_enco[i,h_index,t_index])
        htss = torch.stack(htss,dim=0)
        return htss

    def get_channel_map(self, sequence_output, entity_as):


        bs,_,d = sequence_output.size()

        ne = self.min_height

        index_pair = []
        for i in range(ne):
            tmp = torch.cat((torch.ones((ne, 1), dtype=int) * i, torch.arange(0, ne).unsqueeze(1)), dim=-1)
            index_pair.append(tmp)
        index_pair = torch.stack(index_pair, dim=0).reshape(-1, 2).to(sequence_output.device)
        map_rss = []
        for b in range(bs):
            entity_atts = entity_as[b]
            h_att = torch.index_select(entity_atts, 0, index_pair[:, 0])
            t_att = torch.index_select(entity_atts, 0, index_pair[:, 1])
            ht_att = (h_att * t_att).mean(1)
            ht_att = ht_att / (ht_att.sum(1, keepdim=True) + 1e-5)
            rs = contract("ld,rl->rd", sequence_output[b], ht_att)
            map_rss.append(rs)
        map_rss = torch.cat(map_rss, dim=0).reshape(bs, ne, ne, d)
        return map_rss

    def forward(self,
                input_ids=None,
                attention_mask=None,
                labels=None,
                entity_pos=None,
                hts=None,
                instance_mask=None,
                ):

        sequence_output, attention = self.encode(input_ids, attention_mask,entity_pos)

        bs, sequen_len, d = sequence_output.shape
        run_device = sequence_output.device.index
        ne = max([len(x) for x in entity_pos])
        ent_mask, rel_mask = self.get_mask(entity_pos, bs, ne, run_device)


        hs, ts, entity_embs, entity_as = self.get_hrt(sequence_output, attention, entity_pos, hts)


        if self.channel_type == 'context-based':
            feature_map = self.get_channel_map(sequence_output, entity_as)

            attn_input = self.liner(feature_map).permute(0, 3, 1, 2).contiguous()

        elif self.channel_type == 'similarity-based':
            ent_encode = sequence_output.new_zeros(bs, self.min_height, d)
            for _b in range(bs):
                entity_emb = entity_embs[_b]
                entity_num = entity_emb.size(0)
                ent_encode[_b, :entity_num, :] = entity_emb

            similar1 = DotProductMatrixAttention()(ent_encode, ent_encode).unsqueeze(-1)
            similar2 = CosineMatrixAttention()(ent_encode, ent_encode).unsqueeze(-1)
            similar3 = BilinearMatrixAttention(self.emb_size,self.self.emb_size).to(ent_encode.device)(ent_encode, ent_encode).unsqueeze(-1)
            attn_input = torch.cat([similar1,similar2,similar3],dim=-1).permute(0, 3, 1, 2).contiguous()
        else:
            raise Exception("channel_type must be specify correctly")


        attn_map = self.segmentation_net(attn_input)
        h_t = self.get_ht (attn_map, hts)

        hs = torch.tanh(self.head_extractor(torch.cat([hs, h_t], dim=1)))
        ts = torch.tanh(self.tail_extractor(torch.cat([ts, h_t], dim=1)))


        b1 = hs.view(-1, self.emb_size // self.block_size, self.block_size)
        b2 = ts.view(-1, self.emb_size // self.block_size, self.block_size)
        bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(-1, self.emb_size * self.block_size)
        logits = self.bilinear(bl)


        diff_cond_p, counts = None, [len(h) for h in hts]
        diff_active = self.use_diff and (not torch.is_grad_enabled())
        if self.use_diff:
            cond = torch.cat([hs, ts, hs * ts], dim=1)
            diff_cond_p = self.decoder.cond_proj(cond)

        if diff_active:
            probs = self._diff_readout(diff_cond_p, counts)
            pred = self.loss_fnt.get_label(self._probs_to_atlogits(probs), num_labels=self.num_labels)
        else:
            pred = self.loss_fnt.get_label(logits, num_labels=self.num_labels)

        output = pred
        if labels is not None:
            labels = [torch.tensor(label) for label in labels]
            labels = torch.cat(labels, dim=0).to(logits)
            loss = self.loss_fnt(logits.float(), labels.float()) * self.aux_weight
            if self.use_diff and torch.is_grad_enabled():
                y0 = labels[:, 1:].float()
                T = self.decoder.num_steps
                t_doc = torch.randint(1, T + 1, (len(counts),), device=logits.device)
                t_pair = torch.repeat_interleave(t_doc, torch.tensor(counts, device=logits.device))
                yt = self.decoder.q_sample(y0, t_pair)
                logits0 = self.decoder.denoise_logits(yt, diff_cond_p, t_pair, counts)
                diff_loss = F.binary_cross_entropy_with_logits(
                    logits0.float(), y0, pos_weight=self.diff_pos_weight.to(logits.device))
                loss = loss + self.diff_weight * diff_loss
            output = (loss.to(sequence_output), pred)
        return output
