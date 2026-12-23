import torch
import torch.nn as nn
from opt_einsum import contract
from long_seq import process_long_input
from losses import AFLoss
import torch.nn.functional as F
from axial_attention import AxialAttention, AxialImageTransformer
import numpy as np
import math
from itertools import accumulate
import copy
from diff_decoder import MultiRelDecoder
from rel_taxonomy import CHILD_OF, N_PARENTS


def batch_index(tensor, index, pad=False):
    if tensor.shape[0] != index.shape[0]:
        raise Exception()

    if not pad:
        return torch.stack([tensor[i][index[i]] for i in range(index.shape[0])])
    else:
        return padded_stack([tensor[i][index[i]] for i in range(index.shape[0])])


class MMTM(nn.Module):
    def __init__(self, dim_of, dim_dy, ratio):
        super().__init__()
        dim = dim_of + dim_dy
        dim_out = int(2 * dim / ratio)
        self.fc_squeeze = nn.Linear(dim, dim_out)

        self.fc_of = nn.Linear(dim_out, dim_of)
        self.fc_dy = nn.Linear(dim_out, dim_dy)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, of, dy):
        squeeze_array = []
        dy = dy.squeeze(dim=0)
        for tensor in [of, dy]:
            tview = tensor.view(tensor.shape[:2] + (-1,))
            squeeze_array.append(torch.mean(tview, dim=-1))
        squeeze = torch.cat(squeeze_array, 1)

        excitation = self.fc_squeeze(squeeze)
        excitation = self.relu(excitation)

        of_out = self.fc_of(excitation)
        dy_out = self.fc_dy(excitation)

        of_out = self.sigmoid(of_out)
        dy_out = self.sigmoid(dy_out)

        dim_diff = len(of.shape) - len(of_out.shape)
        of_out = of_out.view(of_out.shape + (1,) * dim_diff)

        dim_diff = len(dy.shape) - len(dy_out.shape)
        dy_out = dy_out.view(dy_out.shape + (1,) * dim_diff)

        return of * of_out, dy * dy_out


class AxialTransformer_by_entity(nn.Module):
    def __init__(self, emb_size=768, dropout=0.1, num_layers=2, dim_index=-1, heads=12, num_dimensions=1, ):
        super().__init__()
        self.num_layers = num_layers
        self.dim_index = dim_index
        self.heads = heads
        self.emb_size = emb_size
        self.dropout = dropout
        self.num_dimensions = num_dimensions
        self.axial_attns = nn.ModuleList(
            [AxialAttention(dim=self.emb_size, dim_index=dim_index, heads=heads, num_dimensions=num_dimensions, ) for i
             in range(num_layers)])
        self.ffns = nn.ModuleList([nn.Linear(self.emb_size, self.emb_size) for i in range(num_layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(self.emb_size) for i in range(num_layers)])
        self.attn_dropouts = nn.ModuleList([nn.Dropout(dropout) for i in range(num_layers)])
        self.ffn_dropouts = nn.ModuleList([nn.Dropout(dropout) for i in range(num_layers)])

    def forward(self, x):
        x = x.unsqueeze(dim=0)
        for idx in range(self.num_layers):
            x = x + self.attn_dropouts[idx](self.axial_attns[idx](x))
            x = self.ffns[idx](x)
            x = self.ffn_dropouts[idx](x)
            x = self.lns[idx](x)
        return x


class AxialEntityTransformer(nn.Module):
    def __init__(self, emb_size=768, dropout=0.1, num_layers=2, dim_index=-1, heads=8, num_dimensions=2, ):
        super().__init__()
        self.num_layers = num_layers
        self.dim_index = dim_index
        self.heads = heads
        self.emb_size = emb_size
        self.dropout = dropout
        self.num_dimensions = num_dimensions
        self.axial_img_transformer = AxialImageTransformer()
        self.axial_attns = nn.ModuleList(
            [AxialAttention(dim=self.emb_size, dim_index=dim_index, heads=heads, num_dimensions=num_dimensions, ) for i
             in range(num_layers)])
        self.ffns = nn.ModuleList([nn.Linear(self.emb_size, self.emb_size) for i in range(num_layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(self.emb_size) for i in range(num_layers)])
        self.attn_dropouts = nn.ModuleList([nn.Dropout(dropout) for i in range(num_layers)])
        self.ffn_dropouts = nn.ModuleList([nn.Dropout(dropout) for i in range(num_layers)])

    def forward(self, x):
        for idx in range(self.num_layers):
            x = x + self.attn_dropouts[idx](self.axial_attns[idx](x))
            x = self.ffns[idx](x)
            x = self.ffn_dropouts[idx](x)
            x = self.lns[idx](x)
        return x


class FusionModule(nn.Module):
    def __init__(self, config, dim_index=-1, num_dimensions=1):
        super().__init__()
        self.num_layers = config.num_attention
        self.dim_index = dim_index
        self.num_dimensions = num_dimensions

        self.axial_attns = nn.ModuleList(
            [AxialAttention(dim=config.hidden_size, dim_index=dim_index, heads=config.num_attention_heads,
                            num_dimensions=num_dimensions, ) for i
             in range(config.num_attention)])
        self.axial_ffns = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.hidden_size) for i in range(config.num_attention)])

        self.hts2Context = nn.ModuleList([Attention(config=config) for i in range(config.num_attention)])
        self.hts2Context_ffns = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.hidden_size) for i in range(config.num_attention)])

        self.lns = nn.ModuleList([nn.LayerNorm(config.hidden_size) for i in range(config.num_attention)])
        self.attn_dropouts = nn.ModuleList(
            [nn.Dropout(config.dropout) for i in range(config.num_attention)])
        self.ffn_dropouts = nn.ModuleList([nn.Dropout(config.dropout) for i in range(config.num_attention)])
        self.mmtm = MMTM(config.hidden_size, config.hidden_size, ratio=config.ratio)

    def forward(self, x, q, k, v):
        for idx in range(self.num_layers):
            x = x.unsqueeze(dim=0)
            x = x + self.attn_dropouts[idx](self.axial_attns[idx](x))
            x = self.axial_ffns[idx](x)
            x = self.ffn_dropouts[idx](x)
            x = self.lns[idx](x)

            q = q + self.attn_dropouts[idx](self.hts2Context[idx](q, k, v))
            q = self.hts2Context_ffns[idx](q)
            q = self.ffn_dropouts[idx](q)
            q = self.lns[idx](q)

            q, x = self.mmtm(q, x)
        return q, x


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(1, 0, 2)

    def forward(self, q, k, v):
        mixed_query_layer = self.query(q)
        mixed_key_layer = self.key(k)
        mixed_value_layer = self.value(v)
        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_probs = nn.Softmax(dim=1)(attention_scores)
        result_layer = torch.matmul(attention_probs, value_layer)
        result_layer = result_layer.permute(1, 0, 2).contiguous()
        new_result_layer_shape = result_layer.size()[:-2] + (self.all_head_size,)
        result_layer = result_layer.view(*new_result_layer_shape)
        return result_layer


class Hts2Context(nn.Module):
    def __init__(self, config, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.config = config
        self.hts2Context = nn.ModuleList([Attention(config=config) for i in range(num_layers)])
        self.ffns = nn.ModuleList(
            [nn.Linear(self.config.hidden_size, self.config.hidden_size) for i in range(num_layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(self.config.hidden_size) for i in range(num_layers)])
        self.attn_dropouts = nn.ModuleList([nn.Dropout(config.dropout) for i in range(num_layers)])
        self.ffn_dropouts = nn.ModuleList([nn.Dropout(config.dropout) for i in range(num_layers)])

    def forward(self, q, k, v):
        for idx in range(self.num_layers):
            q = q + self.attn_dropouts[idx](self.hts2Context[idx](q, k, v))
            q = self.ffns[idx](q)
            q = self.ffn_dropouts[idx](q)
            q = self.lns[idx](q)
        return q


class DocREModel_KD(nn.Module):
    def __init__(self, args, config, model, emb_size=1024, block_size=64, num_labels=-1, teacher_model=None):
        super().__init__()
        self.config = config
        self.model = model
        self.hidden_size = config.hidden_size
        self.emb_size = emb_size
        self.block_size = block_size
        self.loss_fnt = AFLoss(gamma_pos=args.gamma_pos, gamma_neg=args.gamma_neg, )
        if teacher_model is not None:
            self.teacher_model = teacher_model
            self.teacher_model.requires_grad = False
            self.teacher_model.eval()
        else:
            self.teacher_model = None
        self.head_extractor = nn.Linear(2 * config.hidden_size, emb_size)

        self.tail_extractor = nn.Linear(2 * config.hidden_size, emb_size)

        self.entity_criterion = nn.CrossEntropyLoss()
        self.bin_criterion = nn.CrossEntropyLoss()
        self.bilinear = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(emb_size * block_size, config.hidden_size),
            nn.ReLU()
        )
        self.feature = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size * 2, config.hidden_size),
            nn.ReLU()
        )

        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.fusion = FusionModule(config)

        self.mse_criterion = nn.MSELoss()
        self.axial_transformer = AxialTransformer_by_entity(emb_size=config.hidden_size, dropout=0.0, num_layers=6,
                                                            heads=8)
        self.emb_size = emb_size
        self.threshold = nn.Threshold(0, 0)
        self.block_size = block_size
        self.num_labels = num_labels


        self.use_diff = getattr(args, 'use_diff', False)
        self.diff_weight = getattr(args, 'diff_weight', 1.0)
        self.aux_weight = getattr(args, 'aux_weight', 1.0)
        self.diff_readout = getattr(args, 'diff_readout', 'cond')
        self.diff_nsamples = getattr(args, 'diff_nsamples', 1)


        self.diff_noprocess = getattr(args, 'diff_noprocess', False)


        self.diff_hmc = getattr(args, 'diff_hmc', False)
        self.diff_hmc_weight = getattr(args, 'diff_hmc_weight', 0.5)
        self.total_labels = config.num_labels
        if self.use_diff:
            self.R = self.total_labels - 1
            self.decoder = MultiRelDecoder(d_cond=config.hidden_size, num_rel=self.R,
                                           d_model=getattr(args, 'diff_dmodel', 256),
                                           n_layers=getattr(args, 'diff_nlayers', 3),
                                           num_steps=getattr(args, 'diff_steps', 50),
                                           no_joint=getattr(args, 'diff_nojoint', False),
                                           mlp_head=getattr(args, 'diff_mlp', False),
                                           mlp_hidden=getattr(args, 'diff_mlp_hidden', 1536),
                                           hmc=self.diff_hmc, n_parents=(N_PARENTS if self.diff_hmc else 0))
            self.register_buffer('diff_pos_weight', torch.ones(self.R))
            if self.diff_hmc:
                assert len(CHILD_OF) == self.R, "CHILD_OF len %d != R %d" % (len(CHILD_OF), self.R)
                self.hmc_n_parents = N_PARENTS
                self.register_buffer('hmc_child_of', torch.tensor(CHILD_OF, dtype=torch.long))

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

    def _hmc_loss(self, leaf_logits, parent_logits, y0):

        eps = 1e-6
        hL = torch.sigmoid(leaf_logits.float())
        hP = torch.sigmoid(parent_logits.float())
        P, A = hL.size(0), self.hmc_n_parents
        idx = self.hmc_child_of.view(1, -1).expand(P, -1)
        def pmax(vals):
            return torch.zeros(P, A, device=hL.device, dtype=hL.dtype).scatter_reduce(
                1, idx, vals, reduce='amax', include_self=True)
        yP = pmax(y0)
        MCM = torch.maximum(hP, pmax(hL))
        MCMy = torch.maximum(hP * yP, pmax(hL * y0))
        Lpos = -yP * torch.log(MCMy.clamp_min(eps))
        Lneg = -(1.0 - yP) * torch.log((1.0 - MCM).clamp_min(eps))
        return (Lpos + Lneg).mean()

    def encode(self, input_ids, attention_mask):
        config = self.config
        if config.transformer_type == "bert":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id]
        elif config.transformer_type == "roberta":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id, config.sep_token_id]
        elif config.transformer_type == "xml":
            start_tokens = [config.cls_token_id]
            end_tokens = [config.sep_token_id]
        sequence_output, attention = process_long_input(self.model, input_ids, attention_mask, start_tokens, end_tokens)
        return sequence_output, attention

    def get_hrt(self, sequence_output, attention, entity_pos, hts):
        offset = 1 if self.config.transformer_type in ["bert", "roberta"] else 0
        n, h, _, c = attention.size()
        hss, tss, rss = [], [], []
        for i in range(len(entity_pos)):
            entity_embs, entity_atts = [], []
            for e in entity_pos[i]:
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

            entity_embs = torch.stack(entity_embs, dim=0)
            entity_atts = torch.stack(entity_atts, dim=0)

            ht_i = torch.LongTensor(hts[i]).to(sequence_output.device)
            hs = torch.index_select(entity_embs, 0, ht_i[:, 0])
            ts = torch.index_select(entity_embs, 0, ht_i[:, 1])

            h_att = torch.index_select(entity_atts, 0, ht_i[:, 0])
            t_att = torch.index_select(entity_atts, 0, ht_i[:, 1])
            ht_att = (h_att * t_att).mean(1)
            ht_att = ht_att / (ht_att.sum(1, keepdim=True) + 1e-5)
            rs = contract("ld,rl->rd", sequence_output[i], ht_att)
            hss.append(hs)
            tss.append(ts)
            rss.append(rs)
        hss = torch.cat(hss, dim=0)
        tss = torch.cat(tss, dim=0)
        rss = torch.cat(rss, dim=0)
        return hss, rss, tss

    def forward(self,
                input_ids=None,
                attention_mask=None,
                labels=None,
                entity_pos=None,
                hts=None,
                mention_pos=None,
                mention_hts=None,
                padded_mention=None,
                padded_mention_mask=None,
                sentid_mask=None,
                return_logits=None,
                teacher_logits=None,
                entity_types=None,
                segment_spans=None,
                negative_mask=None,
                label_loader=None,
                instance_mask=None,
                return_diff_probs=None,
                ):

        sequence_output, attention = self.encode(input_ids, attention_mask)
        bs, seq_len, h_size = sequence_output.size()
        bs, num_heads, seq_len, seq_len = attention.size()
        ctx_window = 300
        stride = 25
        device = sequence_output.device.index

        ne = 64
        nes = [len(x) for x in entity_pos]
        hs, rs, ts = self.get_hrt(sequence_output, attention, entity_pos, hts)
        hs = torch.tanh(self.head_extractor(torch.cat([hs, rs], dim=1)))
        ts = torch.tanh(self.tail_extractor(torch.cat([ts, rs], dim=1)))

        b1 = hs.view(-1, self.emb_size // self.block_size, self.block_size)
        b2 = ts.view(-1, self.emb_size // self.block_size, self.block_size)

        bl = (b1.unsqueeze(3) * b2.unsqueeze(2)).view(-1, self.emb_size * self.block_size)

        logits = self.bilinear(bl)
        ht2contexts = []
        axial_features = []
        begin_id = 0
        for i in range(sequence_output.shape[0]):
            ht_pairs_len = len(hts[i]) + begin_id
            fusion = self.fusion(logits[begin_id:ht_pairs_len, ], logits[begin_id:ht_pairs_len, ], sequence_output[i],
                                 sequence_output[i])
            ht2contexts.append(fusion[0])
            axial_features.append(fusion[1])
            begin_id = ht_pairs_len

        ht2context = torch.cat(ht2contexts, dim=0)
        axial_feature = torch.cat(axial_features, dim=0)
        p = nn.Softmax(dim=1)(torch.cat([ht2context.unsqueeze(1), axial_feature.unsqueeze(1)], dim=1))
        feature = self.feature(
            torch.cat([ht2context * p[:, 0, :] + ht2context, axial_feature * p[:, 1, :] + axial_feature],
                      dim=-1)) + logits
        logits_classifier = self.classifier(feature)


        diff_cond_p, diff_counts = None, [len(hts[i]) for i in range(len(hts))]
        if self.use_diff:
            diff_cond_p = self.decoder.cond_proj(feature)

        if labels is None:
            if self.use_diff:
                probs = self._diff_readout(diff_cond_p, diff_counts)
                if return_diff_probs is not None:
                    return (probs, logits_classifier)
                pred = self.loss_fnt.get_label(self._probs_to_atlogits(probs), num_labels=self.num_labels)
            else:
                pred = self.loss_fnt.get_label(logits_classifier, num_labels=self.num_labels)
            output = (pred, logits_classifier)
        if labels is not None:
            labels = [torch.tensor(label) for label in labels]
            labels = torch.cat(labels, dim=0).to(device)
            loss_classifier = self.loss_fnt(logits_classifier.view(-1, self.config.num_labels).float(), labels.float())
            output = loss_classifier * self.aux_weight
            if self.use_diff:
                y0 = labels[:, 1:].float()
                T = self.decoder.num_steps
                if self.diff_noprocess:
                    t_pair = torch.full((y0.shape[0],), T, dtype=torch.long, device=labels.device)
                    yt = torch.zeros_like(y0)
                else:
                    t_doc = torch.randint(1, T + 1, (len(diff_counts),), device=labels.device)
                    t_pair = torch.repeat_interleave(t_doc, torch.tensor(diff_counts, device=labels.device))
                    yt = self.decoder.q_sample(y0, t_pair)
                if self.diff_hmc:
                    logits0, parent_logits = self.decoder.denoise_logits_hmc(yt, diff_cond_p, t_pair, diff_counts)
                else:
                    logits0 = self.decoder.denoise_logits(yt, diff_cond_p, t_pair, diff_counts)
                diff_loss = F.binary_cross_entropy_with_logits(
                    logits0.float(), y0, pos_weight=self.diff_pos_weight.to(labels.device))
                output = output + self.diff_weight * diff_loss
                if self.diff_hmc:
                    output = output + self.diff_hmc_weight * self._hmc_loss(logits0, parent_logits, y0)
            if teacher_logits is not None:
                teacher_logits = torch.cat(teacher_logits, dim=0).to(logits_classifier)
                mse_loss = self.mse_criterion(logits_classifier, teacher_logits)
                output = output + 1.0 * mse_loss
        return output
