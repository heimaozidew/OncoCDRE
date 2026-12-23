import torch, torch.nn.functional as F
from diff_decoder import MultiRelDecoder
from rel_taxonomy import CHILD_OF, N_PARENTS

torch.manual_seed(0)
R, A = 96, N_PARENTS
d_cond, d_model = 128, 64

counts = [7, 5]; P = sum(counts)
dec = MultiRelDecoder(d_cond=d_cond, num_rel=R, d_model=d_model, n_layers=2,
                      num_steps=50, hmc=True, n_parents=A)
cond = torch.randn(P, d_cond)
cond_p = dec.cond_proj(cond)
t_pair = torch.randint(1, 51, (P,))
y0 = (torch.rand(P, R) < 0.03).float()
yt = dec.q_sample(y0, t_pair)


leaf_a = dec.denoise_logits(yt, cond_p, t_pair, counts)
leaf_b, par_b = dec.denoise_logits_hmc(yt, cond_p, t_pair, counts)
print("leaf identical:", torch.allclose(leaf_a, leaf_b, atol=0, rtol=0), "| parent shape", tuple(par_b.shape))


child_of = torch.tensor(CHILD_OF, dtype=torch.long)
eps=1e-6
def hmc_loss(leaf_logits, parent_logits, y0):
    hL = torch.sigmoid(leaf_logits.float()); hP = torch.sigmoid(parent_logits.float())
    Pn = hL.size(0); idx = child_of.view(1,-1).expand(Pn,-1)
    def pmax(v): return torch.zeros(Pn,A,dtype=hL.dtype).scatter_reduce(1,idx,v,reduce='amax',include_self=True)
    yP = pmax(y0); MCM = torch.maximum(hP, pmax(hL)); MCMy = torch.maximum(hP*yP, pmax(hL*y0))
    Lpos = -yP*torch.log(MCMy.clamp_min(eps)); Lneg = -(1-yP)*torch.log((1-MCM).clamp_min(eps))
    return (Lpos+Lneg).mean(), yP, MCM, MCMy

L, yP, MCM, MCMy = hmc_loss(leaf_b, par_b, y0)
print("hmc_loss finite:", torch.isfinite(L).item(), "value %.4f"%L.item())

hL = torch.sigmoid(leaf_b); ok=True
for p in range(P):
    for a in range(A):
        cm = hL[p, child_of==a].max().item()
        if MCM[p,a].item() < cm - 1e-5: ok=False
print("coherence MCM>=maxchild:", ok)

orgt = torch.zeros(P,A)
for a in range(A): orgt[:,a] = y0[:, child_of==a].max(1).values
print("yP==OR(children):", torch.equal(yP, orgt))


tot = leaf_b.sum()*0 + L
tot.backward()
print("grad out_parent:", dec.out_parent.weight.grad.abs().sum().item()>0,
      "| grad out:", dec.out.weight.grad.abs().sum().item()>0,
      "| grad encoder:", any(p.grad is not None and p.grad.abs().sum()>0 for p in dec.encoder.parameters()))
print("SMOKE OK")
