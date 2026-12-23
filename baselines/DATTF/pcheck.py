import torch
from diff_decoder import MultiRelDecoder
def nparams(m): return sum(p.numel() for p in m.parameters())
R=96; dc=1024
tf = MultiRelDecoder(d_cond=dc,num_rel=R,d_model=256,n_layers=3,num_steps=100,no_joint=True)
ml = MultiRelDecoder(d_cond=dc,num_rel=R,d_model=256,n_layers=3,num_steps=100,mlp_head=True,mlp_hidden=1536)

def core(m):
    if m.mlp_head: return sum(p.numel() for p in m.mlp_blocks.parameters())
    return sum(p.numel() for p in m.encoder.parameters())
print("transformer total=%d core=%d" % (nparams(tf), core(tf)))
print("mlp        total=%d core=%d" % (nparams(ml), core(ml)))
print("core ratio mlp/tf = %.3f" % (core(ml)/core(tf)))

counts=[5,3]; P=8; cp=torch.randn(P,256); yt=(torch.rand(P,R)<0.1).float(); t=torch.randint(0,100,(P,))
o=ml.denoise_logits(yt,cp,t,counts); print("mlp fwd", tuple(o.shape), "finite", torch.isfinite(o).all().item())
