import torch
from diff_decoder import MultiRelDecoder
torch.manual_seed(0)
R=96; d_cond=1024
for nj in (False, True):
    dec=MultiRelDecoder(d_cond=d_cond,num_rel=R,d_model=256,n_layers=3,num_steps=100,no_joint=nj)
    counts=[5,3,1]; P=sum(counts)
    cond=torch.randn(P,256)

    cond_p=torch.randn(P,256)
    yt=(torch.rand(P,R)<0.1).float()
    t=torch.randint(0,100,(P,))
    out=dec.denoise_logits(yt,cond_p,t,counts)
    print(f"no_joint={nj} out={tuple(out.shape)} finite={torch.isfinite(out).all().item()}")
