"""Actual CLIP text-path pilot on cached CIFAR10. NOT full GET reproduction.
Only old class names are provided. Random and pretrained paths have identical
architecture, frozen status, stage-1 learnable parameters and optimizer budget.
Stage 2 adapts frozen visual features instead of fine-tuning the image backbone.
"""
from pathlib import Path
import argparse, json,time,copy,platform
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from open_clip.transformer import Transformer,LayerNorm,QuickGELU
from rq1 import metrics
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(4)

class TextPath(nn.Module):
    def __init__(self,state,randomize=False,seed=0):
        super().__init__();torch.manual_seed(seed)
        self.transformer=Transformer(512,12,8,act_layer=QuickGELU)
        self.positional_embedding=nn.Parameter(torch.empty(77,512))
        self.ln_final=LayerNorm(512)
        self.text_projection=nn.Parameter(torch.empty(512,512))
        self.sot=nn.Parameter(torch.empty(512));self.eot=nn.Parameter(torch.empty(512))
        self.load_state_dict(state,strict=True)
        if randomize:
            nn.init.normal_(self.positional_embedding,std=.01)
            nn.init.normal_(self.sot,std=.02);nn.init.normal_(self.eot,std=.02)
            nn.init.normal_(self.text_projection,std=512**-.5)
            for b in self.transformer.resblocks:
                nn.init.normal_(b.attn.in_proj_weight,std=512**-.5)
                nn.init.normal_(b.attn.out_proj.weight,std=512**-.5*(2*12)**-.5)
                nn.init.normal_(b.mlp.c_fc.weight,std=(2*512)**-.5)
                nn.init.normal_(b.mlp.c_proj.weight,std=512**-.5*(2*12)**-.5)
                for name,p in b.named_parameters():
                    if name.endswith('bias'):nn.init.zeros_(p)
                    elif name.endswith('weight') and p.ndim==1:nn.init.ones_(p)
            nn.init.ones_(self.ln_final.weight);nn.init.zeros_(self.ln_final.bias)
        for p in self.parameters():p.requires_grad_(False)
        self.eval()
    def forward(self,words):
        n=len(words);x=torch.cat([self.sot.expand(n,1,-1),words,self.eot.expand(n,1,-1)],1)
        x=x+self.positional_embedding[:x.shape[1]]
        mask=torch.full((x.shape[1],x.shape[1]),float('-inf')).triu_(1)
        x=self.transformer(x,attn_mask=mask)
        return F.normalize(self.ln_final(x[:,-1])@self.text_projection,dim=-1)

def stage1(z,y,mask,anchors,state,mode,seed,epochs):
    path=TextPath(state,mode=='random_text',seed+937)
    torch.manual_seed(seed);mapper=nn.Linear(512,7*512)
    opt=torch.optim.SGD(mapper.parameters(),lr=.05,momentum=.9,weight_decay=1e-4)
    rng=torch.Generator().manual_seed(seed);losses=[];t=time.time()
    for ep in range(epochs):
        perm=torch.randperm(len(z),generator=rng);total=0
        for ids in perm.split(50):
            v=z[ids].reshape(-1,512);yy=y[ids].repeat_interleave(2);mm=mask[ids].repeat_interleave(2)
            out=path(mapper(v).reshape(-1,7,512));v=F.normalize(v,dim=-1)
            logits=20*v@out.T;target=torch.arange(len(v))
            loss=F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target)
            if mm.any():loss=loss+F.cross_entropy(20*out[mm]@anchors.T,yy[mm])+((out[mm]-anchors[yy[mm]])**2).sum(1).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(mapper.parameters(),1.);opt.step();total+=float(loss.detach())
        losses.append(total/5)
        print('s1',mode,seed,ep,round(losses[-1],4),round(time.time()-t,1),flush=True)
    with torch.no_grad():
        out=torch.cat([path(mapper(v).reshape(-1,7,512)) for v in z.reshape(-1,512).split(100)]).reshape(len(z),2,512)
    return out,dict(s1_loss_first=losses[0],s1_loss_last=losses[-1],s1_seconds=time.time()-t,s1_trainable=sum(p.numel() for p in mapper.parameters()),text_frozen_params=sum(p.numel() for p in path.parameters()))

class Learner(nn.Module):
    def __init__(self,dual):
        super().__init__();self.v=nn.Linear(512,512);nn.init.eye_(self.v.weight);nn.init.zeros_(self.v.bias)
        self.head=nn.Linear(512,10,bias=False)
        self.proj=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Linear(128,64))
        if dual:self.t=nn.Linear(512,512);nn.init.eye_(self.t.weight);nn.init.zeros_(self.t.bias)
    def branch(self,x,kind):
        z=F.normalize(getattr(self,kind)(x),dim=-1)
        return z,F.normalize(self.proj(z),dim=-1),F.linear(z,F.normalize(self.head.weight,dim=-1))

def contrast(h,labels=None):
    n=len(h);sim=h@h.T/.2;eye=torch.eye(n,dtype=torch.bool)
    sim=sim.masked_fill(eye,-1e9)
    if labels is None:
        return F.cross_entropy(sim,torch.arange(n)^1)
    positive=(labels[:,None]==labels[None])&~eye
    logp=F.log_softmax(sim,dim=1)
    return -(logp*positive).sum(1).div(positive.sum(1).clamp(min=1)).mean()

def branch_loss(h,logits,y,mask):
    rep=.65*contrast(h)+.35*contrast(h[mask],y[mask])
    pair=logits.detach().reshape(-1,2,10).flip(1).reshape(-1,10)
    dist=-(F.softmax(pair/.07,dim=1)*F.log_softmax(logits/.1,dim=1)).sum(1).mean()
    return rep+.65*dist+.35*F.cross_entropy(logits[mask]/.1,y[mask])

def stage2(z,t,y,mask,seed,epochs,cico_weight=.2):
    torch.manual_seed(seed+421);model=Learner(t is not None)
    opt=torch.optim.SGD(model.parameters(),lr=.05,momentum=.9,weight_decay=1e-4)
    yy=y.repeat_interleave(2);mm=mask.repeat_interleave(2);v=F.normalize(z.reshape(-1,512),dim=-1)
    tt=t.reshape(-1,512) if t is not None else None
    tm=time.time();history=[]
    for ep in range(epochs):
        zv,hv,pv=model.branch(v,'v');loss=branch_loss(hv,pv,yy,mm)
        probs=[F.softmax(pv/.1,dim=-1)]
        if tt is not None:
            zt,ht,pt=model.branch(tt,'t');loss=loss+branch_loss(ht,pt,yy,mm)
            probs.append(F.softmax(pt/.1,dim=-1))
            av=F.normalize(torch.stack([zv[mm&(yy==c)].mean(0) for c in range(5)]).detach(),dim=-1)
            at=F.normalize(torch.stack([zt[mm&(yy==c)].mean(0) for c in range(5)]).detach(),dim=-1)
            rv=F.log_softmax(zv@av.T/.4,dim=-1);rt=F.log_softmax(zt@at.T/.4,dim=-1)
            cico=.5*(F.kl_div(rv,rt.exp().detach(),reduction='batchmean')+F.kl_div(rt,rv.exp().detach(),reduction='batchmean'))
            loss=loss+cico_weight*cico
        meanp=torch.cat(probs).mean(0);loss=loss+(meanp*meanp.clamp(min=1e-8).log()).sum()
        opt.zero_grad();loss.backward();opt.step()
        history.append(float(loss.detach()))
    with torch.no_grad():
        _,_,logits=model.branch(F.normalize(z[:,0],dim=-1),'v');pred=logits[~mask].argmax(1).numpy()
    result=metrics(y[~mask].numpy(),pred,np.arange(5))
    result.update(s2_seconds=time.time()-tm,s2_trainable=sum(p.numel() for p in model.parameters()),s2_loss_first=history[0],s2_loss_last=history[-1])
    return result,pred

def run(args):
    cache=torch.load(ROOT/'cache/cifar10_features.pt',weights_only=True)
    z,y,mask,anchors=[cache[k] for k in ['features','labels','is_labelled','old_text']]
    state=torch.load(ROOT/'cache/text_state.pt',weights_only=True)
    protocol={'seeds':args.seeds,'s1_epochs':args.s1_epochs,'s2_epochs':args.s2_epochs,'methods':['visual_only','random_text','pretrained_text'],'text_arch':'12-layer width512 heads8, 7 pseudo-tokens + SOT/EOT','s1_lr':.05,'s1_batch_images':50,'s2_lr':.05,'s2_batch_images':250,'label_weight':.35,'entropy_weight':1.,'cico_weight':.2,'checkpoint':'last epoch fixed in advance','status':'CPU frozen-visual-adapter pilot, NOT official GET','fixed_old_text_teacher_in_all_dual_controls':True,'data_split_shared_across_seeds':True}
    (ROOT/'results/rq2_protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[]
    for seed in args.seeds:
        for mode in protocol['methods']:
            if mode=='visual_only':t=None;extra={}
            else:t,extra=stage1(z,y,mask,anchors,state,mode,seed,args.s1_epochs)
            result,pred=stage2(z,t,y,mask,seed,args.s2_epochs)
            row=dict(seed=seed,method=mode,**result,**extra);rows.append(row)
            np.save(ROOT/f'results/rq2_predictions_{seed}_{mode}.npy',pred)
            pd.DataFrame(rows).to_csv(ROOT/'results/rq2_runs.csv',index=False)
            print('RESULT',json.dumps(row),flush=True)
    (ROOT/'results/rq2_environment.json').write_text(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'threads':torch.get_num_threads(),'cuda':torch.cuda.is_available()},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--s1-epochs',type=int,default=10);p.add_argument('--s2-epochs',type=int,default=100);run(p.parse_args())
