"""CPU mechanism pilot; not a reimplementation of GCD/UNO/GET training."""
from pathlib import Path
import json, hashlib, time, platform
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def metrics(y,p,old):
    k=max(int(y.max()),int(p.max()))+1
    w=np.zeros((k,k),dtype=int);np.add.at(w,(p,y),1)
    a,b=linear_sum_assignment(-w);mapped=np.arange(k);mapped[a]=b
    ok=mapped[p]==y;mask=np.isin(y,old)
    return dict(All=100*ok.mean(),Old=100*ok[mask].mean(),New=100*ok[~mask].mean(),Macro=100*np.mean([ok[y==c].mean() for c in np.unique(y)]))

def quotas(n,rho,k=5):
    p=rho**(-np.arange(k)/(k-1));raw=n*p/p.sum();q=np.floor(raw).astype(int)
    q[np.argsort(-(raw-q))[:n-q.sum()]]+=1
    return q

def init_centers(xl,yl,xu,k,seed):
    rng=np.random.default_rng(seed);c=[xl[yl==j].mean(0) for j in np.unique(yl)]
    while len(c)<k:
        d=((xu[:,None]-np.array(c)[None])**2).sum(2).min(1)
        c.append(xu[rng.choice(len(xu),p=d/d.sum())])
    return np.array(c)

def cluster(xl,yl,xu,c,mode,counts=None,iters=30):
    c=c.copy();k=len(c);last=None
    for step in range(iters):
        dist=((xu[:,None]-c[None])**2).sum(2)
        if mode=='free':pred=dist.argmin(1)
        elif mode=='hard_uniform':
            slots=np.repeat(np.arange(k),len(xu)//k)
            rows,cols=linear_sum_assignment(dist[:,slots]);pred=np.empty(len(xu),int);pred[rows]=slots[cols]
        else: raise ValueError(mode)
        if last is not None and np.array_equal(pred,last):break
        last=pred.copy()
        for j in range(k):
            pts=np.concatenate([xl[yl==j],xu[pred==j]])
            if len(pts):c[j]=pts.mean(0)
    return pred,c,step+1

def sinkhorn(scores,prior,epsilon=.1,iterations=1000,tol=1e-8):
    logq=scores/epsilon
    loga=np.full(len(scores),-np.log(len(scores)));logb=np.log(prior)
    for it in range(iterations):
        logq+= (loga-logsumexp(logq,axis=1))[:,None]
        logq+= (logb-logsumexp(logq,axis=0))[None,:]
        if it%10==0:
            q=np.exp(logq)
            if max(abs(q.sum(1)-np.exp(loga)).max(),abs(q.sum(0)-prior).max())<tol:break
    return np.exp(logq)*len(scores)

def run():
    (ROOT/'results').mkdir(exist_ok=True)
    # Protocol is persisted before outcome computation.
    config={'dataset':'sklearn.load_digits','seeds':list(range(10)),'rho':[1,5,10,20], 'unlabelled_n':400,'labelled_per_old':20,'old_classes':5,'pca':16,'n_init':5,'max_iterations':30,'metrics':'one Hungarian map over all U, then subgroup slicing','note':'hard_uniform is exact capacitated clustering, not UNO soft Sinkhorn'}
    (ROOT/'results/rq1_protocol.json').write_text(json.dumps(config,indent=2))
    data=load_digits();x=data.data/16.;y=data.target;rows=[];splits=[];predictions=[];t=time.time()
    for seed in config['seeds']:
        rng=np.random.default_rng(seed);order=rng.permutation(10);old=order[:5]
        pools={c:rng.permutation(np.flatnonzero(y==c)) for c in range(10)}
        li=np.concatenate([pools[c][:20] for c in old]);yl=np.repeat(np.arange(5),20)
        for rho in config['rho']:
            counts=np.tile(quotas(200,rho),2)
            ui=np.concatenate([pools[c][20:20+n] if c in old else pools[c][:n] for c,n in zip(order,counts)])
            yu=np.repeat(np.arange(10),counts)
            assert len(ui)==400 and not set(li)&set(ui)
            z=PCA(n_components=16,svd_solver='full').fit_transform(x[np.r_[li,ui]])
            xl,xu=z[:100],z[100:]
            splits.append({'seed':seed,'rho':rho,'class_order':order.tolist(),'labelled_indices':li.tolist(),'unlabelled_indices':ui.tolist(),'counts':counts.tolist()})
            for mode in ['free','hard_uniform']:
                best=None
                for restart in range(5):
                    c=init_centers(xl,yl,xu,10,seed*100+restart)
                    p,c,niter=cluster(xl,yl,xu,c,mode)
                    inertia=((xu-c[p])**2).sum()+((xl-c[yl])**2).sum()
                    if best is None or inertia<best[0]:best=(inertia,p,niter)
                predictions.append(dict(seed=seed,rho=rho,method=mode,truth=yu.tolist(),pred=best[1].tolist()))
                met=metrics(yu,best[1],np.arange(5))
                rows.append(dict(seed=seed,rho=rho,method=mode,iterations=best[2],**met))
            # Fixed, noisy oracle class-aligned scores: isolated marginal intervention.
            noise=np.random.default_rng(seed+901).normal(0,.3,(400,10));scores=noise+np.eye(10)[yu]
            for mode,prior in [('soft_uniform',np.ones(10)/10),('soft_oracle',counts/400)]:
                q=sinkhorn(scores,prior)
                predictions.append(dict(seed=seed,rho=rho,method=mode,truth=yu.tolist(),pred=q.argmax(1).tolist()))
                met=metrics(yu,q.argmax(1),np.arange(5))
                rows.append(dict(seed=seed,rho=rho,method=mode,iterations=0,soft_marginal_error=float(abs(q.mean(0)-prior).max()),**met))
        print('RQ1 seed',seed,'seconds',round(time.time()-t,1),flush=True)
    (ROOT/'results/rq1_predictions.json').write_text(json.dumps(predictions))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'results/rq1_runs.csv',index=False)
    df.groupby(['rho','method'])[['All','Old','New','Macro']].agg(['mean','std']).to_csv(ROOT/'results/rq1_summary.csv')
    (ROOT/'results/rq1_splits.json').write_text(json.dumps(splits))
    (ROOT/'results/rq1_environment.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'seconds':time.time()-t,'dataset_sha256':hashlib.sha256(data.data.tobytes()+y.tobytes()).hexdigest()},indent=2))
    print(df.groupby(['rho','method'])[['All','New','Macro']].mean().round(2).to_string(),flush=True)

if __name__=='__main__':run()
