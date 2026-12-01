"""Checks that prevent plausible but invalid GCD result reporting."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from rq1 import metrics,sinkhorn
ROOT=Path(__file__).resolve().parents[1]
# A permutation of IDs must never change clustering accuracy.
y=np.repeat(np.arange(10),4);p=np.roll(np.arange(10),3)[y]
a=metrics(y,p,np.arange(5));assert all(abs(v-100)<1e-10 for v in a.values())
# A mixed cluster cannot be counted as correct under independent old/new maps.
y=np.array([0,0,1,1]);p=np.zeros(4,dtype=int);m=metrics(y,p,[0]);assert m['All']==50 and m['Old']+m['New']==100
# Check both soft marginals; hard argmax need not obey the marginal.
scores=np.random.default_rng(0).normal(size=(30,3));prior=np.array([.6,.3,.1]);q=sinkhorn(scores,prior)
assert np.max(np.abs(q.sum(1)-1))<1e-5 and np.max(abs(q.mean(0)-prior))<1e-8
splits=json.loads((ROOT/'results/rq1_splits.json').read_text())
assert len(splits)==40
for s in splits:
 assert len(s['labelled_indices'])==100 and len(s['unlabelled_indices'])==400
 assert not set(s['labelled_indices'])&set(s['unlabelled_indices'])
 assert len(set(s['unlabelled_indices']))==400
 assert sum(s['counts'][:5])==200 and sum(s['counts'][5:])==200
runs=pd.read_csv(ROOT/'results/rq1_runs.csv');assert len(runs)==160
for r in json.loads((ROOT/'results/rq1_predictions.json').read_text()):
 row=runs[(runs.seed==r['seed'])&(runs.rho==r['rho'])&(runs.method==r['method'])].iloc[0]
 met=metrics(np.array(r['truth']),np.array(r['pred']),range(5))
 for k,v in met.items():assert abs(row[k]-v)<1e-8
 if r['method']=='hard_uniform':assert np.array_equal(np.bincount(r['pred'],minlength=10),np.full(10,40))
assert np.max(abs(runs.All-(runs.Old+runs.New)/2))<1e-8
assert runs.soft_marginal_error.dropna().max()<1e-8
path=ROOT/'results/rq2_runs.csv'
if path.exists():
 import torch
 d=pd.read_csv(path);assert len(d)==9
 cache=torch.load(ROOT/'cache/cifar10_features.pt',weights_only=True);truth=cache['labels'][~cache['is_labelled']].numpy()
 for seed in [0,1,2]:
  sub=d[d.seed==seed].set_index('method')
  for field in ['s1_trainable','text_frozen_params','s2_trainable']:
   assert sub.loc['random_text',field]==sub.loc['pretrained_text',field]
  for method in ['visual_only','random_text','pretrained_text']:
   pred=np.load(ROOT/f'results/rq2_predictions_{seed}_{method}.npy');met=metrics(truth,pred,range(5))
   for k,v in met.items():assert abs(sub.loc[method,k]-v)<1e-8
 assert np.max(abs(d.All-(d.Old+d.New)/2))<1e-8
 assert np.max(abs(d.All-d.Macro))<1e-8
print('PASS: permutation invariance, global matching, soft marginals, disjoint splits, quotas, prediction/CSV consistency, paired parameter budgets.')
