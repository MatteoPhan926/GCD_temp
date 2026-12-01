"""Build a small deterministic CIFAR-10 CLIP feature cache, no novel text names."""
from pathlib import Path
import json,time,hashlib
import numpy as np
import torch
import open_clip
from torchvision.datasets import CIFAR10
from PIL import ImageOps
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache';CACHE.mkdir(exist_ok=True)
torch.set_num_threads(4)
t=time.time()
model,_,preprocess=open_clip.create_model_and_transforms('ViT-B-32',pretrained='openai',force_quick_gelu=True,cache_dir=str(CACHE/'weights'))
model.eval()
print('loaded CLIP',time.time()-t,flush=True)
# Store only text transformer components, no vision or large vocabulary matrix.
state={k:v.cpu() for k,v in model.state_dict().items() if k.startswith(('transformer.','positional_embedding','ln_final.','text_projection'))}
state['sot']=model.token_embedding.weight[49406].detach().cpu()
state['eot']=model.token_embedding.weight[49407].detach().cpu()
torch.save(state,CACHE/'text_state.pt')
oldnames=['airplane','automobile','bird','cat','deer']
with torch.no_grad():anchors=model.encode_text(open_clip.tokenize(['a photo of a '+s for s in oldnames]),normalize=True).cpu()
data=CIFAR10(root=str(CACHE/'data'),train=True,download=True);y=np.array(data.targets)
rng=np.random.default_rng(20261201);li=[];ui=[]
for c in range(10):
 ids=rng.permutation(np.flatnonzero(y==c));
 if c<5:li.extend(ids[:10].tolist());ui.extend(ids[10:30].tolist())
 else:ui.extend(ids[:20].tolist())
ids=li+ui
(ROOT/'results/rq2_data_protocol.json').write_text(json.dumps({'dataset':'CIFAR10 train','selection_seed':20261201,'old_classes':list(range(5)),'L_indices':li,'U_indices':ui,'L_count':50,'U_count':200,'views':['CLIP evaluation transform','horizontal flip then CLIP evaluation transform'],'model':'ViT-B-32/openai','novel_class_names_used':False},indent=2))
views=[]
for flip in [False,True]:
 chunks=[]
 for start in range(0,len(ids),20):
  imgs=[data[i][0] for i in ids[start:start+20]]
  if flip:imgs=[ImageOps.mirror(im) for im in imgs]
  batch=torch.stack([preprocess(im) for im in imgs])
  with torch.no_grad():chunks.append(model.encode_image(batch).float().cpu())
  print('cache',flip,start,'seconds',round(time.time()-t),flush=True)
 views.append(torch.cat(chunks))
z=torch.stack(views,1)
torch.save({'features':z,'labels':torch.tensor(y[ids]),'is_labelled':torch.arange(len(ids))<50,'old_text':anchors},CACHE/'cifar10_features.pt')
(ROOT/'results/rq2_cache_manifest.json').write_text(json.dumps({'seconds':time.time()-t,'feature_shape':list(z.shape),'features_sha256':hashlib.sha256((CACHE/'cifar10_features.pt').read_bytes()).hexdigest(),'text_state_sha256':hashlib.sha256((CACHE/'text_state.pt').read_bytes()).hexdigest(),'open_clip':open_clip.__version__},indent=2))
print('DONE',time.time()-t,flush=True)
