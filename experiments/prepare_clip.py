"""Trích xuất đặc trưng CIFAR-10 bằng CLIP, chỉ dùng tên lớp cũ."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
import torch
import open_clip
from torchvision.datasets import CIFAR10
from PIL import ImageOps
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'cache';CACHE.mkdir(exist_ok=True)
torch.set_num_threads(4)
t=time.time()
parser = argparse.ArgumentParser(description="Chuẩn bị trọng số văn bản và đặc trưng CIFAR-10.")
parser.add_argument("--weights", type=Path, help="Tệp trọng số OpenCLIP đã tải về.")
parser.add_argument("--text-only", action="store_true", help="Dùng đặc trưng ảnh đã đóng gói.")
args = parser.parse_args()
revision = "a6f597a30f7b82c51704746581f9a4e41421e878"
repository = "timm/vit_base_patch32_clip_224.openai"
weights_digest = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
weights = args.weights or CACHE / "weights" / "open_clip_model.safetensors"
if not weights.exists() and args.weights is None:
    weights.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repository}/resolve/{revision}/open_clip_model.safetensors"
    torch.hub.download_url_to_file(url, str(weights), hash_prefix=weights_digest)
with weights.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != weights_digest:
        raise ValueError("Trọng số không khớp mã kiểm tra của nghiên cứu.")
cfg = open_clip.get_pretrained_cfg("ViT-B-32", "openai")
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained=str(weights), force_quick_gelu=True,
    image_mean=cfg["mean"], image_std=cfg["std"],
    image_interpolation=cfg["interpolation"], image_resize_mode=cfg["resize_mode"],
)
model.eval()
print('loaded CLIP',time.time()-t,flush=True)
# Lưu bộ biến đổi văn bản và hai véc-tơ đánh dấu đầu, cuối chuỗi.
state={k:v.cpu() for k,v in model.state_dict().items() if k.startswith(('transformer.','positional_embedding','ln_final.','text_projection'))}
state['sot']=model.token_embedding.weight[49406].detach().cpu()
state['eot']=model.token_embedding.weight[49407].detach().cpu()
torch.save(state,CACHE/'text_state.pt')
if args.text_only:
    raise SystemExit(0)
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
(ROOT/'results/rq2_cache_manifest.json').write_text(json.dumps({'hf_repository':repository,'hf_revision':revision,'weights_sha256':weights_digest,'force_quick_gelu':True,'seconds':time.time()-t,'feature_shape':list(z.shape),'features_sha256':hashlib.sha256((CACHE/'cifar10_features.pt').read_bytes()).hexdigest(),'text_state_sha256':hashlib.sha256((CACHE/'text_state.pt').read_bytes()).hexdigest(),'open_clip':open_clip.__version__},indent=2))
print('DONE',time.time()-t,flush=True)
