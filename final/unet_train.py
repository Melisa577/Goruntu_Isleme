from pathlib import Path
import os, random, time, csv, json, zipfile, hashlib, shutil, urllib.request
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from functools import lru_cache

PILOT = False  # Nihai eğitim için False yapın.
SON_BES = '12902'  # Kendi numaranızın son beş hanesini metin olarak girin.
assert len(SON_BES)==5 and SON_BES.isdigit()
SEED = int(SON_BES)+2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type=='cpu': torch.set_num_threads(min(6,os.cpu_count() or 1))
ROOT=Path('Fluo-N2DH-GOWT1')
OUT=Path('pilot' if PILOT else 'final')/str(SEED)
OUT.mkdir(parents=True,exist_ok=True)
P=256
BS=8
EPOCHS=12 if PILOT else 30
print(device, OUT)

URL='https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip'
archive=Path('data.zip')
if not ROOT.is_dir():
    if not archive.exists():
        try:
            urllib.request.urlretrieve(URL,archive)
        except Exception:
            archive.unlink(missing_ok=True)
            raise RuntimeError("Resmî eğitim ZIP dosyasını data.zip adıyla yükleyip hücreyi yeniden çalıştırın.")
    if not zipfile.is_zipfile(archive):
        raise ValueError("data.zip geçersiz. Dosyayı resmî eğitim arşiviyle değiştirin.")
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith(ROOT.name+'/') and '..' not in Path(name).parts:
                z.extract(name)
def files(s,i):
    return (ROOT/s/f't{i:03}.tif', ROOT/(s+'_ST')/'SEG'/f'man_seg{i:03}.tif',
            ROOT/(s+'_GT')/'SEG'/f'man_seg{i:03}.tif',ROOT/(s+'_GT')/'TRA'/f'man_track{i:03}.tif')
def read(path):
    with Image.open(path) as im: return np.array(im)
def save_csv(name,rows):
    with open(OUT/name,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def group(i):
    if i<17: return 'test'
    if 22<=i<=37: return 'val'
    if i>=43: return 'train'
    return 'buffer'
rows=[]
for s in ('01','02'):
    assert len(list((ROOT/s).glob('t*.tif')))==92
    for i in range(92):
        x,y,g,r=files(s,i)
        assert x.exists() and y.exists(),(x,y)
        rows.append(dict(sequence=s,frame=i,split=group(i),gt=int(g.exists()),tra=int(r.exists())))
save_csv('split.csv',rows)
def subset(key):
    return [(a['sequence'],a['frame']) for a in rows if a['split']==key]
train_keys=subset('train')
val_keys=subset('val')
if PILOT:
    train_keys=[k for k in train_keys if k[1] in (43,67,91)]
    val_keys=[k for k in val_keys if k[1] in (22,37)]
print(len(train_keys),len(val_keys))
assert not set(train_keys)&set(val_keys)
for s in ['01','02']:
    print(s,files((s),43)[:2])
    for gr in ['train','val','test','buffer']:
        part=[r for r in rows if r['sequence']==s and r['split']==gr]
        print(gr,len(part),'GT/SEG',sum(r['gt'] for r in part))

@lru_cache(maxsize=144)
def pair(k):
    a,b,*_=files(*k)
    x,y=read(a),read(b)>0
    assert x.shape==y.shape==(1024,1024)
    return x,y
lo,hi=255,0
for k in train_keys:
    x,_=pair(k)
    lo=min(lo,int(x.min()))
    hi=max(hi,int(x.max()))
assert hi>lo
def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0)
def norm(x):
    return ((tensor(x)-lo)/(hi-lo)).clamp(0,1)
class Patches(Dataset):
    def __init__(self,keys): self.keys=keys
    def __len__(self): return len(self.keys)*16
    def __getitem__(self,idx):
        x,y=pair(self.keys[idx//16])
        r,c=divmod(idx%16,4)
        sl=np.s_[r*P:(r+1)*P,c*P:(c+1)*P]
        return norm(x[sl]),tensor(y[sl])
loader=DataLoader(Patches(train_keys),batch_size=BS,shuffle=True,num_workers=0)

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.ModuleList([block(a,b) for a,b in [(1,16),(16,32),(32,64),(64,128)]])
        self.pool=nn.MaxPool2d(2)
        self.bridge=block(128,256)
        sizes=[128,64,32,16]
        self.up=nn.ModuleList([nn.ConvTranspose2d(2*b,b,2,2) for b in sizes])
        self.decoder=nn.ModuleList([block(2*b,b) for b in sizes])
        self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        skips=[]
        for enc in self.encoder:
            x=enc(x)
            skips.append(x)
            x=self.pool(x)
        x=self.bridge(x)
        for up,dec,skip in zip(self.up,self.decoder,reversed(skips)):
            x=dec(torch.cat([up(x),skip],1))
        return self.out(x)
model=UNet().to(device,memory_format=torch.channels_last)
print(sum(p.numel() for p in model.parameters()))
opt=torch.optim.Adam(model.parameters(),lr=0.001)
def loss_fn(z,y):
    p=z.sigmoid()
    return nn.functional.binary_cross_entropy_with_logits(z,y)+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
def dice(a,b):
    return float((2*np.count_nonzero(a & b)+1e-7)/(a.sum()+b.sum()+1e-7))
def send(x): return x.to(device,memory_format=torch.channels_last)

@torch.inference_mode()
def predict(x,ref=None):
    model.eval()
    H,W=x.shape
    pad=((0,(-H)%P),(0,(-W)%P))
    def tiles(t): return t.unfold(1,P,P).unfold(2,P,P).reshape(-1,1,P,P)
    patches=tiles(norm(np.pad(x,pad,mode='edge')))
    y=tiles(tensor(np.pad(ref,pad))) if ref is not None else None
    pred,losses=[],[]
    for j in range(0,len(patches),BS):
        z=model(send(patches[j:j+BS]))
        if y is not None: losses.append(loss_fn(z,send(y[j:j+BS])).item())
        pred.append((z.sigmoid()>=0.5).cpu().numpy())
    mask=np.concatenate(pred).reshape(-1,(W+P-1)//P,P,P).transpose(0,2,1,3).reshape(-1,((W+P-1)//P)*P)
    return mask[:H,:W],float(np.mean(losses)) if losses else None

history=[]
best=-1
start=time.monotonic()
for epoch in range(1,EPOCHS+1):
    model.train()
    losses=[]
    overlap=total=0
    for x,y in loader:
        x,y=send(x),send(y)
        opt.zero_grad(set_to_none=True)
        z=model(x)
        loss=loss_fn(z,y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        a=z.detach()>=0
        overlap+=(a*y).sum().item()
        total+=a.sum().item()+y.sum().item()
    scores,vl=[],[]
    for k in val_keys:
        x,y=pair(k)
        a,l=predict(x,y)
        scores.append(dice(a,y))
        vl.append(l)
    score=float(np.mean(scores))
    history.append(dict(epoch=epoch,train_loss=np.mean(losses),train_dice=2*overlap/max(total,1),
                        val_loss=np.mean(vl),val_dice=score,seconds=round(time.monotonic()-start,2)))
    save_csv('training.csv',history)
    print(history[-1],flush=True)
    if score>best:
        best,best_epoch=score,epoch
        torch.save(model.state_dict(),OUT/'best_model.pth')
    if epoch-best_epoch>=5: break
model.load_state_dict(torch.load(OUT/'best_model.pth',map_location=device,weights_only=True))
print('Seçilen epoch',best_epoch,'ST Dice',best)

import matplotlib.pyplot as plt
config=dict(seed=SEED,pilot=PILOT,train=train_keys,val=val_keys,patch=P,batch=BS,
            max_epochs=EPOCHS,patience=5,lr=0.001,threshold=0.5,lo=lo,hi=hi,
            torch=str(torch.__version__),device=str(device),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',best_epoch=best_epoch,
            val_dice=best,reference='ST',seconds=history[-1]['seconds'])
(OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
fig,axes=plt.subplots(1,2,figsize=(10,3))
for ax,key,title in zip(axes,['loss','dice'],['BCE + Dice kaybı','Dice']):
    for phase,label in [('train','Eğitim'),('val','Doğrulama')]:
        ax.plot([r['epoch'] for r in history],[r[phase+'_'+key] for r in history],'.-',label=label)
    ax.axvline(best_epoch,color='grey',ls=':')
    ax.set(xlabel='Epoch',title=title)
    ax.legend()
fig.tight_layout()
fig.savefig(OUT/'curves.png',dpi=160)
plt.show()
checks=[]
for k in val_keys:
    x,y=pair(k)
    pred,_=predict(x)
    assert pred.shape==x.shape
    checks.append(dict(sequence=k[0],frame=k[1],dice=dice(pred,y),iou=(pred&y).sum()/max(1,(pred|y).sum())))
save_csv('validation.csv',checks)
assert abs(np.mean([r['dice'] for r in checks])-best)<1e-5
print('Yeniden yüklenen ağırlıklar doğrulandı.',checks[:4])
fig,axes=plt.subplots(2,3,figsize=(10,7))
for axrow,s in zip(axes,['01','02']):
    k=next(k for k in val_keys if k[0]==s)
    x,y=pair(k)
    pred,_=predict(x)
    for ax,a,title in zip(axrow,[x,y,pred],['Ham','ST','U-Net']):
        ax.imshow(a,cmap='gray')
        ax.set_title(f'{s} / t{k[1]:03} • {title}')
        ax.axis('off')
fig.tight_layout()
plt.show()

# Test görüntüleri yalnızca nihai modda işlenir. GT ve ST test maskeleri okunmaz.
keys=val_keys if PILOT else train_keys+val_keys+subset('test')
inference_times=[]
for k in keys:
    path=OUT/'binary'/k[0]
    path.mkdir(exist_ok=True,parents=True)
    x=read(files(*k)[0])
    if device.type=='cuda': torch.cuda.synchronize()
    t0=time.perf_counter()
    binary,_=predict(x)
    if device.type=='cuda': torch.cuda.synchronize()
    inference_times.append(dict(sequence=k[0],frame=k[1],inference_ms=(time.perf_counter()-t0)*1000))
    Image.fromarray(binary.astype('uint8')*255).save(path/f't{k[1]:03}.png')
save_csv('inference_times.csv',inference_times)
print(len(keys),'maske yazıldı.',OUT)