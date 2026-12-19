"""Final project, 2026-27. No test metrics are computed in prepare().
Instructor protocol: Fluo-N2DH-GOWT1, 01=>0, 02=>1.
"""
from pathlib import Path
import hashlib, itertools, json, math, time, random, urllib.request, zipfile, warnings, platform
import numpy as np
import pandas as pd
from PIL import Image
import cv2
from scipy import stats
from skimage.measure import regionprops, label
from skimage.morphology import disk, binary_dilation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED=14928
ROOT=Path('Fluo-N2DH-GOWT1')
OUT=Path('private/results')
UNET=Path('final')/str(SEED)
MIDTERM={'01':{'Development':[12,17,19,31,51,55,58,68,80,89],'Validation':[3,38,41,42,45]},'02':{'Test':[0,1,2,3,4,33,34,35,36,37,70,71,72,73,74]}}
INT=['mean','median','std','min','max','skew','kurtosis','entropy']
SHAPE=['area','perimeter','circularity','eccentricity','solidity','major_axis','minor_axis','axis_ratio']
TEX=['contrast','dissimilarity','homogeneity','energy','asm','correlation','joint_entropy','maximum_probability']
FEATURES=INT+SHAPE+TEX
ID=['method','sequence','frame','split','label','cell_id']
URL='https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip'
rng=np.random.default_rng(SEED)

def ensure_data():
    if not ROOT.is_dir():
        archive=Path('data.zip')
        if not archive.exists():
            try: urllib.request.urlretrieve(URL,archive)
            except Exception:
                archive.unlink(missing_ok=True)
                raise RuntimeError('Resmî eğitim ZIP dosyasını data.zip olarak yükleyiniz.')
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if n.startswith(ROOT.name+'/') and '..' not in Path(n).parts: z.extract(n)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'figures').mkdir(exist_ok=True)

def paths(s,i):
    return ROOT/s/f't{i:03}.tif',ROOT/(s+'_ST')/'SEG'/f'man_seg{i:03}.tif',ROOT/(s+'_GT')/'SEG'/f'man_seg{i:03}.tif',ROOT/(s+'_GT')/'TRA'/f'man_track{i:03}.tif'
def read(p):
    with Image.open(p) as im: return np.array(im)
def split_of(i):
    return 'test' if i<=16 else 'val' if 22<=i<=37 else 'train' if 43<=i<=91 else 'buffer'
def ids(a): return np.unique(a[a>0])
def save(df,name):
    df.to_csv(OUT/name,index=False,na_rep='NA')
def load(name):
    d=pd.read_csv(OUT/name,dtype={'sequence':str},keep_default_na=True)
    if 'sequence' in d: d['sequence']=d.sequence.str.zfill(2)
    return d
def figure(name):
    plt.tight_layout();plt.savefig(OUT/'figures'/name,dpi=150,bbox_inches='tight');plt.close()
def ratio(n,d): return float(n/d) if d else np.nan

def overlap_pairs(a,b):
    """Sparse overlap counts (label ids need not be consecutive)."""
    m=(a>0)&(b>0)
    if not m.any(): return []
    xy,c=np.unique(np.column_stack((a[m],b[m])),axis=0,return_counts=True)
    return [(int(i),int(j),int(n)) for (i,j),n in zip(xy,c)]
def greedy(pairs,threshold=0):
    taken_a=set();taken_b=set();out=[]
    for i,j,v in sorted(pairs,key=lambda a:(-a[2],a[0],a[1])):
        if v>=threshold and i not in taken_a and j not in taken_b:
            taken_a.add(i);taken_b.add(j);out.append((i,j,v))
    return out
def gt_scope(gt,tra):
    # Conservative full-frame coverage: one-to-one TRA<>GT, all IDs represented.
    pairs=greedy(overlap_pairs(gt,tra),1)
    return len(pairs)==len(ids(gt))==len(ids(tra)) and len(pairs)>0
def inventory():
    ensure_data()
    rows=[];tracks={};overlap=[]
    for s in ('01','02'):
        assert len(list((ROOT/s).glob('t*.tif')))==92
        for i in range(92):
            x,st,g,t=paths(s,i);a=read(x);assert a.ndim==2 and a.shape==(1024,1024)
            assert st.exists() and t.exists()
            # Test pixel masks are not inspected at prediction stage; annotation existence only.
            mid=next((k for k,v in MIDTERM[s].items() if i in v),'')
            tr=read(t)
            row=dict(sequence=s,frame=i,split=split_of(i),label=int(s)-1,filename=x.name,height=a.shape[0],width=a.shape[1],
                     dtype=str(a.dtype),minimum=int(a.min()),maximum=int(a.max()),st=int(st.exists()),gt=int(g.exists()),tra=1,
                     tra_count=len(ids(tr)),midterm_group=mid)
            rows.append(row)
            tracks.setdefault((s,row['split']),set()).update(map(int,ids(tr)))
        for a,b in itertools.combinations(('train','val','test'),2):
            x,y=tracks[s,a],tracks[s,b];overlap.append(dict(sequence=s,split_1=a,split_2=b,n_1=len(x),n_2=len(y),overlap=len(x&y),fraction_of_second=ratio(len(x&y),len(y))))
    d=pd.DataFrame(rows); assert d.split.value_counts().to_dict()=={'train':98,'test':34,'val':32,'buffer':20}
    save(d,'split.csv');save(pd.DataFrame(overlap),'track_overlap.csv')
    print(d.groupby(['sequence','split']).agg(frames=('frame','size'),GT=('gt','sum'),ST=('st','sum'),TRA=('tra','sum'),total_TRA_cells=('tra_count','sum')).to_string())
    print('Vize örtüşmesi:',d[d.midterm_group!=''].groupby(['sequence','midterm_group','split']).size().to_dict())
    return d

def visual_panel(d,display=True):
    """Call BEFORE examining quantitative validation results; image ids are hidden."""
    r=np.random.default_rng(SEED); picks=[]
    for s in ('01','02'):
        f=d[(d.sequence==s)&(d.split=='val')].frame.to_numpy()
        picks.extend((s,int(i)) for i in r.choice(f,5,replace=False))
    r.shuffle(picks)
    fig,ax=plt.subplots(3,4,figsize=(13,10))
    for j,s in enumerate(('01','02')):
        i=int(r.choice(d[(d.sequence==s)&(d.split=='train')].frame))
        a=read(paths(s,i)[0]);ax.flat[j].imshow(a,cmap='gray',vmin=0,vmax=255);ax.flat[j].set_title('Etiketli örnek • '+s)
    for j,(s,i) in enumerate(picks):
        ax.flat[j+2].imshow(read(paths(s,i)[0]),cmap='gray',vmin=0,vmax=255);ax.flat[j+2].set_title(f'Görsel {j+1}')
    for a in ax.flat:a.axis('off')
    figure('visual_blind.png')
    pd.DataFrame([dict(visual_id=j+1,sequence=s,frame=i,label=int(s)-1) for j,(s,i) in enumerate(picks)]).to_csv(OUT/'visual_key_private.csv',index=False)
    if display:
        from IPython.display import display,Image as IPImage
        display(IPImage(filename=str(OUT/'figures/visual_blind.png')))

def record_visual(guesses):
    if len(guesses)!=10 or any(int(x) not in (0,1) for x in guesses): raise ValueError('10 karar gerekli: 0=01, 1=02.')
    p=OUT/'visual_guesses.csv'
    if p.exists(): raise FileExistsError('Görsel tahminler önceden kaydedildi; değiştirmeyiniz.')
    pd.DataFrame({'visual_id':range(1,11),'human_prediction':list(map(int,guesses))}).to_csv(p,index=False)

def clean(binary):
    """Identical morphology and minimum component area. Retain boundary objects, flag them.
    No watershed: preserve midterm A; optionally discuss merge/split via overlap.
    """
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    a=cv2.morphologyEx(binary.astype('uint8'),cv2.MORPH_OPEN,k,iterations=1)
    a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,k,iterations=1)
    n,lab,stat,_=cv2.connectedComponentsWithStats(a,connectivity=8)
    keep=stat[:,cv2.CC_STAT_AREA]>=50;keep[0]=False
    return label(keep[lab],connectivity=2).astype('int32')
def intensity(v,low,high):
    v=np.asarray(v,dtype=float)
    if not len(v): return [np.nan]*8
    h,_=np.histogram(np.clip(v,low,high),bins=256,range=(low,high))
    p=h[h>0]/len(v)
    constant=np.ptp(v)==0
    return [v.mean(),np.median(v),v.std(ddof=0),v.min(),v.max(),
            stats.skew(v,bias=False) if len(v)>=3 and not constant else np.nan,
            stats.kurtosis(v,bias=False,fisher=True) if len(v)>=4 and not constant else np.nan,
            -(p*np.log2(p)).sum()]
def glcm(x,m,low,high,L=32,d=1,details=False):
    q=np.minimum(L-1,np.floor(L*np.clip((x-low)/(high-low),0,1))).astype('int32')
    ii,jj=np.indices((L,L));delta=ii-jj
    values=[]
    for dr,dc in ((0,d),(-d,d),(-d,0),(-d,-d)):
        H,W=m.shape
        if abs(dr)>=H or abs(dc)>=W:
            values.append([np.nan]*8);continue
        ra=slice(max(0,-dr),min(H,H-dr));rb=slice(max(0,dr),min(H,H+dr))
        ca=slice(max(0,-dc),min(W,W-dc));cb=slice(max(0,dc),min(W,W+dc))
        valid=m[ra,ca]&m[rb,cb]
        if not valid.any(): values.append([np.nan]*8);continue
        v=q[ra,ca][valid]*L+q[rb,cb][valid]
        p=np.bincount(v,minlength=L*L).reshape(L,L).astype(float)
        p+=p.T.copy();p/=p.sum()
        mi=(ii*p).sum();mj=(jj*p).sum();si=np.sqrt(((ii-mi)**2*p).sum());sj=np.sqrt(((jj-mj)**2*p).sum())
        corr=((ii-mi)*(jj-mj)*p).sum()/(si*sj) if si>1e-12 and sj>1e-12 else np.nan
        asm=(p*p).sum();z=p[p>0]
        values.append([(p*delta**2).sum(),(p*np.abs(delta)).sum(),(p/(1+delta**2)).sum(),np.sqrt(asm),asm,corr,-(z*np.log2(z)).sum(),p.max()])
    v=np.asarray(values)
    if details:return v
    return np.divide(np.nansum(v,axis=0),np.isfinite(v).sum(axis=0),out=np.full(8,np.nan),where=np.isfinite(v).sum(axis=0)>0)
def shape_props(p):
    return [p.area,p.perimeter,ratio(4*np.pi*p.area,p.perimeter**2),p.eccentricity,p.solidity,p.axis_major_length,p.axis_minor_length,ratio(p.axis_major_length,p.axis_minor_length)]
def extract(a,lab,meta,lo,hi,glcm_sample=False):
    out=[];sweep=[]
    f=a.astype(float);mn,mx=f.min(),f.max()
    norm=(f-mn)/(mx-mn) if mx>mn else np.zeros_like(f)
    clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(np.rint(norm*255).astype('uint8')).astype(float)/255
    for p in regionprops(lab):
        r,c,R,C=p.bbox;sl=np.s_[r:R,c:C];m=p.image;x=f[sl];v=x[m]
        props=shape_props(p)
        raw=intensity(v,lo,hi)+props+list(glcm(x,m,lo,hi))
        row={**meta,'cell_id':p.label,'r0':r,'c0':c,'r1':R,'c1':C,'border':int(r==0 or c==0 or R==a.shape[0] or C==a.shape[1]),'cell_min':float(v.min()),'cell_max':float(v.max()),'constant_cell':int(np.ptp(v)==0),'constant_frame':int(mx==mn)}
        row.update(dict(zip(FEATURES,raw)))
        local=np.full(8,np.nan) if np.ptp(v)==0 else glcm(np.where(m,(x-v.min())/np.ptp(v),0),m,0,1)
        row.update({'local_'+k:y for k,y in zip(TEX,local)})
        for prefix,img in [('minmax_',norm),('clahe_',clahe)]:
            z=img[sl];values=intensity(z[m],0,1)+list(glcm(z,m,0,1))
            row.update({prefix+k:y for k,y in zip(INT+TEX,values)})
        out.append(row)
        if glcm_sample:
            for L,d in itertools.product((16,32),(1,2)):
                v=glcm(x,m,lo,hi,L,d,details=True)
                for ang,rowv in zip((0,45,90,135),v):
                    sweep.append({**meta,'cell_id':p.label,'levels':L,'distance':d,'angle':ang,**dict(zip(TEX,rowv))})
    return out,sweep

def make_masks(d,methods=('A','B'),groups=('train','val','test'),out_dir=None,compute_features=True):
    """Serialize label maps privately for later evaluation. Pixel reference is not read here."""
    out_dir=Path(out_dir or OUT/'objects');out_dir.mkdir(parents=True,exist_ok=True)
    lo=float(d.loc[d.split=='train','minimum'].min());hi=float(d.loc[d.split=='train','maximum'].max());assert hi>lo
    timings={}
    if 'B' in methods:
        uc=json.loads((UNET/'config.json').read_text());assert not uc['pilot'] and uc['seed']==SEED
        ut=pd.read_csv(UNET/'inference_times.csv',dtype={'sequence':str})
        timings={(r.sequence,int(r.frame)):r.inference_ms for r in ut.itertuples()}
        assert len(timings)==164
    rr=np.random.default_rng(SEED);sweep_keys={(s,int(i)) for s in ('01','02') for i in rr.choice(d[(d.sequence==s)&(d.split=='train')].frame,3,replace=False)}
    all_cells=[];all_sweep=[];records=[]
    for r in d[d.split.isin(groups)].itertuples():
        s,i=r.sequence,r.frame;a=read(paths(s,i)[0])
        for method in methods:
            t=time.perf_counter()
            if method=='A': binary=a>25;infer=0
            else:
                binary=read(UNET/'binary'/s/f't{i:03}.png')>0
                infer=timings[s,i];t=time.perf_counter() # disk reading is not inference.
            assert binary.shape==a.shape
            lab=clean(binary)
            ms=(time.perf_counter()-t)*1000+infer
            folder=out_dir/method/s;folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f't{i:03}.npz',binary=binary,labels=lab)
            meta=dict(method=method,sequence=s,frame=i,split=r.split,label=int(s)-1)
            records.append({**meta,'before_count':int(label(binary,connectivity=2).max()),'pred_count':int(lab.max()),'processing_ms':ms,'removed_pixels':int((binary&(lab==0)).sum()),'added_pixels':int((~binary&(lab>0)).sum())})
            if compute_features:
                rows,sweep=extract(a,lab,meta,lo,hi,(s,i) in sweep_keys);all_cells.extend(rows);all_sweep.extend(sweep)
    return pd.DataFrame(records),pd.DataFrame(all_cells),pd.DataFrame(all_sweep)

def split_stats(x):
    return dict(n=int(x.notna().sum()),mean=x.mean(),sd=x.std(ddof=1),median=x.median())
def fit_transform(train,features,scope,method):
    """All fitting uses development only. Ranking uses median-completed values."""
    X=train[features].replace([np.inf,-np.inf],np.nan).astype(float)
    med=X.median();valid=[c for c in X if pd.notna(med[c]) and X[c].nunique(dropna=True)>1]
    filled=X[valid].fillna(med[valid]); means=filled.mean();std=filled.std(ddof=0)
    valid=[c for c in valid if std[c]>0]
    if not valid: raise ValueError(f'{method}/{scope}: geçerli sütun yok')
    y=train.label.to_numpy();assert set(y)=={0,1}
    rows=[];scores={}
    for c in features:
        info={f'{k}{j}':v for j in (0,1) for k,v in split_stats(X.loc[y==j,c]).items()}
        row=dict(method=method,scope=scope,feature=c,**info,median_impute=med[c],excluded=c not in valid,fisher=np.nan,cohen_d=np.nan)
        if c in valid:
            a,b=(filled.loc[y==j,c] for j in (0,1));s0,s1=a.std(ddof=1),b.std(ddof=1)
            diff=b.mean()-a.mean();f=ratio(diff**2,s0*s0+s1*s1+1e-12)
            pooled=np.sqrt(((len(a)-1)*s0*s0+(len(b)-1)*s1*s1)/(len(a)+len(b)-2)) if len(a)+len(b)>2 else np.nan
            row.update(fisher=f,cohen_d=ratio(diff,pooled));scores[c]=f if np.isfinite(f) else -np.inf
        rows.append(row)
    order=sorted(valid,key=lambda c:(-scores[c],features.index(c)))
    corr=filled[valid].corr(method='spearman').abs()
    first=[];deferred=[]
    for c in order:
        if any(corr.loc[c,k]>=.90 for k in first):deferred.append(c)
        else:first.append(c)
    selected=first+deferred
    for r in rows:
        c=r['feature']
        r.update(fisher_rank=order.index(c)+1 if c in order else np.nan,selection_rank=selected.index(c)+1 if c in selected else np.nan,
                 deferred=c in deferred,returned_to_top10=c in deferred and c in selected[:10],top10=c in selected[:10],top5=c in selected[:5],top3=c in selected[:3],top1=c==order[0],norm_mean=means.get(c,np.nan),norm_sd=std.get(c,np.nan))
    info=dict(valid=valid,med=med,mean=means,sd=std,rank=selected,fisher_rank=order,stats=rows,corr=corr)
    return info

def get_X(df,cols,fit):
    return ((df[cols].replace([np.inf,-np.inf],np.nan).fillna(fit['med'][cols])-fit['mean'][cols])/fit['sd'][cols]).to_numpy(float)
def nearest(train,query,cols,fit,threshold=False):
    cols=[c for c in cols if c in fit['valid']]
    if not cols: raise ValueError('Seçilen öznitelik grubunda kullanılabilir sütun yok')
    X=get_X(train,cols,fit);Q=get_X(query,cols,fit)
    centers=np.stack([X[train.label.to_numpy()==j].mean(0) for j in (0,1)])
    dist=np.linalg.norm(Q[:,None,:]-centers[None,:,:],axis=2)
    if threshold:
        # Equivalent nearest mean threshold, except explicitly specify midpoint and tie.
        mid=float(centers[:,0].mean())
        pred=np.where(Q[:,0]==mid,0,np.where(Q[:,0]>mid,int(centers[1,0]>centers[0,0]),int(centers[1,0]<centers[0,0])))
        if centers[0,0]==centers[1,0]:pred=np.zeros(len(Q),int)
    else: pred=(dist[:,1]<dist[:,0]).astype(int)
    return pred,dist,cols,centers
def predict_table(train,q,cols,fit,experiment,unit,models,threshold=False):
    pred,dist,cols,centers=nearest(train,q,cols,fit,threshold)
    keys=['method','sequence','frame','split','label']+(['cell_id'] if unit=='cell' else [])
    res=q[keys].copy();res['prediction']=pred;res['d0']=dist[:,0];res['d1']=dist[:,1];res['experiment']=experiment;res['unit']=unit;res['dimension']=len(cols);res['reason']='nearest' if not threshold else 'midpoint'
    models.append(dict(method=str(train.method.iloc[0]),experiment=experiment,features=cols,median=[float(fit['med'][c]) for c in cols],mean=[float(fit['mean'][c]) for c in cols],sd=[float(fit['sd'][c]) for c in cols],centers=centers.tolist(),threshold_standardized=float(centers[:,0].mean()) if threshold else None))
    return res
def aggregate_frames(cells,frame_index):
    rows=[]
    for k,q in cells.groupby(['method','sequence','frame','split','label']):
        row=dict(zip(['method','sequence','frame','split','label'],k));row['n_cells']=len(q)
        for c in FEATURES:
            a=q[c].replace([np.inf,-np.inf],np.nan)
            row.update({c+'_mean':a.mean(),c+'_std':a.std(ddof=0),c+'_median':a.median()})
        rows.append(row)
    q=pd.DataFrame(rows)
    return frame_index.merge(q,on=['method','sequence','frame','split','label'],how='left').assign(n_cells=lambda d:d.n_cells.fillna(0).astype(int))
def frame_vote(frame_index,pred,exp,dim):
    rows=[]
    gr=pred.groupby(['method','sequence','frame','split'])
    for r in frame_index.itertuples():
        k=(r.method,r.sequence,r.frame,r.split)
        q=gr.get_group(k) if k in gr.groups else pred.iloc[:0]
        n0=int((q.prediction==0).sum());n1=int((q.prediction==1).sum());d0=q.d0.mean();d1=q.d1.mean()
        if not len(q): p=-1;reason='no decision'
        elif n0!=n1:p=int(n1>n0);reason='majority'
        elif d0!=d1:p=int(d1<d0);reason='mean distance'
        else:p=0;reason='tie class 0'
        rows.append(dict(method=r.method,sequence=r.sequence,frame=r.frame,split=r.split,label=r.label,experiment=exp,unit='frame',dimension=dim,prediction=p,n0=n0,n1=n1,d0=d0,d1=d1,reason=reason))
    return pd.DataFrame(rows)
def metrics(q):
    y=q.label.to_numpy(int);p=q.prediction.to_numpy(int)
    n0=int((y==0).sum());n1=int((y==1).sum())
    tn=int(((y==0)&(p==0)).sum());tp=int(((y==1)&(p==1)).sum())
    fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum())
    u0=int(((y==0)&(p==-1)).sum());u1=int(((y==1)&(p==-1)).sum())
    rec=ratio(tp,n1);spec=ratio(tn,n0);prec=ratio(tp,tp+fp)
    return dict(n0=n0,n1=n1,accuracy=ratio(tp+tn,len(y)),balanced_accuracy=(rec+spec)/2,precision=prec,sensitivity=rec,f1=ratio(2*tp,2*tp+fp+fn+u1),coverage=ratio(len(y)-u0-u1,len(y)),TN=tn,FP=fp,FN=fn,TP=tp,no_decision_0=u0,no_decision_1=u1)
def experiment_loop(cells,frames,variant='raw',main=True):
    pred=[];selection=[];models=[];val_choices=[]
    for method,raw in cells.groupby('method'):
        q=raw.copy()
        if variant!='raw':
            for c in INT+TEX:q[c]=q[variant+'_'+c]
        tr=q[q.split=='train'];query=q[q.split.isin(['val','test'])]
        fit=fit_transform(tr,FEATURES,'cell_'+variant,method);selection+=fit['stats']
        configs={'D01':INT,'D02':SHAPE,'D03':TEX,'D04':INT+SHAPE,'D05':INT+TEX,'D06':SHAPE+TEX,'D07':FEATURES,'D08':fit['rank'][:10],'D09':fit['rank'][:5],'D10':fit['rank'][:3],'D11':fit['fisher_rank'][:1]} if main else {'D07':FEATURES}
        p={}
        for exp,cols in configs.items():
            p[exp]=predict_table(tr,query,cols,fit,exp,'cell',models,exp=='D11');pred.append(p[exp])
        if not main: continue
        fi=frames[(frames.method==method)&frames.split.isin(['val','test'])]
        votes=[]
        for exp in ['D08','D09','D10']:
            z=frame_vote(fi,p[exp],'D12',int(p[exp].dimension.iloc[0]))
            sc=metrics(z[z.split=='val'])['balanced_accuracy']
            votes.append((sc,int(z.dimension.iloc[0]),exp,z))
            val_choices.append(dict(method=method,candidate=exp,dimension=int(z.dimension.iloc[0]),val_balanced_accuracy=sc))
        sc,dim,exp,z=sorted(votes,key=lambda t:(-t[0],t[1],t[2]))[0];z['source_experiment']=exp;pred.append(z)
        # D13 & D14: only nonempty frames are fitted/predicted; reinsert empty frames.
        ff=frames[(frames.method==method)&(frames.n_cells>0)]
        ftr=ff[ff.split=='train'];fq=ff[ff.split.isin(['val','test'])]
        fcols=[c+'_'+s for c in FEATURES for s in ['mean','std','median']]
        ffit=fit_transform(ftr,fcols,'frame',method);selection+=ffit['stats']
        for ex,cols in [('D13',fcols),('D14',ffit['rank'][:10])]:
            pp=predict_table(ftr,fq,cols,ffit,ex,'frame',models)
            empty=fi[fi.n_cells==0][['method','sequence','frame','split','label']].copy()
            empty=empty.assign(prediction=-1,experiment=ex,unit='frame',dimension=len([c for c in cols if c in ffit['valid']]),reason='no decision')
            pred.append(pd.concat([pp,empty],ignore_index=True))
        # fixed same object set; D15 contains shape + local texture, never intensity.
        q15=raw.copy()
        for c in TEX:q15[c]=q15['local_'+c]
        t15=q15[q15.split=='train'];v15=q15[q15.split.isin(['val','test'])]
        f15=fit_transform(t15,SHAPE+TEX,'D15',method);selection+=f15['stats']
        pp=predict_table(t15,v15,SHAPE+TEX,f15,'D15','cell',models);pred.append(pp)
        pred.append(frame_vote(fi,pp,'D16',int(pp.dimension.iloc[0])))
    return pd.concat(pred,ignore_index=True),pd.DataFrame(selection),models,pd.DataFrame(val_choices)

def glcm_summary(sweep):
    # Each direction gets equal weight; compare per-object averages then methods/configs.
    keys=['method','sequence','frame','cell_id','levels','distance']
    obj=sweep.groupby(keys)[TEX].mean().reset_index()
    return obj.groupby(['method','levels','distance']).agg(contrast=('contrast','mean'),homogeneity=('homogeneity','mean'),usable_objects=('contrast','count'),total_objects=('cell_id','size')).reset_index()

def config_dict(d):
    import scipy,skimage
    return dict(seed=SEED,student_last5='12902',split={'test':[0,16],'val':[22,37],'train':[43,91],'buffer':[[17,21],[38,42]]},labels={'01':0,'02':1},
      A={'raw_threshold_strictly_greater_than':25,'opening_then_closing':True,'kernel':'ellipse 3x3','iterations':1,'min_area':50,'connectivity':8,'unchanged_midterm':True},
      B={'source':'instructor UNet_Starter_v2','same_postprocessing':True,'probability_threshold':0.5},border_objects='retained and marked',watershed='not used; inspect merges/splits; no test tuning',
      intensity_range=[int(d[d.split=='train'].minimum.min()),int(d[d.split=='train'].maximum.max())],hist_bins=256,glcm={'levels':32,'distance':1,'angles':[0,45,90,135],'masked_pairs':True,'symmetric':True},
      shape_perimeter='skimage regionprops',std_ddof=0,fisher_sd_ddof=1,fisher_eps=1e-12,spearman_cutoff=.9,clahe={'clipLimit':2.,'tileGridSize':[8,8]},versions={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'opencv':cv2.__version__,'scipy':scipy.__version__,'skimage':skimage.__version__},device_cpu=platform.processor(),GT_scope='Full frame only if GT labels and TRA IDs are one-to-one and complete; partial GT only object matching, never full pixel score.')

def lock_hashes(filenames):
    return {f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in filenames}
def prepare():
    """Run only after human guesses and final U-Net training. No test metrics here."""
    d=inventory()
    if not (OUT/'visual_guesses.csv').exists():raise RuntimeError('Önce 10 kör görsel tahmini kaydediniz.')
    seg,cells,sweep=make_masks(d)
    assert len(seg)==328 and set(cells.method)=={'A','B'}
    fi=seg[['method','sequence','frame','split','label']]
    frames=aggregate_frames(cells,fi)
    pred,selection,models,choices=experiment_loop(cells,frames)
    control=[]
    for variant in ['minmax','clahe']:
        p,s,m,_=experiment_loop(cells,frames,variant,False)
        p['variant']=variant;control.append(p);selection=pd.concat([selection,s],ignore_index=True);models.extend([{**x,'variant':variant} for x in m])
    controls=pd.concat(control,ignore_index=True)
    assert len(pred.groupby(['method','experiment']))==32
    assert len(pred[(pred.unit=='frame')&(pred.split=='test')])==2*4*34
    assert len(pred[(pred.unit=='frame')&(pred.split=='val')])==2*4*32
    save(seg,'mask_records.csv');save(cells,'cells.csv');save(frames,'frames.csv');save(sweep,'glcm_directions.csv')
    save(glcm_summary(sweep),'glcm_summary.csv');save(selection,'selection.csv');save(choices,'d12_validation_choices.csv')
    save(pred,'predictions.csv');save(controls,'preprocess_predictions.csv')
    cfg=config_dict(d);cfg['unet_training']=json.loads((UNET/'config.json').read_text());cfg['models']=models
    cfg['D12_choice']=pred[(pred.experiment=='D12')].groupby('method').source_experiment.first().to_dict()
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    import shutil
    shutil.copy2(UNET/'training.csv',OUT/'training.csv');shutil.copy2(UNET/'curves.png',OUT/'figures'/'training_curves.png')
    shutil.copy2(UNET/'best_model.pth',OUT/'best_model.pth')
    lockfiles=['config.json','split.csv','predictions.csv','preprocess_predictions.csv','mask_records.csv','selection.csv','training.csv']
    manifest=lock_hashes(lockfiles);(OUT/'lock_manifest.json').write_text(json.dumps(manifest,indent=2))
    public=['config.json','split.csv','predictions.csv','preprocess_predictions.csv','mask_records.csv','selection.csv','training.csv','lock_manifest.json','d12_validation_choices.csv','track_overlap.csv']
    with zipfile.ZipFile('01_prediction_lock.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in public:z.write(OUT/n,n)
    print('Kilit tamamlandı; test metrikleri henüz hesaplanmadı. 01_prediction_lock.zip dosyasını GitHub ilk commit için kullanınız.')
    return pred


def score_pixels(pred,ref):
    tp=int((pred&ref).sum());fp=int((pred&~ref).sum());fn=int((~pred&ref).sum())
    return dict(TP=tp,FP=fp,FN=fn,dice=ratio(2*tp,2*tp+fp+fn),iou=ratio(tp,tp+fp+fn),precision=ratio(tp,tp+fp),sensitivity=ratio(tp,tp+fn))
def load_obj(method,s,i):
    with np.load(OUT/'objects'/method/s/f't{i:03}.npz') as z:return z['binary'],z['labels']
def iou_pairs(pred,gt):
    pi,pc=np.unique(pred[pred>0],return_counts=True);gi,gc=np.unique(gt[gt>0],return_counts=True)
    pa=dict(zip(pi,pc));ga=dict(zip(gi,gc))
    return [(i,j,n/(pa[i]+ga[j]-n)) for i,j,n in overlap_pairs(pred,gt)]
def single_features(x,lab,lo,hi):
    out={}
    for p in regionprops(lab.astype('int32')):
        r,c,R,C=p.bbox;m=p.image;a=x[r:R,c:C].astype(float)
        sh=shape_props(p);it=intensity(a[m],lo,hi);te=glcm(a,m,lo,hi)
        out[p.label]=dict(area=sh[0],perimeter=sh[1],circularity=sh[2],mean=it[0],entropy=it[-1],contrast=te[0])
    return out
def segmentation_evaluation(d,seg,cells):
    rows=[];counts=[];scope=[];matches=[];errors=[];track_rows=[];examples={};gt_rows=[]
    lo=d[d.split=='train'].minimum.min();hi=d[d.split=='train'].maximum.max()
    for r in d[d.split!='buffer'].itertuples():
        s,i=r.sequence,r.frame;xp,sp,gp,tp=paths(s,i);x=read(xp);st=read(sp);tra=read(tp);gt=read(gp) if gp.exists() else None
        full=gt_scope(gt,tra) if gt is not None else False
        scope.append(dict(sequence=s,frame=i,split=r.split,GT_exists=int(gt is not None),GT_objects=len(ids(gt)) if gt is not None else np.nan,TRA_objects=len(ids(tra)),GT_full=int(full),GT_scope='full by TRA coverage' if full else 'partial; no frame pixel metric' if gt is not None else 'absent'))
        if gt is not None: gf=single_features(x,gt,lo,hi)
        both={}
        for method in ['A','B']:
            before,lab=load_obj(method,s,i);meta=dict(method=method,sequence=s,frame=i,split=r.split)
            sr=seg[(seg.method==method)&(seg.sequence==s)&(seg.frame==i)].iloc[0]
            n=int(lab.max());e=n-len(ids(tra))
            counts.append({**meta,'reference':'TRA','pred_count':n,'true_count':len(ids(tra)),'error':e,'absolute_error':abs(e),'squared_error':e**2,'exact':int(e==0),'processing_ms':sr.processing_ms})
            for ref,refmask in [('ST',st>0),('GT',gt>0 if full else None)]:
                if refmask is None:continue
                for stage,mask in [('before',before),('after',lab>0)]:
                    rows.append({**meta,'reference':ref,'stage':stage,**score_pixels(mask,refmask)})
            # ST serves only as imperfect proxy for examples (not expert truth).
            ps=iou_pairs(lab,st);matched=greedy(ps,.5);pairs=overlap_pairs(lab,st)
            # 10% of GT/ST object overlap threshold to reduce minor touch artifacts.
            stids,stareas=np.unique(st[st>0],return_counts=True);sa=dict(zip(stids,stareas))
            significant=[(a,b) for a,b,npx in pairs if npx>=.1*sa[b]]
            merge=sum(len({b for a1,b in significant if a1==a})>1 for a in set(a for a,b in significant))
            split=sum(len({a for a,b1 in significant if b1==b})>1 for b in set(b for a,b in significant))
            extra=n-len({a for a,b,v in matched});miss=len(ids(st))-len({b for a,b,v in matched})
            errors.append({**meta,'ref':'ST proxy','merges':merge,'splits':split,'unmatched_pred':extra,'unmatched_ref':miss})
            if r.split=='test':
                for key,num in [('merge',merge),('split',split),('extra',extra),('miss',miss)]:
                    if num>0 and (method,key) not in examples:
                        examples[method,key]=(s,i)
                        fig,axs=plt.subplots(1,3,figsize=(10,3.5))
                        for ax,v,tit in zip(axs,[x,st,lab],['Ham','ST (yardımcı referans)',f'{method} • {key}']):
                            ax.imshow(v,cmap='gray' if tit=='Ham' else 'nipy_spectral');ax.set_title(tit);ax.axis('off')
                        figure(f'error_{method}_{key}.png')
            track=greedy(overlap_pairs(lab,tra),1)
            for a,b,v in track:track_rows.append({**meta,'cell_id':a,'track_id':b,'overlap_pixels':v})
            if gt is not None:
                gmatch=greedy(iou_pairs(lab,gt),.5);both[method]={b:(a,v) for a,b,v in gmatch}
                matches.append({**meta,'gt_full':full,'pred_count':n,'annotated_gt_count':len(ids(gt)),'matched':len(gmatch),'unmatched_pred_relative_to_annotations':n-len(gmatch),'unmatched_gt':len(ids(gt))-len(gmatch)})
        if gt is not None:
            for g in sorted(set(both['A'])&set(both['B'])):
                feat=gf[g]
                for m in ['A','B']:
                    a,ov=both[m][g];row=cells[(cells.method==m)&(cells.sequence==s)&(cells.frame==i)&(cells.cell_id==a)].iloc[0]
                    gt_rows.append(dict(method=m,sequence=s,frame=i,split=r.split,gt_id=g,cell_id=a,iou=ov,**{f+'_abs_error':abs(float(row[f])-v) for f,v in feat.items()}))
        # Show one fixed validation frame per sequence, identical scale for both methods.
        if i==22:
            a0,a1=load_obj('A',s,i);b0,b1=load_obj('B',s,i)
            fig,axes=plt.subplots(2,3,figsize=(11,7))
            for ax,im,title in zip(axes.flat,[x,st>0,a0,a1>0,b0,b1>0],['Ham','ST referans','A önce','A sonra','B önce','B sonra']):
                ax.imshow(im,cmap='gray',vmin=0,vmax=255 if title=='Ham' else 1);ax.set_title(f'{s}/t{i:03} • {title}');ax.axis('off')
            figure(f'masks_{s}.png')
    pixels=pd.DataFrame(rows);co=pd.DataFrame(counts);scope=pd.DataFrame(scope);matches=pd.DataFrame(matches);bounds=pd.DataFrame(gt_rows)
    save(pixels,'pixel_metrics.csv');save(co,'count_metrics.csv');save(scope,'annotation_scope.csv');save(matches,'gt_matches.csv');save(bounds if len(bounds) else pd.DataFrame(columns=['method','sequence','frame','split','gt_id','cell_id','iou','area_abs_error','perimeter_abs_error','circularity_abs_error','mean_abs_error','entropy_abs_error','contrast_abs_error']),'boundary_errors.csv');save(pd.DataFrame(errors),'error_counts.csv');save(pd.DataFrame(track_rows),'track_matches.csv')
    # Combined long-form segmentation table (GT scope explicitly tagged).
    save(pixels.merge(co,on=['method','sequence','frame','split'],how='left',suffixes=('_pixel','_count')),'segmentation.csv')
    summ=[]
    for spl in ['train','val','test']:
        for m in ['A','B']:
            for s in ['01','02','all']:
                cq=co[(co.method==m)&(co.split==spl)&((co.sequence==s) if s!='all' else True)]
                for ref in ['ST','GT']:
                    pq=pixels[(pixels.method==m)&(pixels.split==spl)&(pixels.reference==ref)&(pixels.stage=='after')&((pixels.sequence==s) if s!='all' else True)]
                    summ.append(dict(method=m,sequence=s,split=spl,pixel_reference=ref,n_pixel=len(pq),n_count=len(cq),dice=pq.dice.mean(),iou=pq.iou.mean(),precision=pq.precision.mean(),sensitivity=pq.sensitivity.mean(),MAE=cq.absolute_error.mean(),RMSE=np.sqrt(cq.squared_error.mean()),bias=cq.error.mean(),exact_rate=cq.exact.mean(),ms_per_frame=cq.processing_ms.mean(),count_reference='TRA'))
    save(pd.DataFrame(summ),'segmentation_summary.csv')
    # Count curves, pixel reference before-after.
    fig,axs=plt.subplots(2,1,figsize=(10,6))
    for ax,s in zip(axs,['01','02']):
        q=co[(co.sequence==s)&(co.split=='test')]
        for m in ['A','B']:
            t=q[q.method==m];ax.plot(t.frame,t.pred_count,'.-',label=m)
        ax.plot(t.frame,t.true_count,'k--',label='TRA');ax.set(title='Sekans '+s,ylabel='Çekirdek sayısı',xlabel='Kare');ax.legend()
    figure('test_count_curves.png')
    return co,bounds,pd.DataFrame(track_rows)

def metrics_table(pred):
    rows=[]
    for k,q in pred.groupby(['method','experiment','split','unit']):
        rows.append(dict(zip(['method','experiment','split','unit'],k),dimension=int(q.dimension.iloc[0]),**metrics(q)))
    return pd.DataFrame(rows)
def analysis_figures(cells,selection,metricsdf,pred):
    for m in ['A','B']:
        tr=cells[(cells.method==m)&(cells.split=='train')]
        fig,axs=plt.subplots(2,3,figsize=(12,6))
        for j,c in enumerate(['mean','area','contrast']):
            for s,col in [('01','#2171b5'),('02','#d95f0e')]:
                axs[0,j].hist(tr.loc[tr.sequence==s,c].dropna(),bins=25,alpha=.5,label=s,color=col)
            axs[0,j].set_title(c);axs[0,j].legend()
            axs[1,j].boxplot([tr.loc[tr.sequence==s,c].dropna() for s in ['01','02']],tick_labels=['01','02']);axs[1,j].set_title(c)
        figure(f'distributions_{m}.png')
        fig,ax=plt.subplots(figsize=(6,5))
        for s,c in [('01','#2171b5'),('02','#d95f0e')]:
            q=tr[tr.sequence==s];ax.scatter(q['mean'],q.area,s=7,alpha=.35,label=s,color=c)
        ax.set(xlabel='Ortalama yoğunluk',ylabel='Alan (px²)');ax.legend();figure(f'scatter_{m}.png')
        corr=tr[FEATURES].corr(method='spearman')
        fig,ax=plt.subplots(figsize=(10,8));im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1);ax.set_xticks(range(24),FEATURES,rotation=90,fontsize=7);ax.set_yticks(range(24),FEATURES,fontsize=7);fig.colorbar(im);figure(f'correlation_{m}.png')
        q=selection[(selection.method==m)&(selection.scope=='cell_raw')].sort_values('fisher',ascending=False).head(10)
        fig,ax=plt.subplots(figsize=(7,4));ax.barh(q.feature[::-1],q.fisher[::-1]);ax.set_xlabel('Fisher puanı');figure(f'ranking_{m}.png')
        q=pred[(pred.method==m)&(pred.experiment=='D07')&(pred.split=='test')&(pred.prediction!=pred.label)]
        if len(q):
            r=q.iloc[0];x=read(paths(r.sequence,int(r.frame))[0]);_,lab=load_obj(m,r.sequence,int(r.frame));mask=lab==r.cell_id
            coords=np.argwhere(mask);a,b=coords.min(0);c,d=coords.max(0)+1
            sl=np.s_[max(0,a-15):c+15,max(0,b-15):d+15]
            fig,axs=plt.subplots(1,2,figsize=(6,3));axs[0].imshow(x[sl],cmap='gray');axs[1].imshow(mask[sl],cmap='gray');axs[0].set_title('Ham kırpım');axs[1].set_title(f'Gerçek {r.label} / Tahmin {r.prediction}')
            for ax in axs:ax.axis('off')
            figure(f'wrong_{m}.png')
    fig,axs=plt.subplots(2,6,figsize=(15,5))
    for a,m in zip(axs,['A','B']):
        for ax,exp in zip(a,['D06','D07','D12','D14','D15','D16']):
            row=metricsdf[(metricsdf.method==m)&(metricsdf.experiment==exp)&(metricsdf.split=='test')].iloc[0]
            mat=np.array([[row.TN,row.FP,row.no_decision_0],[row.FN,row.TP,row.no_decision_1]])
            ax.imshow(mat,cmap='Blues',vmin=0);ax.set(xticks=[0,1,2],xticklabels=['0','1','Yok'],yticks=[0,1],title=f'{m}-{exp}')
            for i,j in itertools.product(range(2),range(3)):ax.text(j,i,int(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()*.55 and mat.max()>0 else 'black',fontsize=8)
    figure('confusion_matrices.png')

def evaluate(first_commit,github_url):
    """Call AFTER prediction commit. The user supplies the actual commit hash."""
    if not first_commit or len(first_commit)<7:raise ValueError('İlk gerçek Git commit kimliğini giriniz.')
    import re
    if not re.fullmatch('[0-9a-fA-F]{7,40}',first_commit):raise ValueError('Geçerli Git commit hash giriniz.')
    manifest=json.loads((OUT/'lock_manifest.json').read_text())
    assert lock_hashes(manifest.keys())==manifest,'Kilit dosyası değişmiş'
    d=load('split.csv');seg=load('mask_records.csv');cells=load('cells.csv');pred=load('predictions.csv');sel=load('selection.csv')
    met=metrics_table(pred);assert len(met)==64;save(met,'metrics.csv')
    co,bound,tracks=segmentation_evaluation(d,seg,cells)
    pre=load('preprocess_predictions.csv');raw=pred[pred.experiment=='D07'].assign(variant='raw');pre=pd.concat([raw,pre],ignore_index=True)
    control=[]
    for k,q in pre.groupby(['method','variant','split']):
        control.append(dict(zip(['method','variant','split'],k),**metrics(q)))
    save(pd.DataFrame(control),'preprocessing_control.csv')
    visual=load('visual_key_private.csv').merge(load('visual_guesses.csv'),on='visual_id')
    for m in ['A','B']:
        q=pred[(pred.method==m)&(pred.experiment=='D12')&(pred.split=='val')][['sequence','frame','prediction']]
        visual=visual.merge(q.rename(columns={'prediction':m+'_D12'}),on=['sequence','frame'],how='left')
    save(visual,'visual_control.csv')
    # B2: common GT matched objects (bonus); B1 not applicable: no fully annotated test frames.
    if len(bound):
        q=bound[bound.split=='test'][['method','sequence','frame','gt_id','cell_id']]
        q=q.merge(pred[(pred.experiment=='D07')&(pred.split=='test')][['method','sequence','frame','cell_id','label','prediction']],on=['method','sequence','frame','cell_id'])
        a=q[q.method=='A'].merge(q[q.method=='B'],on=['sequence','frame','gt_id'],suffixes=('_A','_B'))
        a['correct_A']=a.label_A==a.prediction_A;a['correct_B']=a.label_B==a.prediction_B
        save(a,'bonus_B2_common.csv')
        summary=[]
        for m in ['A','B']:
            for name,q0 in [('all',pred[(pred.method==m)&(pred.experiment=='D07')&(pred.split=='test')]),('common',a.rename(columns={'label_'+m:'label','prediction_'+m:'prediction'}))]:
                summary.append(dict(method=m,subset=name,**metrics(q0)))
        save(pd.DataFrame(summary),'bonus_B2_summary.csv')
    # B4 recurring tracks; reuse locked D07 predictions, never refit.
    tr=tracks.merge(pred[(pred.experiment=='D07')&(pred.split=='test')][['method','sequence','frame','cell_id','label','prediction']],on=['method','sequence','frame','cell_id'])
    train_ids={(m,s):set(q.track_id) for (m,s),q in tracks[tracks.split=='train'].groupby(['method','sequence'])}
    tr['seen_train']=[tid in train_ids.get((m,s),set()) for m,s,tid in zip(tr.method,tr.sequence,tr.track_id)]
    save(tr,'bonus_B4_tracks.csv')
    b4=[]
    for m,q in tr.groupby('method'):
        for name,v in [('all_matched',q),('unseen_tracks',q[~q.seen_train])]:b4.append(dict(method=m,subset=name,**metrics(v)))
    save(pd.DataFrame(b4),'bonus_B4_summary.csv')
    b4audit=[]
    for (m,s,sp),q in tracks.groupby(['method','sequence','split']):
        n=int(seg[(seg.method==m)&(seg.sequence==s)&(seg.split==sp)].pred_count.sum())
        t=int(d[(d.sequence==s)&(d.split==sp)].tra_count.sum())
        unique=set(q.track_id); seen=train_ids.get((m,s),set())
        b4audit.append(dict(method=m,sequence=s,split=sp,predicted_objects=n,TRA_objects=t,matched=len(q),unmatched_pred=n-len(q),unmatched_TRA=t-len(q),unique_tracks=len(unique),seen_train=len(unique&seen),seen_fraction=ratio(len(unique&seen),len(unique))))
    save(pd.DataFrame(b4audit),'bonus_B4_audit.csv')
    # B3 background: independent exploratory nearest-centroid experiments.
    bonus=[]
    for r in d[d.split!='buffer'].itertuples():
        s,i=r.sequence,r.frame;x=read(paths(s,i)[0]);_,a=load_obj('A',s,i);_,b=load_obj('B',s,i)
        mask=~binary_dilation((a>0)|(b>0),disk(3));base=dict(sequence=s,frame=i,split=r.split,label=r.label)
        bonus.append({**base,'method':'whole','v0':x.mean()})
        bonus.append({**base,'method':'background',**{'v'+str(j):v for j,v in enumerate(intensity(x[mask],d[d.split=='train'].minimum.min(),d[d.split=='train'].maximum.max()))}})
        for m in ['A','B']:
            q=cells[(cells.method==m)&(cells.sequence==s)&(cells.frame==i)]
            bonus.append({**base,'method':'cell_'+m,'v0':q['mean'].mean()})
    bg=pd.DataFrame(bonus);bpred=[];bmodels=[]
    for m,q in bg.groupby('method'):
        cols=['v'+str(i) for i in range(8 if m=='background' else 1)]
        train=q[(q.split=='train')&q.v0.notna()];query=q[(q.split!='train')&q.v0.notna()]
        fit=fit_transform(train,cols,'B3',m)
        p=predict_table(train,query,cols,fit,'B3','frame',bmodels)
        empty=q[(q.split!='train')&q.v0.isna()][['method','sequence','frame','split','label']].assign(prediction=-1,experiment='B3',unit='frame',dimension=len(fit['valid']))
        bpred.append(pd.concat([p,empty],ignore_index=True))
    bpred=pd.concat(bpred,ignore_index=True);save(bpred,'bonus_B3_predictions.csv');save(metrics_table(bpred),'bonus_B3_metrics.csv')
    analysis_figures(cells,sel,met,pred)
    (OUT/'delivery.json').write_text(json.dumps({'first_commit':first_commit,'github_url':github_url,'second_commit':None},indent=2))
    # Public package contains numerical outputs only, not images/masks or model weights.
    files=[p for p in OUT.glob('*.csv') if p.name!='visual_key_private.csv']
    files += [OUT/'config.json',OUT/'lock_manifest.json',OUT/'delivery.json']
    with zipfile.ZipFile('02_evaluation_public.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.name)
    print('Metrikler hesaplandı. İkinci commit için 02_evaluation_public.zip.')
    return met
