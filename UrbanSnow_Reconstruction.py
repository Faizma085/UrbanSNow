from pathlib import Path
import json, hashlib, zipfile, time, gc, platform, traceback, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HOME = Path.cwd()
BASE = HOME / "UrbanSnow_Regional_2017_2025"
REPAIR = HOME / "UrbanSnow_Regional_2024_QC"
USE_REPAIRED_2024 = True
OUT = HOME / "UrbanSnow_Novel_V4_Full"
REFERENCE = HOME/"UrbanSnow_Independent_Reference.csv"
RUN_TRAIN = True
RUN_MAPS = True
RUN_GAP_TESTS = True
RUN_SENSOR_HOLDOUT = True
RUN_PROVINCE_HOLDOUT = True
RUN_STATION_TEST = True
PILOT = False
if PILOT: OUT = OUT.with_name(OUT.name + "_PILOT")
CITIES = ("Harbin","Qiqihar","Daqing","Jiamusi","Mudanjiang","Changchun","Jilin","Siping","Shenyang","Fushun","Anshan","Dalian")
PROVINCES = {"Heilongjiang":CITIES[:5],"Jilin":CITIES[5:8],"Liaoning":CITIES[8:]}
YEARS = tuple(range(2017,2025))
TRAIN = tuple(range(2017,2022)); VAL=(2022,); TEST=(2023,2024)
SEEDS=(17,41,83)
PATCH=16; HALO=2; PATCHES=12; EVAL_PATCHES=20
HIDDEN=24; EPOCHS=8; BPTT=28
LR=.0015; PATIENCE=3; TRAIN_GAP_MAX=30
THRESHOLDS=(.4,.5,.6); RUNLEN=3; GAPS=(7,14,30); GAP_STARTS=(90,145)
OBS_MIN=.5; MIN_BRACKET_OBS=3; MAX_BRACKET=14
MAX_CORRECTION_MM=3.

def dates(y): return pd.date_range(f"{y}-10-01",f"{y+1}-04-30")
def base(y):return REPAIR if USE_REPAIRED_2024 and y==2024 else BASE
def paths(c,y):return base(y)/"cache"/c/str(y),base(y)/"regional_100m"/c/str(y)
def split(y):return "train" if y in TRAIN else "validation" if y in VAL else "retrospective_test"
def stable(*s):return int(hashlib.sha256("/".join(map(str,s)).encode()).hexdigest()[:8],16)
def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix(".partial");t.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8");t.replace(path)
def csv(path,data,columns=None):
    path.parent.mkdir(parents=True,exist_ok=True);p=path.with_suffix(".partial")
    pd.DataFrame(data,columns=columns).to_csv(p,index=False,encoding="utf-8-sig");p.replace(path)
def stat_sig(p):
    z=p.stat();return [str(p),z.st_size,z.st_mtime_ns]
def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for v in iter(lambda:f.read(1024*1024),b""):h.update(v)
    return h.hexdigest()
def signature(c,y):
    cd,md=paths(c,y)
    return [stat_sig(p) for p in [cd/"DONE.json",cd/"static.npz",md/"DONE.json",md/"prior.tif",md/"analysis.tif",md/"season.tif"]+[cd/f"{m}.npz" for m in dates(y).strftime("%Y%m").unique()]]
def preflight():
    if not (REPAIR/"repair_protocol.json").is_file():raise FileNotFoundError("Automatic 2024 repair did not finish.")
    bad=[]
    for c in CITIES:
        for y in YEARS:
            try:signature(c,y)
            except Exception as e:bad.append(dict(city=c,winter=y,error=str(e)))
    if bad:csv(OUT/"missing_inputs.csv",bad);raise RuntimeError(f"Missing city-winter inputs: {len(bad)}. See missing_inputs.csv")
    print("Preflight: all 96 city-winters available.")

def timing(scores,threshold=.5,run=3):
    a=np.asarray(scores)
    if a.ndim!=2:raise ValueError("timing expects time x cells")
    T,N=a.shape; valid=np.isfinite(a).all(0); positive=(a>=threshold)&np.isfinite(a)
    onset=np.full(N,np.nan);last=np.full(N,-1,int);consec=np.zeros(N,int)
    for t in range(T):
        consec=np.where(positive[t],consec+1,0)
        new=(consec>=run)&np.isnan(onset)&valid
        onset[new]=t-run+1
        last=np.where(positive[t],t,last)
    sustained=np.isfinite(onset)
    left=valid&sustained&(onset==0)
    right=valid&sustained&((T-1-last)<run)
    disp=np.where(valid&sustained&~right,last+1,np.nan)
    days=np.where(valid,positive.sum(0),np.nan)
    return dict(snow_days=days,onset=onset,disappearance=disp,left_censored=np.where(valid,left,np.nan),
                right_censored=np.where(valid,right,np.nan),no_sustained_snow=np.where(valid,~sustained,np.nan))
def brackets(v,w,threshold=.5,maxwidth=MAX_BRACKET):
    v=np.asarray(v);w=np.asarray(w)
    T,N=v.shape; valid=(w>=OBS_MIN)&np.isfinite(v)&(v>=0)&(v<=1)
    pos=valid&(v>=threshold);neg=valid&(v<threshold)
    t=np.arange(T)[:,None];last=np.max(np.where(pos,t,-1),0)
    first=np.min(np.where(neg&(t>last),t,T),0)
    before=(pos&(t<=last)&(t>=last-20)).sum(0)
    after=(neg&(t>=first)&(t<=first+20)).sum(0)
    end=valid[max(0,T-7):].any(0)
    ok=(last>=0)&(first<T)&(first-last<=maxwidth)&(before>=MIN_BRACKET_OBS)&(after>=MIN_BRACKET_OBS)&end
    return np.where(ok,last+1,np.nan),np.where(ok,first,np.nan)
def interval_error(pred,lo,hi):
    pred,lo,hi=np.broadcast_arrays(pred,lo,hi)
    return np.where(np.isfinite(pred)&np.isfinite(lo)&np.isfinite(hi),np.maximum(np.maximum(lo-pred,pred-hi),0),np.nan)
def fusion(o,mode="both"):
    a=np.asarray(o,dtype=np.float32)
    v1,w1,v2,w2=np.moveaxis(a,-1,0)
    w1=np.where(np.isfinite(v1)&(v1>=0)&(v1<=1)&np.isfinite(w1)&(w1>=OBS_MIN)&(w1<=1),w1,0)
    w2=np.where(np.isfinite(v2)&(v2>=0)&(v2<=1)&np.isfinite(w2)&(w2>=OBS_MIN)&(w2<=1),w2,0)
    if mode=="only_S2":w2=np.zeros_like(w2)
    if mode=="only_Landsat":w1=np.zeros_like(w1)
    if mode not in ("both","only_S2","only_Landsat"):raise ValueError(mode)
    den=w1+w2;v=(np.where(w1>0,v1,0)*w1+np.where(w2>0,v2,0)*w2)/np.maximum(den,1e-8)
    return v,np.maximum(w1,w2)
def summarize_terms(ref,pred,weight):
    valid=(weight>0)&np.isfinite(weight)&np.isfinite(ref)&np.isfinite(pred)
    if not valid.any():return dict(n=0,weight=0.,sse=0.,sae=0.,bias=0.)
    e=pred[valid].astype(float)-ref[valid].astype(float);w=weight[valid].astype(float)
    return dict(n=int(valid.sum()),weight=float(w.sum()),sse=float(np.dot(w,e*e)),sae=float(np.dot(w,np.abs(e))),bias=float(np.dot(w,e)))
def pool(df,keys):
    if df.empty:return pd.DataFrame()
    out=df.groupby(keys,dropna=False,as_index=False)[["n","weight","sse","sae","bias"]].sum()
    w=out.weight.where(out.weight>0)
    out["RMSE_pp"]=100*np.sqrt(out.sse/w);out["MAE_pp"]=100*out.sae/w;out["bias_pp"]=100*out.bias/w
    return out

STATIC_IDX=[0,1,7,8,9,17,20,23,27]
STATIC_SCALE=np.array([1,1,50,1000,30,1,1,1,1],"float32")
MET_SCALE=np.array([20,10,20,20,20,100,10,10,20,20,20],"float32")
SAT_SCALE=np.array([1,1,30,30,30,30],"float32")
def read_band(ds,name,idx=None):
    i=ds.descriptions.index(name)+1
    v=ds.read(i,masked=True).astype("float32").filled(np.nan)
    v=v*ds.scales[i-1]+ds.offsets[i-1]
    return v if idx is None else v.ravel()[idx]
def static_data(c,y):
    import rasterio as rio
    cd,md=paths(c,y)
    with np.load(cd/"static.npz",allow_pickle=False) as a:
        st=a["static"].astype("float32");ids=a["ids"].astype("int64");area=a["area"].astype("float32")
    with rio.open(md/"prior.tif") as ds:
        if not ds.crs or not ds.crs.is_projected or not np.allclose(ds.res,[100,100]):raise ValueError("Expected 100 m projected grid")
        if list(ds.descriptions)!=[d.strftime("%Y%m%d")+"_prior" for d in dates(y)]:raise ValueError("Incorrect prior date bands")
        shape=ds.shape;profile=ds.profile.copy()
    if st.shape!=(len(ids),68) or len(area)!=len(ids) or len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=np.prod(shape)):raise ValueError("Unexpected V3 cache schema")
    ix=np.full(np.prod(shape),-1,int);ix[ids]=np.arange(len(ids));ix=ix.reshape(shape)
    return st,ids,area,ix,profile
def gather(a,indices):return a[np.maximum(indices,0)]
def features(a,scale):
    a=np.asarray(a,np.float32);mask=np.isfinite(a)
    return np.concatenate([np.where(mask,np.clip(a/scale,-8,8),0),mask.astype(np.float32)],axis=-1)
def patch_index(ix,count,seed):
    rng=np.random.default_rng(seed);H,W=ix.shape
    if H<PATCH or W<PATCH:raise ValueError("Grid smaller than patch")
    candidates=[]
    stride=PATCH-2*HALO
    for r in range(0,H-PATCH+1,stride):
        for c in range(0,W-PATCH+1,stride):
            a=ix[r:r+PATCH,c:c+PATCH]
            if np.mean(a[HALO:-HALO,HALO:-HALO]>=0)>=.35:candidates.append((r,c))
    if not candidates:raise ValueError("No land-rich patches")
    perm=rng.permutation(len(candidates))[:min(count,len(candidates))]
    return np.stack([ix[r:r+PATCH,c:c+PATCH] for k in perm for r,c in [candidates[k]]])
def prepare_patch(c,y,kind):
    p=OUT/"patch_cache"/kind/c/f"{y}.npz";p.parent.mkdir(parents=True,exist_ok=True);meta=p.with_suffix(".json")
    sig=signature(c,y);key=dict(signature=sig,kind=kind,patch=PATCH,halo=HALO,count=PATCHES if kind=="training" else EVAL_PATCHES)
    if p.exists() and meta.exists():
        if json.loads(meta.read_text())!=key:raise RuntimeError(f"Patch inputs changed: {p}; choose a fresh OUT")
        return p
    st,ids,area,ix,prof=static_data(c,y);ind=patch_index(ix,key["count"],stable(c,y,kind))
    mask=ind>=0;core=np.zeros_like(mask);core[:,HALO:-HALO,HALO:-HALO]=True;core &= mask
    stat=gather(st[:,STATIC_IDX],ind);ar=np.where(mask,gather(area,ind),0)
    cd,_=paths(c,y);b={k:[] for k in ("met","sat","obs","era")}
    for m in dates(y).strftime("%Y%m").unique():
        with np.load(cd/f"{m}.npz",allow_pickle=False) as a:
            for k in b:
                v=a[k]
                if v.shape[1]!=len(ids):raise ValueError(f"{c}/{y}/{m}: {k} registration")
                b[k].append(v[:,np.maximum(ind,0)].astype("float16"))
    data={k:np.concatenate(v,axis=0) for k,v in b.items()}
    T=len(dates(y))
    if any(v.shape[0]!=T for v in data.values()) or data["met"].shape[-1]!=11 or data["sat"].shape[-1]!=6 or data["obs"].shape[-1]!=4 or data["era"].shape[-1]!=4:raise ValueError("Unexpected monthly cache dimensions")
    if not np.isfinite(data["met"][...,:3][:,mask]).all():raise ValueError("Required forcing missing on land")
    tmp=p.with_suffix(".partial")
    with tmp.open("wb") as f:np.savez_compressed(f,**data,static=stat,mask=mask,core=core,area=ar,indices=ind)
    tmp.replace(p);atomic_json(meta,key)
    return p
def patch_data(c,y,kind):
    with np.load(prepare_patch(c,y,kind),allow_pickle=False) as q:return {k:q[k] for k in q.files}

import torch
from torch import nn
import torch.nn.functional as F
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(min(8, __import__("os").cpu_count() or 1))
def tensor(a):return torch.as_tensor(a,device=DEVICE,dtype=torch.float32)
def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def neighborhood(prev,mask):
    def pool(x,k):return F.avg_pool2d(x[:,None],k,stride=1,padding=k//2,count_include_pad=True)[:,0]
    return torch.stack([pool(prev*mask,k)/pool(mask,k).clamp_min(.0001) for k in (3,5)],-1)
def detach(state):return tuple(x.detach() for x in state)
def initial(mask):
    z=torch.zeros_like(mask)
    return z,torch.zeros((*mask.shape,HIDDEN),device=DEVICE),z,torch.full_like(z,30.)
class SnowNet(nn.Module):
    def __init__(self,variant):
        super().__init__();self.variant=variant
        self.gru=nn.GRUCell(18+22+12+5,HIDDEN)
        self.param=nn.Linear(HIDDEN,4);self.direct=nn.Linear(HIDDEN,1)
        self.scale_logit=nn.Parameter(torch.tensor(-2.01))
    def step(self,st,met,sat,mraw,mask,state,obs,coverage):
        storage,h,prev,age=state
        neigh=neighborhood(prev,mask) if self.variant!="no_spatial" else torch.zeros((*mask.shape,2),device=DEVICE)
        ar=torch.stack([torch.log1p(storage.clamp_min(0))/5,prev,age.clamp(max=60)/60],-1)
        x=torch.cat([st,met,sat,ar,neigh],-1)
        h=self.gru(x.reshape(-1,x.shape[-1]),h.reshape(-1,HIDDEN)).reshape(*mask.shape,HIDDEN)*mask[...,None]
        params=torch.sigmoid(self.param(h))
        if self.variant=="unconstrained_GRU":
            prior=torch.sigmoid(self.direct(h)[...,0])*mask
            gain=.95*params[...,3]
            post=(prior+gain*coverage*(obs-prior)).clamp(0,1)*mask
            store=torch.zeros_like(prior);a=m=inc=torch.zeros_like(prior)
        else:
            retention=params[...,0];ddf=0.1+5.9*params[...,1];rad=.30*params[...,2]
            scale=1.+29.*torch.sigmoid(self.scale_logit);gain=.95*params[...,3]
            sf=mraw[...,1].clamp_min(0);sw=mraw[...,2].clamp_min(0)
            pdd=torch.where(torch.isfinite(mraw[...,3]),mraw[...,3].clamp_min(0),mraw[...,0].clamp_min(0))
            a=retention*sf*mask
            m=torch.minimum(storage+a,(ddf*pdd+rad*sw/.334).clamp_min(0))*mask
            left=(storage+a-m).clamp_min(0)*mask
            prior=(-torch.expm1(-left/scale))*mask
            desired=-scale*torch.log1p(-obs.clamp(0,.99999))
            inc0=(gain*coverage*(desired-left)).clamp(-MAX_CORRECTION_MM,MAX_CORRECTION_MM)
            store=(left+inc0).clamp_min(0)*mask;inc=store-left
            post=(-torch.expm1(-store/scale))*mask
        nextage=torch.where(coverage>0,torch.zeros_like(age),age+1)*mask
        return (store,h,post,nextage),(prior,post,a,m,inc,store)
class FrozenPhysics:
    def __init__(self,p):self.p=tensor(p)
    def step(self,st,met,sat,mraw,mask,state,obs,coverage):
        storage,h,prev,age=state;eta,pen,ddf,urban,kappa,scale,gain=self.p
        built=st[...,1].clamp(0,1)
        a=mraw[...,1].clamp_min(0)*eta*(1-pen*built)*mask
        m=torch.minimum(storage+a,ddf*(1+urban*built)*mraw[...,0].clamp_min(0)+kappa*mraw[...,2].clamp_min(0)/.334)*mask
        left=(storage+a-m).clamp_min(0)*mask;prior=-torch.expm1(-left/scale)
        observed=prior+gain*coverage*(obs-prior)
        desired=-scale*torch.log1p(-observed.clamp(0,.99999))
        inc0=torch.where(coverage>0,(desired-left).clamp(-3,3),0.)
        store=(left+inc0).clamp_min(0)*mask;inc=store-left
        post=(-torch.expm1(-store/scale))*mask
        nextage=torch.where(coverage>0,torch.zeros_like(age),age+1)*mask
        return (store,h,post,nextage),(prior,post,a,m,inc,store)
def physics_params(name="regional_full"):
    p=json.loads((BASE/"models"/name/"physics.json").read_text())["parameters"]
    if len(p)!=7:raise ValueError("Unexpected frozen physical parameter vector")
    return p
def specs():
    train_c=CITIES[:2] if PILOT else CITIES
    z=[dict(name="hybrid",variant="hybrid",mode="both",cities=train_c,seeds=(17,) if PILOT else SEEDS)]
    if not PILOT:
        z += [dict(name=v,variant=v,mode="both",cities=CITIES,seeds=(17,)) for v in ("no_spatial","unconstrained_GRU")]
        if RUN_SENSOR_HOLDOUT:z += [dict(name="winter_S2_only",variant="hybrid",mode="only_S2",cities=CITIES,seeds=(17,)),dict(name="winter_Landsat_only",variant="hybrid",mode="only_Landsat",cities=CITIES,seeds=(17,))]
        if RUN_PROVINCE_HOLDOUT:
            z += [dict(name=f"holdout_{p}",variant="hybrid",mode="both",cities=tuple(c for c in CITIES if c not in cc),seeds=(17,)) for p,cc in PROVINCES.items()]
    return z
def folder(spec,seed):return OUT/"models"/spec["name"]/str(seed)
def save_checkpoint(path,model,info):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix(".partial");torch.save({"model":model.state_dict(),"info":info},t);t.replace(path)
def load_network(spec,seed):
    p=folder(spec,seed)/"best.pt"
    if not p.exists() or not (p.parent/"DONE.json").exists():raise FileNotFoundError(f"Incomplete training: {p}")
    rec=json.loads((p.parent/"DONE.json").read_text())
    if rec["sha256"]!=hash_file(p):raise ValueError(f"Checkpoint checksum mismatch: {p}")
    model=SnowNet(spec["variant"]).to(DEVICE)
    try:ck=torch.load(p,map_location=DEVICE,weights_only=True)
    except TypeError:ck=torch.load(p,map_location=DEVICE)
    model.load_state_dict(ck["model"]);model.eval();return model
def day_tensors(m,s):
    m=np.asarray(m,np.float32);s=np.asarray(s,np.float32)
    return tensor(features(m,MET_SCALE)),tensor(features(s,SAT_SCALE)),tensor(m)
def train_mask(T,rng):
    a=np.zeros(T,bool)
    for k in range(2):
        length=int(rng.integers(7,TRAIN_GAP_MAX+1));start=int(rng.integers(15,max(16,T-length)))
        a[start:start+length]=True
    a |= rng.random(T)<.1
    return a
def path_loss(model,pack,mode,missing,opt=None,score_gap_only=False):
    mask=tensor(pack["mask"]);core=tensor(pack["core"]);area=tensor(pack["area"])*core
    st=tensor(features(pack["static"],STATIC_SCALE));state=initial(mask)
    target,cov=fusion(pack["obs"],mode);T=len(target)
    raw=pack["obs"].astype(np.float32)
    n=0.;ss=0.;losses=[];tot=0.;prev_prior=None
    for t in range(T):
        mt,sa,mraw=day_tensors(pack["met"][t],np.full_like(pack["sat"][t],np.nan) if missing[t] else pack["sat"][t])
        v=tensor(target[t]);w=tensor(cov[t])*mask;use=torch.zeros_like(w) if missing[t] else w
        state,(prior,post,a,m,inc,store)=model.step(st,mt,sa,mraw,mask,state,torch.where(use>0,v,torch.zeros_like(v)),use)
        wt=w*area;sumw=wt.sum();err=(prior-v).square()
        l=(err*wt).sum()*(1.5 if missing[t] else 1.)
        if prev_prior is not None:
            channels=(0,2) if mode=="both" else ((0,) if mode=="only_S2" else (2,))
            for j in channels:
                prevv=raw[t-1,...,j];currv=raw[t,...,j]
                prew=raw[t-1,...,j+1];curw=raw[t,...,j+1]
                good=np.isfinite(prevv)&np.isfinite(currv)&(prevv>=0)&(prevv<=1)&(currv>=0)&(currv<=1)&(prew>=OBS_MIN)&(curw>=OBS_MIN)&(prew<=1)&(curw<=1)
                ww=tensor(np.where(good,np.minimum(prew,curw),0))*area
                delta=tensor(np.where(good,currv-prevv,0))
                l=l+.10*(ww*((prior-prev_prior)-delta).square()).sum()
        if model.variant!="unconstrained_GRU":l=l+.001*(wt*inc.abs()/MAX_CORRECTION_MM).sum()
        losses.append(l);tot+=float(sumw.detach().cpu())
        if not score_gap_only or missing[t]:ss+=float((err*wt).sum().detach().cpu());n+=float(sumw.detach().cpu())
        prev_prior=prior
        if (t+1)%BPTT==0 or t+1==T:
            if opt is not None and tot>0:
                opt.zero_grad(set_to_none=True);(torch.stack(losses).sum()/tot).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            losses=[];tot=0.;state=detach(state);prev_prior=prev_prior.detach()
    return ss,n
@torch.no_grad()
def validate_model(model,spec):
    terms=[]
    for c in spec["cities"]:
        for y in VAL:
            pack=patch_data(c,y,"evaluation");T=len(pack["met"])
            for sc in ("normal","gap14"):
                miss=np.zeros(T,bool)
                if sc=="gap14":miss[100:114]=True
                s,n=path_loss(model,pack,spec["mode"],miss,score_gap_only=(sc=="gap14"))
                if n>0:terms.append((s/n,sc))
    return float(np.mean([np.mean([s for s,k in terms if k==sc]) for sc in ("normal","gap14") if any(k==sc for s,k in terms)])) if terms else np.nan
def train_one(spec,s):
    p=folder(spec,s);p.mkdir(parents=True,exist_ok=True)
    if (p/"DONE.json").exists():
        load_network(spec,s);print("Resume completed model",spec["name"],s,flush=True);return
    seed_all(s);model=SnowNet(spec["variant"]).to(DEVICE);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    best=np.inf;wait=0;rows=[]
    trainkeys=[(c,y) for c in spec["cities"] for y in TRAIN]
    if PILOT:trainkeys=trainkeys[:2]
    for e in range(1,(1 if PILOT else EPOCHS)+1):
        model.train();rng=np.random.default_rng(s+e);allloss=[]
        for i in rng.permutation(len(trainkeys)):
            c,y=trainkeys[i];print(f"Training {spec['name']} seed {s} epoch {e}: {c} {y}",flush=True);pack=patch_data(c,y,"training")
            ss,n=path_loss(model,pack,spec["mode"],train_mask(len(pack["met"]),rng),opt)
            if n>0:allloss.append(ss/n)
        model.eval();val=validate_model(model,spec)
        if not np.isfinite(val) or not allloss:raise ValueError("No validation/training optical support")
        rows.append(dict(experiment=spec["name"],seed=s,epoch=e,train_RMSE_pp=100*np.sqrt(np.mean(allloss)),validation_RMSE_pp=100*np.sqrt(val)))
        csv(p/"fit.csv",rows);print(rows[-1],flush=True)
        if val<best-1e-8:
            best=val;wait=0;save_checkpoint(p/"best.pt",model,dict(epoch=e,validation_mse=val,variant=spec["variant"],mode=spec["mode"]))
        else:
            wait+=1
            if wait>=PATIENCE:break
    atomic_json(p/"DONE.json",dict(sha256=hash_file(p/"best.pt"),best=best,epochs=len(rows)))
    del model;gc.collect()
    if DEVICE.type=="cuda":torch.cuda.empty_cache()

def profile_for(prof,count,dtype="float32",nodata=-9999):
    prof=prof.copy();prof.update(driver="GTiff",dtype=dtype,count=count,nodata=nodata,compress="deflate",predictor=3 if dtype=="float32" else 2,tiled=True,blockxsize=128,blockysize=128,BIGTIFF="IF_SAFER")
    prof.pop("photometric",None);prof.pop("scale",None);prof.pop("offset",None)
    return prof
def canvas(v,ids,shape,nodata=-9999):
    a=np.full(np.prod(shape),nodata,np.float32);a[ids]=np.where(np.isfinite(v),v,nodata);return a.reshape(shape)
def full_day(v,ix):
    return v[np.maximum(ix,0)][None,...]
def numpy_land(t,ids):
    return t.detach().cpu().numpy().reshape(-1)[ids]
def score_common(ref,wt,methods):
    ok=np.isfinite(ref)&(wt>0)
    for p in methods.values():ok &= np.isfinite(p)&(p>=0)&(p<=1)
    return {k:summarize_terms(ref,p,np.where(ok,wt,0)) for k,p in methods.items()}
def season_bands(member_prior,member_post):
    P=np.mean(member_post,axis=0);bands={}
    for th in THRESHOLDS:
        a=timing(P,th,RUNLEN);s=f"{th:.1f}".replace(".","")
        for k,v in a.items():bands[k+("_"+s if th!=.5 else "")]=v
    for name in ("onset","disappearance","snow_days"):
        vals=np.stack([timing(m,.5,RUNLEN)[name] for m in member_post])
        n=np.isfinite(vals).sum(0);mean=np.nansum(vals,axis=0)/np.maximum(n,1)
        var=np.nansum((vals-mean)**2,axis=0)/np.maximum(n-1,1)
        bands[name+"_ensemble_sd_days"]=np.where(n>=2,np.sqrt(var),np.nan)
        bands[name+"_ensemble_valid_members"]=n
    bands["mean_score"]=P.mean(0);bands["score_ensemble_sd"]=member_post.std(0).mean(0)
    for k,v in timing(np.mean(member_prior,axis=0),.5,RUNLEN).items():bands["preupdate_"+k]=v
    bands["snow_days_threshold_range"]=bands["snow_days_04"]-bands["snow_days_06"]
    bands["disappearance_threshold_range"]=np.where(np.isfinite(bands["disappearance_04"])&np.isfinite(bands["disappearance_06"]),np.abs(bands["disappearance_04"]-bands["disappearance_06"]),np.nan)
    return bands

@torch.no_grad()
def reconstruct(c,y,sp):
    import rasterio as rio
    from contextlib import ExitStack
    cd,md=paths(c,y);p=OUT/"regional_100m"/c/str(y);p.mkdir(parents=True,exist_ok=True)
    mark=p/"DONE.json";sig=dict(inputs=signature(c,y),models=[hash_file(folder(sp,s)/"best.pt") for s in sp["seeds"]])
    if mark.exists():
        if json.loads(mark.read_text())["signature"]!=sig:raise ValueError("Reconstruction sources changed")
        if not all((p/k).exists() for k in ("prior.tif","analysis.tif","spread.tif","season.tif","daily_skill.csv","phenology_summary.csv","process_daily.csv","daily_city_series.csv")):raise ValueError("Missing completed output")
        print("Resume completed maps",c,y,flush=True);return
    st,ids,area,ix,prof=static_data(c,y);shape=ix.shape;T=len(dates(y));N=len(ids)
    mask=tensor((ix>=0)[None]);stt=tensor(features(full_day(st[:,STATIC_IDX],ix),STATIC_SCALE))
    members=[load_network(sp,s) for s in sp["seeds"]];states=[initial(mask) for _ in members]
    physical=FrozenPhysics(physics_params());phys_state=initial(mask)
    daily_predict=np.full((len(members),T,N),np.nan,np.float32);daily_analysis=daily_predict.copy()
    terms=[];flux=[];daily=[];t=0
    old_daily=np.empty((T,N),np.float32)
    total_acc=np.zeros(N);total_melt=np.zeros(N);total_corr=np.zeros(N)
    with ExitStack() as stack:
        prior=stack.enter_context(rio.open(p/"prior.tif","w",**profile_for(prof,T)))
        post=stack.enter_context(rio.open(p/"analysis.tif","w",**profile_for(prof,T)))
        spread=stack.enter_context(rio.open(p/"spread.tif","w",**profile_for(prof,T)))
        old=stack.enter_context(rio.open(md/"prior.tif"))
        olda=stack.enter_context(rio.open(md/"analysis.tif"))
        if olda.shape!=old.shape or olda.transform!=old.transform or olda.crs!=old.crs or list(olda.descriptions)!=[d.strftime("%Y%m%d")+"_analysis" for d in dates(y)]:raise ValueError("Frozen V3 analysis grid/date mismatch")
        for month in dates(y).strftime("%Y%m").unique():
            print("V4 full-grid",c,y,month,flush=True)
            with np.load(cd/f"{month}.npz",allow_pickle=False) as q:
                met=q["met"];sat=q["sat"];obs=q["obs"];era=q["era"]
                for d in range(len(met)):
                    if not np.isfinite(met[d,:,:3]).all():raise ValueError("Missing required meteorological forcing")
                    target,cover=fusion(obs[d]);v=tensor(full_day(target[:,None],ix)[...,0]);w=tensor(full_day(cover[:,None],ix)[...,0])*mask
                    mt,sa,mraw=day_tensors(full_day(met[d],ix),full_day(sat[d],ix))
                    aa=[];mm=[];ii=[];stores=[]
                    for k,model in enumerate(members):
                        states[k],(pr,an,a,m,inc,store)=model.step(stt,mt,sa,mraw,mask,states[k],v,w)
                        daily_predict[k,t]=numpy_land(pr,ids);daily_analysis[k,t]=numpy_land(an,ids)
                        aa.append(numpy_land(a,ids));mm.append(numpy_land(m,ids));ii.append(numpy_land(inc,ids));stores.append(numpy_land(store,ids))
                    phys_state,(prf,_,_,_,_,_)=physical.step(stt,mt,sa,mraw,mask,phys_state,v,w)
                    day=dates(y)[t].strftime("%Y%m%d")
                    V4=daily_predict[:,t].mean(0);AN=daily_analysis[:,t].mean(0);SD=daily_analysis[:,t].std(0)
                    if not np.isfinite(V4).all() or not np.isfinite(AN).all():raise ValueError("Invalid prediction")
                    for ds,z,kind in ((prior,V4,"prior"),(post,AN,"analysis"),(spread,SD,"ensemble_sd")):
                        ds.write(canvas(z,ids,shape),t+1);ds.set_band_description(t+1,day+"_"+kind)
                    methods={"V4_preupdate":V4,"V3_frozen_preupdate":read_band(old,day+"_prior",ids),"ERA5":era[d,:,0].astype(float),"frozen_physics":numpy_land(prf,ids)}
                    old_daily[t]=read_band(olda,day+"_analysis",ids)
                    def wm(v,w=area):
                        ok=np.isfinite(v)&np.isfinite(w)&(w>0)
                        return float(np.average(v[ok],weights=w[ok])) if ok.any() else np.nan
                    daily.append(dict(city=c,winter=y,date=day,V4_prior=wm(V4),V4_analysis=wm(AN),V4_seed_spread=wm(SD),V3_prior=wm(methods["V3_frozen_preupdate"]),V3_analysis=wm(old_daily[t]),ERA5=wm(methods["ERA5"]),optical_matched=wm(target,area*cover),V4_prior_on_optical_support=wm(V4,area*cover),V3_prior_on_optical_support=wm(methods["V3_frozen_preupdate"],area*cover),optical_area_fraction=wm((cover>0).astype(float)),snowfall_mm=wm(met[d,:,1]),air_temperature_C=wm(met[d,:,0])))
                    total_acc+=np.mean(aa,axis=0);total_melt+=np.mean(mm,axis=0);total_corr+=np.mean(ii,axis=0)
                    for name,vv,ww in [("fusion",target,cover),("Sentinel2",obs[d,:,0],obs[d,:,1]),("Landsat",obs[d,:,2],obs[d,:,3])]:
                        wt=np.where((ww>=OBS_MIN)&(ww<=1)&(vv>=0)&(vv<=1),ww*area,0)
                        for method,z in score_common(vv,wt,methods).items():
                            terms.append(dict(city=c,winter=y,split=split(y),date=day,reference=name,method=method,**z))
                    mean=lambda x:float(np.average(np.mean(x,axis=0),weights=area))
                    flux.append(dict(city=c,winter=y,date=day,accumulation_latent_mm=mean(aa),melt_latent_mm=mean(mm),correction_latent_mm=mean(ii),storage_latent_mm=mean(stores)))
                    t+=1
    if t!=T:raise ValueError(f"Incomplete cache: {c} {y}")
    bands=season_bands(daily_predict,daily_analysis)
    for k,v in timing(old_daily,.5,RUNLEN).items():bands["V3_harmonized_"+k]=v
    for k in ("snow_days","disappearance"):bands["delta_"+k+"_V4_minus_V3"]=bands[k]-bands["V3_harmonized_"+k]
    bands.update(accumulation_latent_mm=total_acc,melt_latent_mm=total_melt,correction_latent_mm=total_corr)
    csv(p/"daily_city_series.csv",daily)
    with rio.open(p/"season.tif","w",**profile_for(prof,len(bands))) as ds:
        for i,(k,v) in enumerate(bands.items(),1):ds.write(canvas(v,ids,shape),i);ds.set_band_description(i,k)
    f=pd.DataFrame(flux);S=f.storage_latent_mm.to_numpy()
    f["closure_mm"]=S-np.r_[0,S[:-1]]-f.accumulation_latent_mm+f.melt_latent_mm-f.correction_latent_mm
    if np.max(np.abs(f.closure_mm))>1e-3:raise ValueError("Mass accounting check failed")
    csv(p/"process_daily.csv",f);csv(p/"daily_skill.csv",terms)
    summary=[]
    for k,v in bands.items():
        good=np.isfinite(v);summary.append(dict(city=c,winter=y,metric=k,valid_cells=int(good.sum()),valid_area_km2=area[good].sum()*.01,mean_area_weighted=float(np.average(v[good],weights=area[good])) if good.any() else np.nan))
    csv(p/"phenology_summary.csv",summary);atomic_json(mark,dict(signature=sig,days=T,cells=N))
    print("Completed maps",c,y,flush=True)
    del members,states,daily_analysis,daily_predict;gc.collect()
    if DEVICE.type=="cuda":torch.cuda.empty_cache()

@torch.no_grad()
def patch_predict(pack,models,mode,missing):
    mask=tensor(pack["mask"]);st=tensor(features(pack["static"],STATIC_SCALE))
    states=[initial(mask) for _ in models];target,cov=fusion(pack["obs"],mode);T=len(target)
    pp=[];pa=[];ages=[];pers=[]
    previous=np.full(pack["mask"].shape,np.nan,np.float32);age=np.full(pack["mask"].shape,999,np.int16)
    for t in range(T):
        mt,sa,mraw=day_tensors(pack["met"][t],np.full_like(pack["sat"][t],np.nan) if missing[t] else pack["sat"][t])
        v=tensor(target[t]);w=tensor(cov[t])*mask;use=torch.zeros_like(w) if missing[t] else w
        prs=[];ans=[]
        for k,model in enumerate(models):
            states[k],(pr,an,*_)=model.step(st,mt,sa,mraw,mask,states[k],torch.where(use>0,v,torch.zeros_like(v)),use)
            prs.append(pr.cpu().numpy());ans.append(an.cpu().numpy())
        pp.append(np.mean(prs,axis=0));pa.append(np.mean(ans,axis=0));ages.append(age.copy());pers.append(previous.copy())
        obsnow=(cov[t]>=OBS_MIN)&(~missing[t])
        previous=np.where(obsnow,target[t],previous);age=np.where(obsnow,1,np.minimum(age.astype(int)+1,999)).astype(np.int16)
    return np.array(pp),np.array(pa),np.array(ages),np.array(pers)

def timing_terms(post,ref,coverage,core,area):
    shape=post.shape;mask=core.ravel();t=post.shape[0]
    v=ref.reshape(t,-1)[:,mask];w=coverage.reshape(t,-1)[:,mask]
    lo,hi=brackets(v,w);p=timing(post.reshape(t,-1)[:,mask])["disappearance"]
    eligible=np.isfinite(lo);matched=eligible&np.isfinite(p);err=interval_error(p,lo,hi);a=area.ravel()[mask]
    return dict(eligible_brackets=int(eligible.sum()),predicted_brackets=int(matched.sum()),inside_bracket=int((matched&(err==0)).sum()),
                weight=float(a[matched].sum()),abs_distance_sum=float(np.nansum(err[matched]*a[matched])),width_sum=float(np.sum((hi[matched]-lo[matched])*a[matched])),
                exact_day_brackets=int((eligible&(lo==hi)).sum()),no_timing_prediction=int((eligible&~np.isfinite(p)).sum()))
def patch_metrics(c,y,all_specs):
    p=OUT/"evaluation"/c/str(y);p.mkdir(parents=True,exist_ok=True);marker=p/"DONE.json"
    hashes={s["name"]:[hash_file(folder(s,z)/"best.pt") for z in s["seeds"]] for s in all_specs}
    sig=dict(inputs=signature(c,y),models=hashes,run_gap=RUN_GAP_TESTS,run_sensor=RUN_SENSOR_HOLDOUT,run_province=RUN_PROVINCE_HOLDOUT)
    if marker.exists():
        if json.loads(marker.read_text())["signature"]!=sig:raise ValueError("Evaluation inputs changed")
        if not (p/"gap_scores.csv").exists() or not (p/"timing_scores.csv").exists():raise ValueError("Missing prior evaluation files")
        return
    pack=patch_data(c,y,"evaluation");core=pack["core"];area=pack["area"]*core;T=len(pack["met"])
    target,cover=fusion(pack["obs"]);weight=cover*area
    main=[s for s in all_specs if s["name"] in ("hybrid","no_spatial","unconstrained_GRU")]
    models={s["name"]:[load_network(s,z) for z in s["seeds"]] for s in main};models["frozen_physics"]=[FrozenPhysics(physics_params())];models["hybrid_seed17"]=[models["hybrid"][0]]
    rows=[];tim=[]
    if RUN_GAP_TESTS:
        scenarios=[("normal",0,0,np.zeros(T,bool))]
        for days in GAPS:
            for start in GAP_STARTS:
                miss=np.zeros(T,bool);miss[start:start+days]=True;scenarios.append(("full_satellite_blackout",days,start,miss))
        for lab,days,start,miss in scenarios:
            pr={};post={};persistence=None;age=None
            for k,net in models.items():
                pr[k],post[k],ag,ps=patch_predict(pack,net,"both",miss)
                if persistence is None:persistence=ps;age=ag
            pr["ERA5"]=pack["era"][...,0].astype(np.float32)
            for scope in ("all_methods","exclude_persistence"):
                methods=dict(pr)
                if scope=="all_methods":methods["persistence"]=persistence
                if lab=="normal":
                    bins=[("all",np.ones_like(weight,bool)),("age_0_6",age<=6),("age_7_13",(age>=7)&(age<=13)),("age_14_29",(age>=14)&(age<=29)),("age_30_plus",(age>=30)&(age<999)),("never_observed",age==999)]
                else:bins=[("blackout_only",np.broadcast_to(miss[:,None,None,None],weight.shape))]
                for tag,mask in bins:
                    for m,z in score_common(target,np.where(mask,weight,0),methods).items():
                        rows.append(dict(city=c,winter=y,experiment=lab,gap_days=days,start=start,age_bin=tag,scope=scope,method=m,reference="fusion",**z))
            if lab=="normal":
                for m,an in post.items():tim.append(dict(city=c,winter=y,experiment="normal_optical_diagnostic",method=m,reference="same_sensor_fusion",**timing_terms(an,target,cover,core,area)))
            del pr,post;gc.collect()
    for spec in all_specs:
        if spec["name"].startswith("winter_"):
            j=2 if spec["mode"]=="only_S2" else 0
            name="Landsat" if j==2 else "Sentinel2"
            ref=pack["obs"][...,j].astype(np.float32);cov=pack["obs"][...,j+1].astype(np.float32)
            w=np.where((cov>=OBS_MIN)&(cov<=1)&(ref>=0)&(ref<=1),cov*area,0)
            nets=[load_network(spec,z) for z in spec["seeds"]]
            pr,an,_,_=patch_predict(pack,nets,spec["mode"],np.zeros(T,bool))
            ph,pha,_,_=patch_predict(pack,[FrozenPhysics(physics_params("holdout_Landsat" if spec["mode"]=="only_S2" else "holdout_S2"))],spec["mode"],np.zeros(T,bool))
            for m,z in score_common(ref,w,{"V4_sensor_holdout":pr,"frozen_physics":ph,"ERA5":pack["era"][...,0].astype(float)}).items():
                rows.append(dict(city=c,winter=y,experiment=spec["name"],gap_days=0,start=0,age_bin="all",scope="common",method=m,reference=name,**z))
            for m,z in [("V4_sensor_holdout",an),("frozen_physics",pha)]:
                tim.append(dict(city=c,winter=y,experiment=spec["name"],method=m,reference=name,**timing_terms(z,ref,cov,core,area)))
    for spec in all_specs:
        if spec["name"].startswith("holdout_") and c not in spec["cities"]:
            pr,an,_,_=patch_predict(pack,[load_network(spec,z) for z in spec["seeds"]],"both",np.zeros(T,bool))
            ph,_,_,_=patch_predict(pack,[FrozenPhysics(physics_params("heldout_"+spec["name"].removeprefix("holdout_")))],"both",np.zeros(T,bool))
            for m,z in score_common(target,weight,{"V4_province_holdout":pr,"frozen_physics":ph,"ERA5":pack["era"][...,0].astype(float)}).items():
                rows.append(dict(city=c,winter=y,experiment=spec["name"],gap_days=0,start=0,age_bin="all",scope="common",method=m,reference="fusion",**z))
    csv(p/"gap_scores.csv",rows,["city","winter","experiment","gap_days","start","age_bin","scope","method","reference","n","weight","sse","sae","bias"])
    csv(p/"timing_scores.csv",tim,["city","winter","experiment","method","reference","eligible_brackets","predicted_brackets","inside_bracket","weight","abs_distance_sum","width_sum","exact_day_brackets","no_timing_prediction"])
    atomic_json(marker,dict(signature=sig));print("Evaluation",c,y,flush=True)
    del models;gc.collect()
    if DEVICE.type=="cuda":torch.cuda.empty_cache()

def station_test():
    import rasterio as rio
    from rasterio.warp import transform
    from rasterio.windows import Window
    out=OUT/"station";out.mkdir(exist_ok=True)
    cols=["city","reference_id","date","latitude","longitude","reference_type","snow_depth_cm","snow_fraction","measured","qc_pass","independence_verified","time_alignment_confirmed","source","provenance"]
    if not REFERENCE.exists():
        csv(out/"independent_reference_template.csv",[],cols)
        atomic_json(out/"status.json",{"status":"PENDING: reviewed independent ground data not supplied. No station result fabricated."});return
    q=pd.read_csv(REFERENCE,dtype={"reference_id":str})
    if not set(cols)<=set(q):raise ValueError(f"Station fields missing: {set(cols)-set(q)}")
    q["dt"]=pd.to_datetime(q.date,errors="coerce").dt.normalize();q["winter"]=q.dt.dt.year-(q.dt.dt.month<=4)
    for k in ("latitude","longitude","snow_depth_cm"):q[k]=pd.to_numeric(q[k],errors="coerce")
    flags=["measured","qc_pass","independence_verified","time_alignment_confirmed"]
    good=(q[flags].apply(pd.to_numeric,errors="coerce")==1).all(1)&q.reference_type.eq("station")&q.city.isin(CITIES)&q.winter.isin(YEARS)&q.dt.dt.month.isin([10,11,12,1,2,3,4])
    good &= q.latitude.between(-90,90)&q.longitude.between(-180,180)&q.snow_depth_cm.ge(0)&np.isfinite(q.snow_depth_cm)&q.reference_id.fillna("").str.strip().ne("")
    for k in ("source","provenance"):good &= q[k].fillna("").astype(str).str.strip().ne("")
    good &= ~q.source.fillna("").str.contains("AMSR|SSMI|SSM/I|microwave|ERA5|reanalysis|satellite|MODIS",case=False,regex=True)
    good &= ~q.duplicated(["reference_id","dt"],keep=False)
    for k in ("mflag","qflag"):
        if k in q:good &= q[k].fillna("").str.strip().eq("")
    csv(out/"rejected.csv",q[~good]);q=q[good]
    rows=[];br=[];reject=[]
    for (c,y,sid),g in q.groupby(["city","winter","reference_id"]):
        y=int(y);folder=OUT/"regional_100m"/c/str(y);dts=dates(y)
        if g.latitude.nunique()!=1 or g.longitude.nunique()!=1:
            reject.append(dict(city=c,winter=y,reference_id=sid,error="Station moved or coordinates inconsistent; review"));continue
        from contextlib import ExitStack
        with ExitStack() as stack:
            ds=stack.enter_context(rio.open(folder/"prior.tif"));v4a=stack.enter_context(rio.open(folder/"analysis.tif"))
            v3=stack.enter_context(rio.open(paths(c,y)[1]/"prior.tif"));v3a=stack.enter_context(rio.open(paths(c,y)[1]/"analysis.tif"))
            x,yy=transform("EPSG:4326",ds.crs,[g.longitude.iloc[0]],[g.latitude.iloc[0]]);r,col=ds.index(x[0],yy[0])
            if not (0<=r<ds.height and 0<=col<ds.width):
                reject.append(dict(city=c,winter=y,reference_id=sid,error="Outside study grid"));continue
            def values(d,bands):
                ids=bands if isinstance(bands,list) else [bands]
                raw=d.read(ids,window=Window(col,r,1,1),masked=True).astype(float).filled(np.nan).ravel()
                return raw*np.array([d.scales[i-1] for i in ids])+np.array([d.offsets[i-1] for i in ids])
            for raster in (v3,v3a,v4a):
                if ds.shape!=raster.shape or ds.crs!=raster.crs or ds.transform!=raster.transform or ds.count!=raster.count:raise ValueError("Station grid mismatch")
            series={k:values(raster,list(range(1,raster.count+1))) for k,raster in [("V4_preupdate",ds),("V3_frozen_preupdate",v3),("V4_analysis",v4a),("V3_frozen_analysis",v3a)]}
            if not all(np.isfinite(v).all() and (v>=0).all() and (v<=1).all() for v in series.values()):
                reject.append(dict(city=c,winter=y,reference_id=sid,error="Invalid land-cell score"));continue
            obs=np.full((len(dts),1),np.nan);weights=np.zeros_like(obs)
            for z in g.itertuples():
                k=dts.get_loc(z.dt)
                truth=int(z.snow_depth_cm>=1)
                obs[k,0]=truth;weights[k,0]=1
                for m,a in series.items():
                    rows.append(dict(city=c,winter=y,reference_id=sid,date=z.dt.date(),source=z.source,truth=truth,snow_depth_cm=z.snow_depth_cm,method=m,score=a[k]))
            lo,hi=brackets(obs,weights)
            for m,a in series.items():
                pred=timing(a[:,None])["disappearance"][0]
                br.append(dict(city=c,winter=y,reference_id=sid,method=m,lo_day0=lo[0],hi_day0=hi[0],disappearance_day0=pred,interval_distance_days=interval_error(pred,lo[0],hi[0]).item()))
    csv(out/"unmatched.csv",reject);csv(out/"pairs.csv",rows);csv(out/"disappearance_brackets.csv",br)
    p=pd.DataFrame(rows)
    if p.empty:atomic_json(out/"status.json",{"status":"PENDING: no eligible ground matches"});return
    results=[]
    for (scope,df) in [("all",p),("retrospective_test",p[p.winter>=2023])]:
        for m,g in df.groupby("method"):
            for th in THRESHOLDS:
                t=g.truth.to_numpy(bool);pred=g.score.to_numpy()>=th
                tp=int((t&pred).sum());tn=int((~t&~pred).sum());fp=int((~t&pred).sum());fn=int((t&~pred).sum())
                se=tp/(tp+fn) if tp+fn else np.nan;sp=tn/(tn+fp) if tn+fp else np.nan
                rng=np.random.default_rng(20261220);blocks=[]
                for _,a in g.groupby("reference_id"):
                    u=a.truth.to_numpy(bool);v=a.score.to_numpy()>=th
                    blocks.append([(u&v).sum(),(~u&~v).sum(),(~u&v).sum(),(u&~v).sum()])
                b=np.array(blocks);lo=hi=np.nan
                if len(b)>=5:
                    tpb,tnb,fpb,fnb=b[rng.integers(len(b),size=(1000,len(b)))].sum(1).T
                    ok=(tpb+fnb>0)&(tnb+fpb>0)
                    if ok.sum()>=800:lo,hi=np.quantile(.5*(tpb[ok]/(tpb[ok]+fnb[ok])+tnb[ok]/(tnb[ok]+fpb[ok])),[.025,.975])
                results.append(dict(scope=scope,method=m,threshold=th,stations=len(b),n=len(g),tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=se,specificity=sp,balanced_accuracy=(se+sp)/2,BA_low=lo,BA_high=hi,always_snow=t.mean()))
    csv(out/"presence_metrics.csv",results)
    b=pd.DataFrame(br);summ=[]
    if not b.empty:
        for (m,scope),g in pd.concat([b.assign(scope="all"),b[b.winter>=2023].assign(scope="retrospective_test")]).groupby(["method","scope"]):
            elig=g.lo_day0.notna()&g.hi_day0.notna();matched=elig&g.disappearance_day0.notna()
            err=g.loc[matched,"interval_distance_days"]
            summ.append(dict(method=m,scope=scope,eligible_station_winters=int(elig.sum()),matched_station_winters=int(matched.sum()),exact_day_brackets=int((elig&(g.lo_day0==g.hi_day0)).sum()),inside=int((err==0).sum()),mean_distance_outside_days=err.mean(),mean_bracket_width_days=(g.loc[matched,"hi_day0"]-g.loc[matched,"lo_day0"]).mean()))
    csv(out/"disappearance_summary.csv",summ)
    atomic_json(out/"status.json",dict(status="User-reviewed reference flags; provenance requires human verification",station_days=p[["reference_id","date"]].drop_duplicates().shape[0],stations=p.reference_id.nunique()))

def paired_city_intervals(df,group,baseline,method):
    if df.empty:return pd.DataFrame()
    out=[];rng=np.random.default_rng(20261221)
    for key,z in df.groupby(group,dropna=False):
        zz=z[z.method.isin([baseline,method])]
        a=zz.groupby(["city","method"])[["sse","weight"]].sum().unstack()
        if ("sse",baseline) not in a or ("sse",method) not in a:continue
        a=a.dropna()
        sb=a[("sse",baseline)].to_numpy();sm=a[("sse",method)].to_numpy()
        wb=a[("weight",baseline)].to_numpy();wm=a[("weight",method)].to_numpy()
        ok=(wb>0)&(wm>0)&np.isclose(wb,wm,rtol=1e-6);sb,sm,wb,wm=sb[ok],sm[ok],wb[ok],wm[ok]
        n=len(sb)
        if not n:continue
        est=100*(np.sqrt(sb.sum()/wb.sum())-np.sqrt(sm.sum()/wm.sum()))
        lo=hi=np.nan
        if n>=6:
            ix=rng.integers(n,size=(3000,n))
            d=100*(np.sqrt(sb[ix].sum(1)/wb[ix].sum(1))-np.sqrt(sm[ix].sum(1)/wm[ix].sum(1)))
            lo,hi=np.quantile(d,[.025,.975])
        out.append(dict(zip(group,key if isinstance(key,tuple) else (key,)))|dict(baseline=baseline,method=method,cities=n,improvement_pp=est,lower95=lo,upper95=hi))
    return pd.DataFrame(out)
def collect(paths):
    data=[]
    for p in paths:
        if p.is_file():
            try:data.append(pd.read_csv(p))
            except pd.errors.EmptyDataError:pass
    return pd.concat(data,ignore_index=True) if data else pd.DataFrame()
def figure_save(fig,stem):
    d=OUT/"figures";d.mkdir(exist_ok=True)
    for fmt in ("pdf","png"):fig.savefig(d/f"{stem}.{fmt}",dpi=400,bbox_inches="tight")
    plt.close(fig)
def plot_results(full,gap,summary,tim):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    if not full.empty and not full.query("split=='retrospective_test' and reference=='fusion'").empty:
        q=pool(full.query("split=='retrospective_test' and reference=='fusion'"),["method"]).sort_values("RMSE_pp")
        fig,ax=plt.subplots(figsize=(6,3),layout="constrained")
        labels=q.method.replace({"V4_preupdate":"V4 spatial recurrent physics","V3_frozen_preupdate":"Frozen V3","frozen_physics":"Frozen physics"})
        ax.barh(labels,q.RMSE_pp,color=["#237B87" if m=="V4_preupdate" else "#A4B5BE" for m in q.method]);ax.invert_yaxis();ax.set_xlabel("Optical-reference RMSE (percentage points)");ax.set_title("Retrospective test winters")
        figure_save(fig,"Fig1_Oversight_reconstruction_skill")
    if not gap.empty:
        q=pool(gap.query("experiment=='full_satellite_blackout' and scope=='exclude_persistence'"),["method","gap_days"])
        if not q.empty:
            fig,ax=plt.subplots(figsize=(6.3,4),layout="constrained")
            for m,g in q.groupby("method"):ax.plot(g.gap_days,g.RMSE_pp,"o-",label=m.replace("_"," "))
            ax.set_xlabel("Satellite blackout duration (days)");ax.set_ylabel("Withheld optical RMSE (pp)");ax.legend(frameon=False,fontsize=8)
            figure_save(fig,"Fig2_Artificial_blackout")
    if not tim.empty:
        q=tim[tim.experiment.str.startswith("winter_")].groupby(["experiment","method"],as_index=False)[["eligible_brackets","predicted_brackets","inside_bracket","weight","abs_distance_sum","width_sum"]].sum()
        if not q.empty:
            q["interval_distance"]=q.abs_distance_sum/q.weight.where(q.weight>0)
            q["fraction_inside"]=q.inside_bracket/q.eligible_brackets.where(q.eligible_brackets>0)
            fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout="constrained")
            for ax,k,label in [(axes[0],"interval_distance","Distance outside bracket (days)"),(axes[1],"fraction_inside","All eligible brackets containing prediction")]:
                q.pivot(index="experiment",columns="method",values=k).plot.bar(ax=ax,color=["#237B87","#ADBCC3"]);ax.set_ylabel(label);ax.set_xlabel("Winter sensor retained");ax.tick_params(axis="x",rotation=10);ax.legend(frameon=False,fontsize=7)
            figure_save(fig,"Fig3_Heldout_sensor_disappearance")
    if not summary.empty:
        q=summary[summary.metric.isin(["snow_days","disappearance","disappearance_ensemble_sd_days","disappearance_threshold_range"])]
        fig,axes=plt.subplots(2,2,figsize=(11,6),layout="constrained")
        for ax,(m,label) in zip(axes.ravel(),[("snow_days","Snow-covered days"),("disappearance","Disappearance (day since October 1)"),("disappearance_ensemble_sd_days","Ensemble SD (days)"),("disappearance_threshold_range","Threshold sensitivity (days)")]):
            v=q[q.metric==m].pivot(index="city",columns="winter",values="mean_area_weighted").reindex(CITIES)
            a=ax.imshow(v,aspect="auto",cmap="viridis");ax.set_yticks(range(len(v)),v.index,fontsize=7);ax.set_xticks(range(len(v.columns)),v.columns,rotation=35);ax.set_title(label);fig.colorbar(a,ax=ax,shrink=.8)
        figure_save(fig,"Fig4_Seasonal_phenology_uncertainty")
def map_figures():
    import rasterio as rio
    for y in YEARS:
        for band,vmin,vmax,cmap,label in [("snow_days",0,214,"Blues","Reconstructed snow-covered days"),("disappearance",0,214,"viridis","Day since October 1 (0-based)")]:
            fig,axes=plt.subplots(3,4,figsize=(10,8),layout="constrained")
            for c,ax in zip(CITIES,axes.ravel()):
                with rio.open(OUT/"regional_100m"/c/str(y)/"season.tif") as ds:
                    a=read_band(ds,band);a=np.ma.masked_invalid(a)
                    im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax);ax.set_title(c,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
                    ax.plot([12,62],[a.shape[0]-15]*2,color="black",lw=1.5);ax.text(37,a.shape[0]-20,"5 km",ha="center",fontsize=6)
            fig.colorbar(im,ax=axes,shrink=.72,label=label,extend="min" if band=="disappearance" else "neither");fig.suptitle(f"{y}/{str(y+1)[-2:]}")
            figure_save(fig,f"Map_{band}_{y}")
def report():
    table=OUT/"tables";table.mkdir(exist_ok=True)
    full=collect([OUT/"regional_100m"/c/str(y)/"daily_skill.csv" for c in CITIES for y in YEARS])
    summary=collect([OUT/"regional_100m"/c/str(y)/"phenology_summary.csv" for c in CITIES for y in YEARS])
    flux=collect([OUT/"regional_100m"/c/str(y)/"process_daily.csv" for c in CITIES for y in YEARS])
    gap=collect([OUT/"evaluation"/c/str(y)/"gap_scores.csv" for c in CITIES for y in TEST])
    tim=collect([OUT/"evaluation"/c/str(y)/"timing_scores.csv" for c in CITIES for y in TEST])
    fits=collect(list((OUT/"models").glob("*/*/fit.csv")))
    for name,q in [("daily_common_skill",full),("phenology_summary",summary),("process_daily",flux),("sample_gap_skill",gap),("disappearance_bracket_skill",tim),("training_history",fits)]:csv(table/(name+".csv"),q)
    if not full.empty:
        csv(table/"full_skill_by_split.csv",pool(full,["split","reference","method"]));csv(table/"full_skill_by_city_winter.csv",pool(full,["city","winter","reference","method"]))
        ci=pd.concat([paired_city_intervals(full,["split","reference"],b,"V4_preupdate") for b in ("V3_frozen_preupdate","ERA5","frozen_physics")],ignore_index=True)
        csv(table/"full_skill_city_bootstrap.csv",ci)
    if not gap.empty:
        csv(table/"gap_skill_pooled.csv",pool(gap,["experiment","gap_days","age_bin","scope","reference","method"]))
        qq=gap[gap.experiment.eq("full_satellite_blackout")]
        ci=pd.concat([paired_city_intervals(qq,["gap_days","scope"],b,"hybrid_seed17" if b in ("no_spatial","unconstrained_GRU") else "hybrid") for b in ("no_spatial","unconstrained_GRU","frozen_physics","ERA5","persistence")],ignore_index=True)
        csv(table/"gap_city_bootstrap.csv",ci)
    if not tim.empty:
        q=tim.groupby(["experiment","reference","method"],as_index=False)[["eligible_brackets","predicted_brackets","inside_bracket","weight","abs_distance_sum","width_sum","exact_day_brackets","no_timing_prediction"]].sum()
        q["MA_distance_outside_bracket_days"]=q.abs_distance_sum/q.weight.where(q.weight>0)
        q["mean_bracket_width_days"]=q.width_sum/q.weight.where(q.weight>0)
        q["fraction_all_eligible_inside"]=q.inside_bracket/q.eligible_brackets.where(q.eligible_brackets>0)
        csv(table/"timing_pooled.csv",q)
    series=collect([OUT/"regional_100m"/c/str(y)/"daily_city_series.csv" for c in CITIES for y in YEARS])
    csv(table/"daily_city_series.csv",series)
    mapdone=sum((OUT/"regional_100m"/c/str(y)/"DONE.json").exists() for c in CITIES for y in YEARS)
    evaldone=sum((OUT/"evaluation"/c/str(y)/"DONE.json").exists() for c in CITIES for y in TEST)
    if not flux.empty and mapdone==96:
        z=flux.groupby(["city","winter"],as_index=False)[["accumulation_latent_mm","melt_latent_mm","correction_latent_mm"]].sum()
        csv(table/"seasonal_latent_process_totals.csv",z)
        fig,axes=plt.subplots(1,3,figsize=(11,4.4),layout="constrained")
        for ax,k,label in zip(axes,["accumulation_latent_mm","melt_latent_mm","correction_latent_mm"],["Accumulation","Melt","Net optical correction"]):
            q=z.pivot(index="city",columns="winter",values=k).reindex(CITIES)
            a=ax.imshow(q,aspect="auto",cmap="RdBu_r" if k.startswith("correction") else "viridis");ax.set_xticks(range(len(q.columns)),q.columns,rotation=60,fontsize=7)
            ax.set_yticks(range(len(q)),q.index if ax is axes[0] else [],fontsize=7) if ax is axes[0] else ax.set_yticks([])
            ax.set_title(label);fig.colorbar(a,ax=ax,shrink=.8,label="Modelled latent mm")
        figure_save(fig,"Fig5_Latent_process_diagnostics")
    station=OUT/"station"/"presence_metrics.csv"
    if station.is_file():
        try:
            q=pd.read_csv(station);q=q[(q.scope=="retrospective_test") & np.isclose(q.threshold,.5)].dropna(subset=["balanced_accuracy"])
            if not q.empty:
                fig,ax=plt.subplots(figsize=(7,3.8),layout="constrained")
                ax.barh(q.method,q.balanced_accuracy,color="#237B87");ax.set_xlim(0,1);ax.set_xlabel("Station snow presence balanced accuracy")
                for i,row in enumerate(q.itertuples()):
                    if np.isfinite(row.BA_low) and np.isfinite(row.BA_high):ax.hlines(i,row.BA_low,row.BA_high,color="black",lw=1.5)
                figure_save(fig,"Fig6_Independent_station_presence")
        except pd.errors.EmptyDataError:pass
    if mapdone==96 or evaldone==24:plot_results(full if mapdone==96 else pd.DataFrame(),gap if evaldone==24 else pd.DataFrame(),summary if mapdone==96 else pd.DataFrame(),tim if evaldone==24 else pd.DataFrame())
    status=dict(map_city_winters=mapdone,expected_maps=96,
                retrospective_evaluation_city_winters=evaldone,expected_evaluation=24,
                all_maps_complete=mapdone==96,pilot=PILOT,data_version="repaired 2024/25" if USE_REPAIRED_2024 else "original diagnostic; 2024 defects unresolved",
                station_status=json.loads((OUT/"station"/"status.json").read_text()) if (OUT/"station"/"status.json").exists() else {"status":"not executed"},
                interpretation="optical snow score and model-dependent latent storage, NOT validated SWE or snow depth; timing brackets are interval evidence; retrospective tests previously viewed")
    atomic_json(OUT/"run_status.json",status)
    md=["# UrbanSnow V4 execution report","",json.dumps(status,indent=2),"","## Interpretation","Scores are pre-update unless explicitly marked analysis. Snow phenology is computed from full analysis trajectories. Sensor-held-out timing uses withheld winter optical brackets, not exact ground dates. Missing brackets and censored cases are reported. Depletion parameters are modelled, not observed.","","## Main tables"]
    for p in sorted(table.glob("*.csv")):md.append(f"- {p.name}")
    (OUT/"REPORT.md").write_text("\n".join(md),encoding="utf-8")
    zpath=OUT/"UrbanSnow_Novel_V4_report.zip"
    with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
        for f in [OUT/"REPORT.md",OUT/"protocol.json",OUT/"run_status.json",*table.glob("*.csv"),*(OUT/"figures").glob("*.png"),*(OUT/"figures").glob("*.pdf"),*(OUT/"station").glob("*.csv"),*(OUT/"station").glob("*.json"),*OUT.glob("*failure*.txt")]:
            if f.is_file():z.write(f,f.relative_to(OUT))
    print("Core reconstruction report:",zpath,flush=True)

def torch_selftest():
    seed_all(1);m=SnowNet("hybrid").to(DEVICE).eval()
    mask=torch.ones((1,5,5),device=DEVICE);st=torch.zeros((1,5,5,18),device=DEVICE)
    met=torch.zeros((1,5,5,22),device=DEVICE);sat=torch.zeros((1,5,5,12),device=DEVICE)
    raw=torch.zeros((1,5,5,11),device=DEVICE);raw[...,0]=2;raw[...,1]=5;raw[...,2]=1;raw[...,3]=2
    state=initial(mask);zero=mask*0
    with torch.no_grad():
        state1,(p,a,ac,ml,co,store)=m.step(st,met,sat,raw,mask,state,zero,mask)
        _,(p2,*_)=m.step(st,met,sat,raw,mask,state,mask,mask)
        assert torch.allclose(p,p2), "Same-day reference leakage into prior"
        assert torch.isfinite(a).all() and (a>=0).all() and (a<=1).all()
        assert (store>=0).all() and (ac>=0).all() and (ml>=0).all()
        assert torch.allclose(store,state[0]+ac-ml+co,atol=1e-5)
        assert (co.abs()<=MAX_CORRECTION_MM+1e-5).all()
        raw.zero_();state2,(p3,a3,ac3,ml3,co3,s3)=m.step(st,met,sat,raw,mask,state1,zero,zero)
        assert torch.allclose(s3,state1[0],atol=1e-5) and torch.allclose(a3,state1[2],atol=1e-5)
    m.train();opt=torch.optim.AdamW(m.parameters(),lr=LR)
    B,H,W,T=1,5,5,6
    met0=np.zeros((T,B,H,W,11),np.float32);met0[...,1]=3.;met0[...,0]=1.
    sat0=np.zeros((T,B,H,W,6),np.float32);obs0=np.zeros((T,B,H,W,4),np.float32);obs0[...,0]=.6;obs0[...,1]=1.
    pack=dict(static=np.zeros((B,H,W,9),np.float32),mask=np.ones((B,H,W),bool),core=np.ones((B,H,W),bool),area=np.ones((B,H,W),np.float32),met=met0,sat=sat0,obs=obs0)
    ss,n=path_loss(m,pack,"both",np.array([False,True,True,False,False,False]),opt)
    assert np.isfinite(ss) and n>0 and all(torch.isfinite(p).all() for p in m.parameters())
    print("PASS model invariant and backpropagation self-test (synthetic).")

def main():
    OUT.mkdir(parents=True,exist_ok=True);torch_selftest();preflight()
    spec=specs()
    protocol=dict(base=str(BASE),repair=str(REPAIR),repaired=USE_REPAIRED_2024,pilot=PILOT,cities=CITIES,years=YEARS,train=TRAIN,validation=VAL,test=TEST,
                  specs=spec,patch=PATCH,halo=HALO,patches=PATCHES,eval_patches=EVAL_PATCHES,HIDDEN=HIDDEN,epochs=EPOCHS,bptt=BPTT,lr=LR,patience=PATIENCE,train_gap_max=TRAIN_GAP_MAX,
                  thresholds=THRESHOLDS,runlen=RUNLEN,gaps=GAPS,gap_starts=GAP_STARTS,obs_min=OBS_MIN,min_bracket_obs=MIN_BRACKET_OBS,max_bracket=MAX_BRACKET,max_correction_mm=MAX_CORRECTION_MM,
                  python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,static_indices=STATIC_IDX,static_scale=STATIC_SCALE.tolist(),met_scale=MET_SCALE.tolist(),sat_scale=SAT_SCALE.tolist(),
                  schema="v4_spatial_recurrent_mass_constraint_full_2",frozen_physics_hashes={name:hash_file(BASE/"models"/name/"physics.json") for name in (["regional_full"]+(["holdout_Landsat","holdout_S2"] if RUN_SENSOR_HOLDOUT and not PILOT else [])+(["heldout_"+p for p in PROVINCES] if RUN_PROVINCE_HOLDOUT and not PILOT else []))},source_signatures={f"{c}/{y}":signature(c,y) for c in CITIES for y in YEARS})
    protocol=json.loads(json.dumps(protocol,default=str));lock=OUT/"protocol.json"
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError("Inputs or settings changed. Use a fresh OUT; do not silently reuse model results.")
    atomic_json(lock,protocol)
    print("Device:",DEVICE,"Experiments:",[(s["name"],s["seeds"]) for s in spec])
    try:
        if RUN_TRAIN:
            for s in spec:
                for seed in s["seeds"]:train_one(s,seed)
        if PILOT:print("Pilot complete; no publishable inference. Set PILOT=False in fresh output.");return
        if RUN_MAPS:
            for c in CITIES:
                for y in YEARS:reconstruct(c,y,spec[0])
            map_figures()
            extended_figures()
        if RUN_GAP_TESTS or RUN_SENSOR_HOLDOUT or RUN_PROVINCE_HOLDOUT:
            for c in CITIES:
                for y in TEST:patch_metrics(c,y,spec)
        if RUN_STATION_TEST:
            if all((OUT/"regional_100m"/c/str(y)/"DONE.json").is_file() for c in CITIES for y in YEARS):station_test()
            else:print("Station validation pending complete V4 reconstructions.")
    except Exception:
        (OUT/"last_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


REPAIR_SOURCE = (
    'from pathlib import Path\n'
    'HOME = Path.cwd()\n'
    'RAW = HOME / "GoogleDriveDownload"\n'
    'ORIGINAL = HOME / "UrbanSnow_Regional_2017_2025"\n'
    'REPAIR = HOME / "UrbanSnow_Regional_2024_QC"\n'
    'RUN_REPAIR = True\n'
    'RUN_BLOCKED_VALIDATION = True\n'
    'RUN_NATIVE_MODIS_CHECK = False\n'
    'import types,sys\n'
    '_REGIONAL_SOURCE=(\n'
    '    (\n'
    "        'from pathlib import Path\\n'\n"
    "        'import os, json, calendar, hashlib, shutil, traceback, zipfile, time\\n'\n"
    "        'from contextlib import ExitStack\\n'\n"
    "        'from collections import defaultdict\\n'\n"
    "        'import numpy as np\\n'\n"
    "        'import pandas as pd\\n'\n"
    "        'from scipy.spatial import cKDTree\\n'\n"
    "        'from sklearn.ensemble import HistGradientBoostingRegressor\\n'\n"
    "        'from threadpoolctl import threadpool_limits\\n'\n"
    "        'import joblib\\n'\n"
    "        'import matplotlib.pyplot as plt\\n'\n"
    "        'import matplotlib.dates as mdates\\n'\n"
    "        'from matplotlib.colors import TwoSlopeNorm\\n'\n"
    "        '\\n'\n"
    "        'HOME = Path.cwd()\\n'\n"
    '        \'RAW = HOME / "GoogleDriveDownload"\\n\'\n'
    '        \'OUT = HOME / "UrbanSnow_Regional_2017_2025"\\n\'\n'
    '        \'CACHE = OUT / "cache"\\n\'\n'
    '        \'PREVIOUS_STUDY = HOME / "UrbanSnow_Study"\\n\'\n'
    '        \'V2_BASE = HOME / "Harbin_100m"\\n\'\n'
    '        \'REFERENCE_AUDIT = HOME/"UrbanSnow_reference_audit"/"UrbanSnow_Reference_Audit_report.zip"\\n\'\n'
    '        \'APPROVED_REFERENCE = HOME/"snow_reference.csv"\\n\'\n'
    "        'RUN_FROZEN_V2 = True\\n'\n"
    "        'RUN_PREPROCESS = True\\n'\n"
    "        'RUN_TRAIN = True\\n'\n"
    "        'RUN_RECONSTRUCT = True\\n'\n"
    "        'RUN_VALIDATION = True\\n'\n"
    "        'RUN_FIGURES = True\\n'\n"
    "        'RUN_REFERENCE_AUDIT = True\\n'\n"
    "        'SAVE_DAILY = True\\n'\n"
    "        'SAMPLE_N = 1024\\n'\n"
    "        'TRAIN_PER_DAY = 192\\n'\n"
    "        'PHYS_TRIALS = 32\\n'\n"
    "        'SEEDS = (17,41,83)\\n'\n"
    "        'TRAIN_ABLATIONS = True\\n'\n"
    "        'DPI = 300\\n'\n"
    "        'NTHREADS = min(8,os.cpu_count() or 1)\\n'\n"
    "        'MIN_FREE_GB = 3\\n'\n"
    "        '\\n'\n"
    "        'PROVINCES={\\n'\n"
    '        \'    "Heilongjiang":("Harbin","Qiqihar","Daqing","Jiamusi","Mudanjiang"),\\n\'\n'
    '        \'    "Jilin":("Changchun","Jilin","Siping"),\\n\'\n'
    '        \'    "Liaoning":("Shenyang","Fushun","Anshan","Dalian")}\\n\'\n'
    "        'CITIES=tuple(c for g in PROVINCES.values() for c in g)\\n'\n"
    "        'YEARS=tuple(range(2017,2025)); TRAIN=YEARS[:5]; VALID=(2022,); TEST=(2023,2024)\\n'\n"
    '        \'SENSORS=("S2_20m","Landsat_30m","MOD10A1","MYD10A1","MOD11A1","MYD11A1")\\n\'\n'
    '        \'MET_FIELDS=("air_C","snowfall_mm","SW_J_m2","PDD_C_day","skin_C","RH_pct","wind_speed_m_s","precip_mm","LW_J_m2","air_day_C","air_night_C")\\n\'\n'
    '        \'SAT_FIELDS=("Terra_NDSI","Aqua_NDSI","Terra_LST_day","Terra_LST_night","Aqua_LST_day","Aqua_LST_night")\\n\'\n'
    "        'WC_CLASSES=(10,20,30,40,50,60,70,80,90,95,100)\\n'\n"
    '        \'STATIC_FIELDS=("land_fraction","built_epoch","built2015","built2020","built10m2018","nres10m2018","nres_epoch","height2018","DEM","slope",\\n\'\n'
    '        \'               "VIIRS_summer_log_rad","S2_summer_blue","S2_summer_green","S2_summer_red","S2_summer_nir","S2_summer_swir1","S2_summer_swir2","S2_summer_NDVI","S2_summer_NDBI","S2_summer_NDSI") + tuple(f"wc2020_{k}" for k in WC_CLASSES)+tuple(f"wc2021_{k}" for k in WC_CLASSES)+tuple(f"ghslclass_{k}" for k in range(26))\\n\'\n'
    "        'DYN_FIELDS=MET_FIELDS+SAT_FIELDS\\n'\n"
    '        \'HISTORY_FIELDS=("physical_prior","latent_prior_mm","last_optical","days_since_optical","last_support","three_day_rule","day_of_winter")\\n\'\n'
    "        'FEATURES=HISTORY_FIELDS+DYN_FIELDS+STATIC_FIELDS\\n'\n"
    '        \'SCHEMA="regional_v3_1_repair_2024"\\n\'\n'
    "        'CUTOFF=.5; DENSITY=(0,.1,.3,.6,1.001)\\n'\n"
    '        \'PRODUCT_MONTHLY=("ERA5_daily",)+SENSORS\\n\'\n'
    '        \'HISTORICAL_INPUTS=("WorldCover_2020","WorldCover_2021","GHSL_built_surface_100m_2015",\\n\'\n'
    '        \'                   "GHSL_built_surface_100m_2020","GHSL_built_surface_100m_2025",\\n\'\n'
    '        \'                   "GHSL_built_surface_10m_2018","GHSL_characteristics_2018","GHSL_height_2018","Copernicus_DSM_30m")\\n\'\n'
    '        \'plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"savefig.facecolor":"white"})\\n\'\n'
    "        '\\n'\n"
    "        'def split(y):\\n'\n"
    '        \'    return "train" if y in TRAIN else ("validation" if y in VALID else "test")\\n\'\n'
    "        'def province(city):return next(p for p,cs in PROVINCES.items() if city in cs)\\n'\n"
    '        \'def dates(y):return pd.date_range(f"{y}-10-01",f"{y+1}-04-30").strftime("%Y%m%d").tolist()\\n\'\n'
    "        'def months(y):return list(dict.fromkeys(d[:6] for d in dates(y)))\\n'\n"
    '        \'def ylab(y):return f"{y}/{str(y+1)[-2:]}"\\n\'\n'
    "        'def csv(data,p):\\n'\n"
    "        '    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)\\n'\n"
    '        \'    t=p.with_suffix(".partial");pd.DataFrame(data).to_csv(t,index=False,encoding="utf-8-sig");t.replace(p)\\n\'\n'
    "        'def jwrite(d,p):\\n'\n"
    '        \'    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".partial");t.write_text(json.dumps(d,indent=2,default=str),encoding="utf8");t.replace(p)\\n\'\n'
    "        'def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()\\n'\n"
    "        'def fingerprint(paths):\\n'\n"
    "        '    rows=[]\\n'\n"
    "        '    for p in paths:\\n'\n"
    "        '        p=Path(p)\\n'\n"
    "        '        if p.exists():\\n'\n"
    "        '            s=p.stat();rows.append((str(p),s.st_size,s.st_mtime_ns))\\n'\n"
    '        \'        else:rows.append((str(p),"missing"))\\n\'\n'
    "        '    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()\\n'\n"
    "        'def require_disk(path):\\n'\n"
    '        \'    if shutil.disk_usage(path).free<MIN_FREE_GB*1024**3:raise OSError(f"Less than {MIN_FREE_GB} GB free under {path}")\\n\'\n'
    '        \'def stable_seed(city,y=0):return int(hashlib.sha256(f"{city}/{y}/{SCHEMA}".encode()).hexdigest()[:8],16)\\n\'\n'
    "        'def require_rio():\\n'\n"
    "        '    import rasterio as rio\\n'\n"
    "        '    return rio\\n'\n"
    '        \'def path_for(city,stem):return RAW/f"Rooftop_Snow_NE_{city}"/f"{city}_{stem}.tif"\\n\'\n'
    "        'def product_inputs(c,y):\\n'\n"
    '        \'    return [path_for(c,k) for k in HISTORICAL_INPUTS]+[path_for(c,f"S2_summer_reference_{y}"),path_for(c,f"VIIRS_monthly_{y}")]+[path_for(c,f"{p}_{m}") for m in months(y) for p in PRODUCT_MONTHLY]\\n\'\n'
    "        '\\n'\n"
    "        'def audit_files():\\n'\n"
    "        '    rows=[]\\n'\n"
    "        '    for c in CITIES:\\n'\n"
    "        '        for y in YEARS:\\n'\n"
    "        '            for p in product_inputs(c,y):\\n'\n"
    "        '                exists=p.is_file();rows.append(dict(city=c,winter=y,file=p.name,exists=exists,bytes=p.stat().st_size if exists else 0))\\n'\n"
    '        \'    q=pd.DataFrame(rows);csv(q,OUT/"audit"/"file_inventory.csv")\\n\'\n'
    '        \'    print("Local inventory:",int(q.exists.sum()),"of",len(q),"expected file references",flush=True)\\n\'\n'
    "        '    return q\\n'\n"
    "        '\\n'\n"
    '        \'def read(ds,idx):return ds.read(idx,masked=True,out_dtype="float32").filled(np.nan)\\n\'\n'
    "        'def labels(ds):\\n'\n"
    "        '    d=defaultdict(dict)\\n'\n"
    "        '    for i,k in enumerate(ds.descriptions,1):\\n'\n"
    '        \'        if not k or k.startswith("NO_OBSERVATIONS"):continue\\n\'\n'
    '        \'        day,field=k.split("_",1)\\n\'\n'
    '        \'        if field in d[day]:raise ValueError(f"Duplicated band {k}: {ds.name}")\\n\'\n'
    "        '        d[day][field]=i\\n'\n"
    "        '    return d\\n'\n"
    "        '\\n'\n"
    "        'class Grid:\\n'\n"
    "        '    def __init__(self,c):\\n'\n"
    "        '        from rasterio.warp import transform\\n'\n"
    "        '        rio=require_rio();self.city=c;self.n=240;self.res=100\\n'\n"
    '        \'        with rio.open(path_for(c,"WorldCover_2021")) as ds:\\n\'\n'
    "        '            if ds.res!=(10,10) or ds.transform.e!=-10 or ds.transform.b!=0 or ds.transform.d!=0 or not ds.crs.is_projected:\\n'\n"
    '        \'                raise ValueError(f"Unexpected WorldCover projection: {ds.name}")\\n\'\n'
    "        '            i=(ds.height-2400)//2;j=(ds.width-2400)//2\\n'\n"
    '        \'            if min(i,j)<0:raise ValueError("WorldCover smaller than 24 km window")\\n\'\n'
    "        '            self.crs=ds.crs; self.fine=ds.transform*rio.Affine.translation(j,i)\\n'\n"
    "        '            wc=read(ds,1)[i:i+2400,j:j+2400]\\n'\n"
    "        '        self.aff=self.fine*rio.Affine.scale(10,10)\\n'\n"
    "        '        self.land=np.isin(wc,[10,20,30,40,50,60,70,90,95,100]);self.landfrac=self.blocks(self.land)/100\\n'\n"
    '        \'        self.mask=self.landfrac>=.5;self.ids=np.flatnonzero(self.mask);self.area=self.landfrac[self.mask].astype("float32")\\n\'\n'
    '        \'        if not len(self.ids):raise ValueError("Empty land mask")\\n\'\n'
    "        '        r,col=np.unravel_index(self.ids,self.mask.shape);x,y=self.aff*(col+.5,r+.5)\\n'\n"
    '        \'        lon,lat=transform(self.crs,"EPSG:4326",x,y);self.lon=np.array(lon);self.lat=np.array(lat)\\n\'\n'
    "        '        ph=np.deg2rad(self.lat);self.xy=(6371007.181*np.deg2rad(self.lon)*np.cos(ph),6371007.181*ph)\\n'\n"
    "        '        self.mapping={}\\n'\n"
    '        \'    def blocks(self,x):return x.reshape(240,10,240,10).sum((1,3),dtype="float32")\\n\'\n'
    '        \'    def warp(self,ds,a,method="average"):\\n\'\n'
    "        '        from rasterio.warp import reproject,Resampling\\n'\n"
    '        \'        b=np.full(a.shape[:-2]+(240,240),np.nan,"float32")\\n\'\n'
    "        '        reproject(a,b,src_transform=ds.transform,src_crs=ds.crs,src_nodata=np.nan,\\n'\n"
    "        '                  dst_transform=self.aff,dst_crs=self.crs,dst_nodata=np.nan,resampling=getattr(Resampling,method))\\n'\n"
    "        '        return b\\n'\n"
    "        '    def static(self,y,warnings):\\n'\n"
    "        '        rio=require_rio();p=lambda stem:path_for(self.city,stem)\\n'\n"
    '        \'        def band(stem,name,scale=1,method="average",limits=None):\\n\'\n'
    "        '            try:\\n'\n"
    "        '                with rio.open(p(stem)) as ds:\\n'\n"
    '        \'                    if name not in ds.descriptions:raise ValueError(f"Missing band {name}")\\n\'\n'
    "        '                    a=read(ds,ds.descriptions.index(name)+1)*scale\\n'\n"
    "        '                    if limits:a=np.where((a>=limits[0])&(a<=limits[1]),a,np.nan)\\n'\n"
    "        '                    return self.warp(ds,a,method)\\n'\n"
    "        '            except Exception as e:\\n'\n"
    "        '                warnings.append(dict(date=str(y),sensor=stem,error=str(e)))\\n'\n"
    '        \'                return np.full((240,240),np.nan,"float32")\\n\'\n'
    '        \'        built15=band("GHSL_built_surface_100m_2015","built_surface",.0001,limits=(0,1))\\n\'\n'
    '        \'        built20=band("GHSL_built_surface_100m_2020","built_surface",.0001,limits=(0,1))\\n\'\n'
    '        \'        built25=band("GHSL_built_surface_100m_2025","built_surface",.0001,limits=(0,1))\\n\'\n'
    "        '        built=built15 if y<2020 else built20\\n'\n"
    '        \'        if not np.isfinite(built[self.mask]).all():raise ValueError("Missing year-appropriate built fraction")\\n\'\n'
    '        \'        b10=band("GHSL_built_surface_10m_2018","built_surface",.01,limits=(0,1))\\n\'\n'
    '        \'        nres10=band("GHSL_built_surface_10m_2018","built_surface_nres",limits=(0,1))\\n\'\n'
    '        \'        nres_epoch=band(f"GHSL_built_surface_100m_{2015 if y<2020 else 2020}","built_surface_nres",.0001,limits=(0,1))\\n\'\n'
    '        \'        height=band("GHSL_height_2018","built_height",limits=(0,500))\\n\'\n'
    '        \'        dem=band("Copernicus_DSM_30m","DEM",limits=(-500,9000))\\n\'\n'
    '        \'        gy,gx=np.gradient(dem,100,100);slope=np.degrees(np.arctan(np.hypot(gx,gy))).astype("float32")\\n\'\n'
    '        \'        light=np.full((240,240),np.nan,"float32")\\n\'\n'
    "        '        try:\\n'\n"
    '        \'            with rio.open(p(f"VIIRS_monthly_{y}")) as ds:\\n\'\n'
    "        '                ix=labels(ds);num=den=None\\n'\n"
    "        '                for m in (6,7,8):\\n'\n"
    '        \'                    d,fields=monthly_pair(ds.descriptions,y,m);z,w=read(ds,[fields["avg_rad"],fields["cf_cvg"]])\\n\'\n'
    "        '                    w=np.where(np.isfinite(z)&(z>=0)&np.isfinite(w)&(w>0),w,0)\\n'\n"
    "        '                    if num is None:num=np.zeros_like(z);den=np.zeros_like(z)\\n'\n"
    "        '                    num+=np.where(w>0,z*w,0);den+=w\\n'\n"
    "        '                x=np.full_like(num,np.nan);np.divide(num,den,out=x,where=den>0)\\n'\n"
    '        \'                light=np.log1p(self.warp(ds,x,"average"))\\n\'\n'
    '        \'        except Exception as e:warnings.append(dict(date=str(y),sensor="VIIRS_summer",error=str(e)))\\n\'\n'
    "        '        summer=[]\\n'\n"
    "        '        try:\\n'\n"
    '        \'            with rio.open(p(f"S2_summer_reference_{y}")) as ds:\\n\'\n'
    '        \'                names=["blue","green","red","nir","swir1","swir2"]\\n\'\n'
    '        \'                a=read(ds,[ds.descriptions.index(k+"_x10000")+1 for k in names])/10000\\n\'\n'
    '        \'                clear=read(ds,ds.descriptions.index("n_clear")+1)\\n\'\n'
    '        \'                a=np.where((a>=0)&(a<=1.6)&(clear[None]>0),a,np.nan);summer=list(self.warp(ds,a,"average"))\\n\'\n'
    "        '        except Exception as e:\\n'\n"
    '        \'            warnings.append(dict(date=str(y),sensor="S2_summer_reference",error=str(e)));summer=[np.full((240,240),np.nan,"float32") for _ in range(6)]\\n\'\n'
    "        '        def ndi(a,b):return np.divide(a-b,a+b,out=np.full_like(a,np.nan),where=np.isfinite(a+b)&(a+b>1e-5))\\n'\n"
    "        '        blue,green,red,nir,sw1,sw2=summer\\n'\n"
    "        '        fields=[self.landfrac,built,built15,(built20 if y>=2020 else np.full_like(built20,np.nan)),b10,nres10,nres_epoch,height,dem,slope,light,*summer,ndi(nir,red),ndi(sw1,nir),ndi(green,sw1)]\\n'\n"
    '        \'        for stem,classes in [("WorldCover_2020",WC_CLASSES),("WorldCover_2021",WC_CLASSES),("GHSL_characteristics_2018",range(26))]:\\n\'\n'
    "        '            try:\\n'\n"
    "        '                with rio.open(p(stem)) as ds:\\n'\n"
    "        '                    a=read(ds,1)\\n'\n"
    '        \'                    for k in classes:fields.append(self.warp(ds,np.where(np.isfinite(a),(a==k).astype("float32"),np.nan)))\\n\'\n'
    "        '            except Exception as e:\\n'\n"
    '        \'                warnings.append(dict(date=str(y),sensor=stem,error=str(e)));fields.extend([np.full((240,240),np.nan,"float32") for _ in classes])\\n\'\n'
    '        \'        st=np.stack([a[self.mask] for a in fields],axis=1).astype("float32")\\n\'\n'
    "        '        assert st.shape[1]==len(STATIC_FIELDS)\\n'\n"
    "        '        extra=np.stack([built15[self.mask],built20[self.mask],built25[self.mask]],axis=1)\\n'\n"
    "        '        return st,extra\\n'\n"
    "        '    def optical(self,ds,idx):\\n'\n"
    "        '        from rasterio.warp import reproject,Resampling\\n'\n"
    '        \'        v,c,nd=read(ds,[idx[k] for k in ("valid","snow_candidate","ndsi_x10000")])\\n\'\n'
    "        '        good=(v==1)&((c==0)|(c==1))&(np.abs(nd)<=10000)\\n'\n"
    '        \'        if "SCL" in idx:\\n\'\n'
    '        \'            scl=read(ds,idx["SCL"]);good&=np.isin(scl,[4,5,11])\\n\'\n'
    '        \'        elif "QA_PIXEL" in idx:\\n\'\n'
    '        \'            qa=read(ds,idx["QA_PIXEL"]);ok=np.isfinite(qa)\\n\'\n'
    '        \'            flags=np.where(ok,qa,0).astype("uint32")\\n\'\n'
    "        '            good&=ok&((flags & 31)==0)&((flags & 128)==0)\\n'\n"
    '        \'        else:raise ValueError("Original optical QA band absent")\\n\'\n'
    '        \'        src=np.where(good,c,255).astype("uint8")\\n\'\n'
    '        \'        dst=np.full(self.land.shape,255,"uint8")\\n\'\n'
    "        '        reproject(src,dst,src_transform=ds.transform,src_crs=ds.crs,src_nodata=255,dst_transform=self.fine,dst_crs=self.crs,dst_nodata=255,resampling=Resampling.nearest)\\n'\n"
    "        '        n=self.blocks(self.land&(dst<2));snow=self.blocks(self.land&(dst==1));weight=n/np.maximum(1,self.landfrac*100)\\n'\n"
    "        '        weight[weight<.5]=0\\n'\n"
    "        '        return np.stack([(snow/np.maximum(n,1))[self.mask],weight[self.mask]],axis=1)\\n'\n"
    "        '    def modis(self,ds,idx,snow,night=False):\\n'\n"
    "        '        key=(ds.transform,ds.shape)\\n'\n"
    "        '        if key not in self.mapping:\\n'\n"
    '        \'            if not np.isclose(ds.res[0],463.31271653*(1 if snow else 2),rtol=1e-4):raise ValueError("Unexpected MODIS native resolution")\\n\'\n'
    "        '            c,r=(~ds.transform)*self.xy;r=np.floor(r).astype(int);c=np.floor(c).astype(int)\\n'\n"
    "        '            inside=(r>=0)&(r<ds.height)&(c>=0)&(c<ds.width)\\n'\n"
    '        \'            if inside.mean()<.98:raise ValueError("MODIS registration mismatch")\\n\'\n'
    "        '            self.mapping[key]=(r.clip(0,ds.height-1),c.clip(0,ds.width-1),inside)\\n'\n"
    "        '        r,c,inside=self.mapping[key]\\n'\n"
    '        \'        fields=("NDSI_QAfiltered","valid") if snow else (("night_C","night_valid") if night else ("day_C","day_valid"))\\n\'\n'
    "        '        z,v=read(ds,[idx[k] for k in fields])[:,r,c]\\n'\n"
    "        '        ok=inside&(v==1)&np.isfinite(z)&((z>=0)&(z<=100) if snow else (z>=-75)&(z<=65))\\n'\n"
    '        \'        return np.where(ok,z/(100 if snow else 1),np.nan).astype("float32")\\n\'\n'
    "        '    def meteorology(self,ds,ix,day,warnings):\\n'\n"
    "        '        req=MET_FIELDS[:3]; n=len(self.ids)\\n'\n"
    '        \'        count=read(ds,[ix["n_state_hours"],ix["n_flux_hours"]])\\n\'\n'
    "        '        raw=[]\\n'\n"
    '        \'        for k in MET_FIELDS+("snow_cover_fraction","SWE_m","snow_depth_m","snowmelt_mm"):\\n\'\n'
    "        '            if k not in ix:\\n'\n"
    '        \'                if k in req:raise ValueError(f"Missing required forcing {k} {day}")\\n\'\n'
    '        \'                raw.append(np.full(ds.shape,np.nan,"float32"));continue\\n\'\n'
    '        \'            v=read(ds,ix[k]);mask=count[1]==24 if k in ("snowfall_mm","SW_J_m2","precip_mm","LW_J_m2","snowmelt_mm") else count[0]==24\\n\'\n'
    "        '            v[~mask]=np.nan\\n'\n"
    "        '            raw.append(v)\\n'\n"
    "        '        raw=np.stack(raw)\\n'\n"
    '        \'        x=self.warp(ds,raw,"bilinear")[:,self.mask].T\\n\'\n'
    '        \'        if ds.crs.to_epsg()!=4326:raise ValueError("Unexpected ERA5 grid")\\n\'\n'
    "        '        col,row=(~ds.transform)*(self.lon,self.lat);points=np.column_stack([row-.5,col-.5])\\n'\n"
    "        '        missing_required=~np.isfinite(x[:,:3]).all(1)\\n'\n"
    "        '        for j in range(len(raw)):\\n'\n"
    "        '            missing=~np.isfinite(x[:,j]);rr,cc=np.where(np.isfinite(raw[j]))\\n'\n"
    "        '            if missing.any() and len(rr):\\n'\n"
    "        '                dist,idx=cKDTree(np.column_stack([rr,cc])).query(points[missing])\\n'\n"
    "        '                ii=np.flatnonzero(missing);good=dist<=1.5\\n'\n"
    "        '                x[ii[good],j]=raw[j,rr[idx[good]],cc[idx[good]]]\\n'\n"
    '        \'        if not np.isfinite(x[:,:3]).all():raise ValueError("Required ERA5 forcing unavailable within 1.5 native-cell units: "+day)\\n\'\n'
    '        \'        if missing_required.any():warnings.append(dict(date=day,sensor="ERA5_nearest",error=f"{missing_required.sum()} cells required bounded coastal fallback"))\\n\'\n'
    '        \'        for k in ("snowfall_mm","SW_J_m2","LW_J_m2","precip_mm","PDD_C_day"):\\n\'\n'
    "        '            j=MET_FIELDS.index(k);x[:,j]=np.maximum(x[:,j],0)\\n'\n"
    '        \'        x[:,MET_FIELDS.index("SW_J_m2")]*=1e-6;x[:,MET_FIELDS.index("LW_J_m2")]*=1e-6\\n\'\n'
    "        '        era=x[:,len(MET_FIELDS):];era[:,0]=np.where((era[:,0]>=0)&(era[:,0]<=100),era[:,0]/100,np.nan)\\n'\n"
    "        '        era[:,1:3]*=1000\\n'\n"
    "        '        return x[:,:len(MET_FIELDS)],era\\n'\n"
    "        '    def month(self,m,days,warnings):\\n'\n"
    "        '        rio=require_rio();n=len(self.ids);met=[];sat=[];obs=[];era=[]\\n'\n"
    "        '        with ExitStack() as stack:\\n'\n"
    "        '            datasets={}\\n'\n"
    "        '            for s in PRODUCT_MONTHLY:\\n'\n"
    "        '                try:\\n'\n"
    '        \'                    ds=stack.enter_context(rio.open(path_for(self.city,f"{s}_{m}")));datasets[s]=(ds,labels(ds))\\n\'\n'
    "        '                except Exception as e:\\n'\n"
    '        \'                    if s=="ERA5_daily":raise\\n\'\n'
    "        '                    warnings.append(dict(date=m,sensor=s,error=str(e)))\\n'\n"
    "        '            for d in days:\\n'\n"
    '        \'                ds,ix=datasets["ERA5_daily"];a,b=self.meteorology(ds,ix[d],d,warnings);met.append(a);era.append(b)\\n\'\n'
    '        \'                z=np.zeros((n,4),"float32")\\n\'\n'
    "        '                for j,s in enumerate(SENSORS[:2]):\\n'\n"
    "        '                    if s in datasets:\\n'\n"
    "        '                        ds,ix=datasets[s]\\n'\n"
    "        '                        if d in ix:\\n'\n"
    "        '                            try:z[:,2*j:2*j+2]=self.optical(ds,ix[d])\\n'\n"
    "        '                            except Exception as e:warnings.append(dict(date=d,sensor=s,error=str(e)))\\n'\n"
    "        '                obs.append(z)\\n'\n"
    '        \'                z=np.full((n,6),np.nan,"float32")\\n\'\n'
    "        '                for j,(s,snow,night) in enumerate([(SENSORS[2],True,False),(SENSORS[3],True,False),(SENSORS[4],False,False),(SENSORS[4],False,True),(SENSORS[5],False,False),(SENSORS[5],False,True)]):\\n'\n"
    "        '                    if s in datasets:\\n'\n"
    "        '                        ds,ix=datasets[s]\\n'\n"
    "        '                        if d in ix:\\n'\n"
    "        '                            try:z[:,j]=self.modis(ds,ix[d],snow,night)\\n'\n"
    "        '                            except Exception as e:warnings.append(dict(date=d,sensor=s,error=str(e)))\\n'\n"
    "        '                sat.append(z)\\n'\n"
    '        \'        return dict(met=np.asarray(met,dtype="float16"),sat=np.asarray(sat,dtype="float16"),obs=np.asarray(obs,dtype="float16"),era=np.asarray(era,dtype="float16"))\\n\'\n'
    "        '\\n'\n"
    "        'def cache_dir(c,y):return CACHE/c/str(y)\\n'\n"
    "        'def npz_atomic(p,**arrays):\\n'\n"
    '        \'    t=Path(p).with_suffix(".partial")\\n\'\n'
    '        \'    with t.open("wb") as f:np.savez_compressed(f,**arrays)\\n\'\n'
    "        '    t.replace(p)\\n'\n"
    "        'def prepare(c,y,g):\\n'\n"
    "        '    root=cache_dir(c,y);root.mkdir(parents=True,exist_ok=True)\\n'\n"
    "        '    sig=fingerprint(product_inputs(c,y))\\n'\n"
    '        \'    marker=root/"DONE.json"\\n\'\n'
    "        '    if marker.is_file():\\n'\n"
    "        '        old=json.loads(marker.read_text())\\n'\n"
    '        \'        if old.get("schema")==SCHEMA and old.get("signature")==sig and old.get("sample_n")==SAMPLE_N and all((root/(m+".npz")).exists() for m in months(y)) and (root/"sample.npz").exists():return\\n\'\n'
    '        \'        raise RuntimeError(f"Stale cache: {root}; move it out before rebuilding after inputs/settings change")\\n\'\n'
    "        '    warn=[];static,extra=g.static(y,warn)\\n'\n"
    "        '    sample=np.sort(np.random.default_rng(stable_seed(c)).choice(len(g.ids),min(SAMPLE_N,len(g.ids)),replace=False))\\n'\n"
    '        \'    npz_atomic(root/"static.npz",static=static,extra=extra,ids=g.ids,area=g.area,indices=sample)\\n\'\n'
    "        '    sample_blocks=defaultdict(list);coverage=[]\\n'\n"
    "        '    for m in months(y):\\n'\n"
    "        '        require_disk(root);days=[d for d in dates(y) if d.startswith(m)]\\n'\n"
    '        \'        print("Cache",c,ylab(y),m,flush=True)\\n\'\n'
    "        '        a=g.month(m,days,warn)\\n'\n"
    '        \'        npz_atomic(root/(m+".npz"),**a)\\n\'\n'
    "        '        for k,z in a.items():sample_blocks[k].append(z[:,sample])\\n'\n"
    "        '        for i,d in enumerate(days):\\n'\n"
    '        \'            row=dict(city=c,winter=y,date=d,S2_area_fraction=float(np.mean(a["obs"][i,:,1]>0)),Landsat_area_fraction=float(np.mean(a["obs"][i,:,3]>0)))\\n\'\n'
    '        \'            for j,k in enumerate(SAT_FIELDS):row[k+"_available"]=float(np.isfinite(a["sat"][i,:,j]).mean())\\n\'\n'
    "        '            coverage.append(row)\\n'\n"
    '        \'    npz_atomic(root/"sample.npz",**{k:np.concatenate(v) for k,v in sample_blocks.items()},static=static[sample],extra=extra[sample],area=g.area[sample],ids=g.ids[sample])\\n\'\n'
    '        \'    csv(pd.DataFrame(warn,columns=["date","sensor","error"]),root/"warnings.csv");csv(coverage,root/"coverage.csv")\\n\'\n'
    "        '    jwrite(dict(schema=SCHEMA,signature=sig,sample_n=SAMPLE_N,days=len(dates(y)),cells=len(g.ids)),marker)\\n'\n"
    "        '\\n'\n"
    "        'def preprocess():\\n'\n"
    "        '    audit_files()\\n'\n"
    "        '    for c in CITIES:\\n'\n"
    "        '        g=Grid(c)\\n'\n"
    "        '        for y in YEARS:prepare(c,y,g)\\n'\n"
    "        '\\n'\n"
    '        \'PARAMS=("eta","urban_accumulation_penalty","ddf","urban_melt_factor","radiation_coefficient","depletion_mm","gain")\\n\'\n'
    "        'def targets(o,mode):\\n'\n"
    '        \'    if mode=="only_S2":return o[...,0],o[...,1]\\n\'\n'
    '        \'    if mode=="only_Landsat":return o[...,2],o[...,3]\\n\'\n'
    "        '    w1,w2=o[...,1],o[...,3];d=w1+w2\\n'\n"
    "        '    return (o[...,0]*w1+o[...,2]*w2)/np.maximum(d,1e-6),np.maximum(w1,w2)\\n'\n"
    "        'def physics(storage,built,met,p):\\n'\n"
    "        '    eta,pen,ddf,urban,kappa,scale,gain=p\\n'\n"
    "        '    a=met[...,1]*eta*(1-pen*built)\\n'\n"
    "        '    m=np.minimum(storage+a,ddf*(1+urban*built)*np.maximum(0,met[...,0])+kappa*met[...,2]/.334)\\n'\n"
    "        '    left=np.maximum(0,storage+a-m);prior=-np.expm1(-left/scale)\\n'\n"
    "        '    return prior,left,a,m\\n'\n"
    "        'def update(prior,left,y,w,p):\\n'\n"
    "        '    target=prior+p[-1]*w*(y-prior)\\n'\n"
    "        '    desired=-p[-2]*np.log1p(-np.clip(target,0,.99999))\\n'\n"
    "        '    inc=np.where(w>0,np.clip(desired-left,-3,3),0)\\n'\n"
    "        '    state=np.maximum(0,left+inc)\\n'\n"
    "        '    return state,state-left\\n'\n"
    "        '\\n'\n"
    "        'def load_sample(c,y):\\n'\n"
    '        \'    with np.load(cache_dir(c,y)/"sample.npz",allow_pickle=False) as d:return {k:d[k].astype("float32" if k!="ids" else "int64") for k in d.files}\\n\'\n'
    "        '\\n'\n"
    "        'def calibration_score(keys,candidates,mode):\\n'\n"
    "        '    sums=np.zeros(len(candidates));den=0.\\n'\n"
    "        '    p=candidates.T[:,:,None]\\n'\n"
    "        '    for c,y in keys:\\n'\n"
    '        \'        d=load_sample(c,y);met=d["met"];obs=d["obs"];b=d["static"][:,1];area=d["area"]\\n\'\n'
    '        \'        storage=np.zeros((len(candidates),len(b)),"float32")\\n\'\n'
    "        '        for a,o in zip(met,obs):\\n'\n"
    "        '            z,w=targets(o,mode);pred,left,_,_=physics(storage,b,a,p)\\n'\n"
    "        '            wt=w*area\\n'\n"
    '        \'            sums+=np.sum((pred-z)**2*wt,axis=1,dtype="float64");den+=float(wt.sum())\\n\'\n'
    "        '            storage,_=update(pred,left,z,w,p)\\n'\n"
    '        \'    if den<=0:raise ValueError("No valid training targets")\\n\'\n'
    "        '    return 100*np.sqrt(sums/den)\\n'\n"
    "        '\\n'\n"
    "        'def calibrate(train,valid,mode):\\n'\n"
    "        '    rng=np.random.default_rng(51);lo=[.55,0,1,0,0,1,.1];hi=[1,.6,6,1,.035,12,.85]\\n'\n"
    '        \'    cand=rng.uniform(lo,hi,(PHYS_TRIALS,7)).astype("float32")\\n\'\n'
    "        '    cand[0]=[1,0,3,0,0,5,0]\\n'\n"
    "        '    t=calibration_score(train,cand,mode);idx=np.argsort(t)[:min(8,len(t))];v=calibration_score(valid,cand[idx],mode)\\n'\n"
    "        '    sel=idx[np.argmin(v)]\\n'\n"
    '        \'    df=pd.DataFrame(cand,columns=PARAMS);df["train_RMSE_pp"]=t;df["validation_RMSE_pp"]=np.nan;df.loc[idx,"validation_RMSE_pp"]=v;df["selected"]=df.index==sel\\n\'\n'
    "        '    return cand[sel],df\\n'\n"
    "        '\\n'\n"
    "        'def feature_mask(name,mode):\\n'\n"
    "        '    use=np.ones(len(FEATURES),bool)\\n'\n"
    "        '    for i,k in enumerate(FEATURES):\\n'\n"
    '        \'        if mode=="only_Landsat" and k.startswith("S2_summer"):use[i]=False\\n\'\n'
    '        \'        if name=="no_MODIS_snow" and k in SAT_FIELDS[:2]:use[i]=False\\n\'\n'
    '        \'        if name=="no_MODIS_LST" and k in SAT_FIELDS[2:]:use[i]=False\\n\'\n'
    '        \'        if name=="no_urban_context" and k in STATIC_FIELDS:use[i]=False\\n\'\n'
    '        \'        if name=="no_summer_VIIRS" and (k.startswith("S2_summer") or k.startswith("VIIRS")):use[i]=False\\n\'\n'
    '        \'        if name=="no_physical_anchor" and k in ("physical_prior","latent_prior_mm","three_day_rule"):use[i]=False\\n\'\n'
    '        \'        if name=="weather_physics_only" and (k in SAT_FIELDS or k in STATIC_FIELDS):use[i]=False\\n\'\n'
    "        '    return use\\n'\n"
    "        '\\n'\n"
    "        'def state_initial(n):\\n'\n"
    '        \'    return [np.zeros(n,"float32"),np.zeros(n,"float32"),np.zeros(n,"int16"),np.zeros(n,"float32")]\\n\'\n'
    "        'def features_for_day(met,sat,st,state,p,i):\\n'\n"
    "        '    store,last,age,lastw=state\\n'\n"
    "        '    prior,left,a,m=physics(store,st[:,1],met,p)\\n'\n"
    "        '    rule=np.where((age>0)&(age<=3),last,prior)\\n'\n"
    '        \'    x=np.column_stack([prior,left,last,np.minimum(age,60),lastw,rule,np.full(len(prior),(i+1)/213),met,sat,st]).astype("float32")\\n\'\n'
    '        \'    if x.shape[1]!=len(FEATURES):raise AssertionError("Feature mismatch")\\n\'\n'
    "        '    return x,prior,left,rule,a,m\\n'\n"
    "        'def next_state(state,prior,left,y,w,p):\\n'\n"
    "        '    store,inc=update(prior,left,y,w,p);hist=w>0\\n'\n"
    '        \'    return [store,np.where(hist,y,state[1]),np.where(hist,1,np.where(state[2]>0,state[2]+1,0)).astype("int16"),np.where(hist,w,state[3])],inc\\n\'\n'
    "        'def training_rows(keys,p,mode,seed,cap):\\n'\n"
    "        '    xx=[];yy=[];ww=[]\\n'\n"
    "        '    for c,y in keys:\\n'\n"
    '        \'        d=load_sample(c,y);state=state_initial(len(d["static"]));rng=np.random.default_rng(stable_seed(c,y)+seed)\\n\'\n'
    '        \'        for i,(met,sat,obs) in enumerate(zip(d["met"],d["sat"],d["obs"])):\\n\'\n'
    "        '            target,w=targets(obs,mode);ix=np.flatnonzero(w>0)\\n'\n"
    "        '            if len(ix)>cap:ix=rng.choice(ix,cap,replace=False)\\n'\n"
    '        \'            x,prior,left,rule,a,m=features_for_day(met,sat,d["static"],state,p,i)\\n\'\n'
    "        '            if len(ix):\\n'\n"
    '        \'                xx.append(x[ix]);yy.append(target[ix]);ww.append(w[ix]*d["area"][ix])\\n\'\n'
    "        '            state,_=next_state(state,prior,left,target,w,p)\\n'\n"
    '        \'    if not xx:raise ValueError("Empty labels")\\n\'\n'
    "        '    return np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)\\n'\n"
    "        '\\n'\n"
    "        'def spec():\\n'\n"
    "        '    allc=list(CITIES);sp=[]\\n'\n"
    '        \'    def add(name,cs,mode="both",variant="full",seeds=(17,)):\\n\'\n'
    "        '        sp.append(dict(name=name,cities=list(cs),mode=mode,variant=variant,seeds=list(seeds)))\\n'\n"
    '        \'    add("regional_full",allc,seeds=SEEDS)\\n\'\n'
    '        \'    for p,cs in PROVINCES.items():add("heldout_"+p,[c for c in allc if c not in cs])\\n\'\n'
    '        \'    add("holdout_Landsat",allc,"only_S2");add("holdout_S2",allc,"only_Landsat")\\n\'\n'
    "        '    if TRAIN_ABLATIONS:\\n'\n"
    '        \'        for v in ("no_MODIS_snow","no_MODIS_LST","no_urban_context","no_summer_VIIRS","no_physical_anchor","weather_physics_only"):add("ablation_"+v,allc,variant=v,seeds=SEEDS)\\n\'\n'
    "        '    return sp\\n'\n"
    "        '\\n'\n"
    '        \'def modeldir(name):return OUT/"models"/name\\n\'\n'
    "        'def train_all():\\n'\n"
    '        \'    specs=spec();jwrite(specs,OUT/"model_experiments.json")\\n\'\n'
    "        '    for s in specs:\\n'\n"
    '        \'        root=modeldir(s["name"]);root.mkdir(parents=True,exist_ok=True)\\n\'\n'
    '        \'        train=[(c,y) for c in s["cities"] for y in TRAIN];valid=[(c,y) for c in s["cities"] for y in VALID]\\n\'\n'
    "        '        lock=dict(schema=SCHEMA,**s,train=train,validation=valid,feature_names=list(FEATURES),samples=SAMPLE_N,train_per_day=TRAIN_PER_DAY,trials=PHYS_TRIALS,\\n'\n"
    '        \'                  cache_signatures={f"{c}/{y}":json.loads((cache_dir(c,y)/"DONE.json").read_text())["signature"] for c,y in train+valid})\\n\'\n'
    "        '        lock=json.loads(json.dumps(lock))\\n'\n"
    '        \'        if (root/"protocol.json").is_file() and json.loads((root/"protocol.json").read_text())!=lock:raise ValueError("Model protocol changed: "+str(root))\\n\'\n'
    '        \'        jwrite(lock,root/"protocol.json")\\n\'\n'
    '        \'        if (root/"DONE.json").is_file() and all((root/f"model_{seed}.joblib").exists() for seed in s["seeds"]):\\n\'\n'
    '        \'            print("Model already fitted",s["name"]);continue\\n\'\n'
    '        \'        print("Fitting",s["name"],"training city-winters",len(train),flush=True)\\n\'\n'
    "        '        parent=root\\n'\n"
    '        \'        if s["name"].startswith("ablation_"):parent=modeldir("regional_full")\\n\'\n'
    '        \'        if (parent/"physics.json").exists():\\n\'\n'
    '        \'            p=np.array(json.loads((parent/"physics.json").read_text())["parameters"],"float32")\\n\'\n'
    '        \'            if parent!=root:shutil.copy2(parent/"physics_calibration.csv",root/"physics_calibration.csv")\\n\'\n'
    "        '        else:\\n'\n"
    '        \'            p,cal=calibrate(train,valid,s["mode"]);csv(cal,root/"physics_calibration.csv")\\n\'\n'
    '        \'        jwrite({"names":PARAMS,"parameters":p.tolist()},root/"physics.json")\\n\'\n'
    '        \'        use=feature_mask(s["variant"],s["mode"])\\n\'\n'
    '        \'        Xv,Yv,Wv=training_rows(valid,p,s["mode"],0,SAMPLE_N)\\n\'\n'
    "        '        rows=[]\\n'\n"
    '        \'        for seed in s["seeds"]:\\n\'\n'
    '        \'            X,Y,W=training_rows(train,p,s["mode"],seed,TRAIN_PER_DAY)\\n\'\n'
    "        '            model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,learning_rate=.07,l2_regularization=1.0,\\n'\n"
    "        '                      min_samples_leaf=40,early_stopping=False,random_state=seed)\\n'\n"
    "        '            with threadpool_limits(limits=NTHREADS):\\n'\n"
    "        '                model.fit(X[:,use],Y,sample_weight=W)\\n'\n"
    "        '                est=np.clip(model.predict(Xv[:,use]),0,1)\\n'\n"
    "        '            old=Xv[:,0]\\n'\n"
    '        \'            options=(1.0,) if s["variant"]=="no_physical_anchor" else (.25,.5,.75,.9)\\n\'\n'
    "        '            loss=[np.sqrt(np.average((a*est+(1-a)*old-Yv)**2,weights=Wv)) for a in options]\\n'\n"
    "        '            beta=float(options[np.argmin(loss)])\\n'\n"
    "        '            train_pred=None\\n'\n"
    "        '            with threadpool_limits(limits=NTHREADS):train_pred=np.clip(model.predict(X[:,use]),0,1)*beta+X[:,0]*(1-beta)\\n'\n"
    '        \'            rows.extend([dict(seed=seed,split="train",RMSE_pp=100*np.sqrt(np.average((train_pred-Y)**2,weights=W)),n=len(Y),beta=beta),\\n\'\n'
    '        \'                         dict(seed=seed,split="validation",RMSE_pp=100*min(loss),n=len(Yv),beta=beta)])\\n\'\n'
    "        '            obj=dict(model=model,mask=use,beta=beta,features=FEATURES)\\n'\n"
    '        \'            tmp=root/f"model_{seed}.partial";joblib.dump(obj,tmp,compress=3);tmp.replace(root/f"model_{seed}.joblib")\\n\'\n'
    "        '            del X,Y,W,train_pred\\n'\n"
    '        \'        csv(rows,root/"fit_scores.csv");jwrite(dict(name=s["name"],models=s["seeds"]),root/"DONE.json")\\n\'\n'
    "        '\\n'\n"
    "        'def load_model(name):\\n'\n"
    '        \'    root=modeldir(name);s=json.loads((root/"protocol.json").read_text());d=json.loads((root/"physics.json").read_text())\\n\'\n'
    '        \'    if not (root/"DONE.json").exists():raise FileNotFoundError(f"Incomplete model {name}")\\n\'\n'
    '        \'    models=[joblib.load(root/f"model_{seed}.joblib") for seed in s["seeds"]]\\n\'\n'
    '        \'    return s,np.array(d["parameters"],"float32"),models\\n\'\n'
    "        '\\n'\n"
    "        'def predict(models,x,prior):\\n'\n"
    "        '    z=[]\\n'\n"
    "        '    with threadpool_limits(limits=NTHREADS):\\n'\n"
    "        '        for m in models:\\n'\n"
    '        \'            e=np.clip(m["model"].predict(x[:,m["mask"]]),0,1)\\n\'\n'
    '        \'            z.append(m["beta"]*e+(1-m["beta"])*prior)\\n\'\n'
    "        '    a=np.stack(z);return np.clip(a.mean(0),0,1),a.std(0)\\n'\n"
    "        '\\n'\n"
    "        'def weighted_terms(y,w,p):\\n'\n"
    "        '    good=(w>0)&np.isfinite(y)&np.isfinite(p)\\n'\n"
    '        \'    e=(p[good]-y[good]).astype("float64");w=w[good].astype("float64")\\n\'\n'
    "        '    return dict(n=int(good.sum()),weight=w.sum(),sse=np.sum(w*e*e),sae=np.sum(w*np.abs(e)),bias=np.sum(w*e))\\n'\n"
    "        '\\n'\n"
    "        'def terms_rows(y,w,preds,area,fields):\\n'\n"
    "        '    ok=w>0\\n'\n"
    "        '    for p in preds.values():ok&=np.isfinite(p)\\n'\n"
    "        '    w=np.where(ok,w*area,0)\\n'\n"
    "        '    return [dict(**fields,method=k,**weighted_terms(y,w,p)) for k,p in preds.items()]\\n'\n"
    "        '\\n'\n"
    "        'def score_table(q,keys):\\n'\n"
    "        '    if q.empty:return pd.DataFrame()\\n'\n"
    '        \'    s=q.groupby(keys,dropna=False,as_index=False)[["n","weight","sse","sae","bias"]].sum()\\n\'\n'
    '        \'    s=s[s.weight>0].copy();s["RMSE_pp"]=100*np.sqrt(s.sse/s.weight);s["MAE_pp"]=100*s.sae/s.weight;s["bias_pp"]=100*s.bias/s.weight\\n\'\n'
    "        '    return s\\n'\n"
    "        '\\n'\n"
    "        'def sample_run(c,y,name,d,model,gap=0,mode_override=None):\\n'\n"
    '        \'    s,p,models=model;mode=s["mode"] if mode_override is None else mode_override\\n\'\n'
    '        \'    st=d["static"];area=d["area"];state=state_initial(len(st));rows=[];daily=[]\\n\'\n'
    '        \'    for i,(met,sat,obs,era,day) in enumerate(zip(d["met"],d["sat"],d["obs"],d["era"],dates(y))):\\n\'\n'
    "        '        target,w=targets(obs,mode)\\n'\n"
    "        '        x,prior,left,rule,a,m=features_for_day(met,sat,st,state,p,i);pred,sd=predict(models,x,prior)\\n'\n"
    "        '        previous=state[1];age=state[2]\\n'\n"
    '        \'        preds={"V3":pred,"calibrated_physics":prior,"persistence":previous,"gap3":rule,"ERA5":era[:,0]}\\n\'\n'
    "        '        masked=gap>0 and any(start<=i<start+gap for start in (40,115))\\n'\n"
    "        '        fields=dict(city=c,winter=y,split=split(y),province=province(c),date=day,experiment=name,gap_days=gap)\\n'\n"
    "        '        if gap==0 or masked:\\n'\n"
    '        \'            refs={"fusion":targets(obs,"both"),"Sentinel2":targets(obs,"only_S2"),"Landsat":targets(obs,"only_Landsat")}\\n\'\n'
    '        \'            if name=="holdout_S2":refs={"Sentinel2":refs["Sentinel2"]}\\n\'\n'
    '        \'            if name=="holdout_Landsat":refs={"Landsat":refs["Landsat"]}\\n\'\n'
    "        '            for r,(truth,weight) in refs.items():\\n'\n"
    '        \'                rows.extend(terms_rows(truth,weight,preds,area,dict(**fields,reference=r,region="all",age_bin="all")))\\n\'\n'
    '        \'                if gap==0 and name=="regional_full" and r=="fusion":\\n\'\n'
    '        \'                    for label,ok in [("first",age==0),("1",age==1),("2-3",(age>=2)&(age<=3)),("4-7",(age>=4)&(age<=7)),("8-14",(age>=8)&(age<=14)),("15+",age>=15)]:\\n\'\n'
    '        \'                        if np.any((weight>0)&ok):rows.extend(terms_rows(truth,weight*ok,preds,area,dict(**fields,reference=r,region="all",age_bin=label)))\\n\'\n'
    "        '        w_use=np.zeros_like(w) if masked else w\\n'\n"
    "        '        state,inc=next_state(state,prior,left,target,w_use,p)\\n'\n"
    '        \'        if np.max(np.abs(state[0]-left-inc))>1e-4:raise ArithmeticError("State closure")\\n\'\n'
    "        '    return rows\\n'\n"
    "        '\\n'\n"
    "        'def validate_all():\\n'\n"
    '        \'    root=OUT/"sample_validation";root.mkdir(parents=True,exist_ok=True)\\n\'\n'
    "        '    specs=spec()\\n'\n"
    "        '    for s in specs:\\n'\n"
    '        \'        name=s["name"];model=load_model(name)\\n\'\n'
    "        '        for c in CITIES:\\n'\n"
    '        \'            if name.startswith("heldout_") and c in s["cities"]:continue\\n\'\n'
    "        '            for y in YEARS:\\n'\n"
    '        \'                if name.startswith("ablation_") and y not in TEST:continue\\n\'\n'
    '        \'                dest=root/name/c/f"{y}.csv"\\n\'\n'
    "        '                if dest.exists():continue\\n'\n"
    '        \'                print("Validation",name,c,ylab(y),flush=True);d=load_sample(c,y)\\n\'\n'
    "        '                rows=sample_run(c,y,name,d,model)\\n'\n"
    '        \'                if name=="regional_full" and y in TEST:\\n\'\n'
    "        '                    for duration in (7,14,28):rows+=sample_run(c,y,name,d,model,gap=duration)\\n'\n"
    "        '                csv(rows,dest)\\n'\n"
    "        '\\n'\n"
    "        'def geo(path,g,names,compact=False):\\n'\n"
    '        \'    rio=require_rio();f=rio.open(path,"w",driver="GTiff",width=g.n,height=g.n,count=len(names),dtype="uint16" if compact else "float32",\\n\'\n'
    '        \'        nodata=65535 if compact else -9999,transform=g.aff,crs=g.crs,compress="deflate",tiled=True,blockxsize=128,blockysize=128,predictor=2 if compact else 3,interleave="band",BIGTIFF="IF_SAFER")\\n\'\n'
    "        '    f.descriptions=tuple(names)\\n'\n"
    "        '    if compact:f.scales=(.0001,)*len(names)\\n'\n"
    "        '    return f\\n'\n"
    "        'def write_map(f,g,i,z,compact=False):\\n'\n"
    "        '    if compact:\\n'\n"
    '        \'        if not np.isfinite(z).all():raise ValueError("Nonfinite reconstruction")\\n\'\n'
    '        \'        a=np.full(g.mask.shape,65535,"uint16");a.flat[g.ids]=np.rint(np.clip(z,0,1)*10000).astype("uint16")\\n\'\n'
    "        '    else:\\n'\n"
    '        \'        a=np.full(g.mask.shape,-9999,"float32");a.flat[g.ids]=np.where(np.isfinite(z),z,-9999)\\n\'\n'
    "        '    f.write(a,i)\\n'\n"
    "        'def mean(z,w):\\n'\n"
    "        '    ok=np.isfinite(z)&(w>0)\\n'\n"
    "        '    return float(np.average(z[ok],weights=w[ok])) if ok.any() else np.nan\\n'\n"
    "        'class Seasonal:\\n'\n"
    "        '    def __init__(self,n):\\n'\n"
    '        \'        self.v={k:np.zeros(n,"float32") for k in ("snow_days","score_sum","accumulation_mm","melt_mm","correction_mm","snowfall_mm","peak_storage_mm","optical_days","ensemble_sd_sum","snow_days_04","snow_days_06")}\\n\'\n'
    '        \'        self.first=np.zeros(n,"int16");self.last=self.first.copy();self.gone=self.first.copy();self.streak=self.first.copy();self.dry=self.first.copy()\\n\'\n'
    "        '    def add(self,i,score,a,m,inc,storage,obsw,snow,sd):\\n'\n"
    "        '        self.streak=np.where(score>=CUTOFF,self.streak+1,0);stable=self.streak>=3\\n'\n"
    "        '        self.first[(self.first==0)&stable]=i-2;self.last[stable]=i\\n'\n"
    "        '        self.dry=np.where(score<CUTOFF,self.dry+1,0);self.gone[stable]=0\\n'\n"
    "        '        ok=(self.gone==0)&(self.first>0)&(self.dry>=3);self.gone[ok]=i-2\\n'\n"
    '        \'        for k,z in [("snow_days",score>=CUTOFF),("score_sum",score),("accumulation_mm",a),("melt_mm",m),("correction_mm",inc),("snowfall_mm",snow),("optical_days",obsw>0),("ensemble_sd_sum",sd),("snow_days_04",score>=.4),("snow_days_06",score>=.6)]:self.v[k]+=z\\n\'\n'
    '        \'        self.v["peak_storage_mm"]=np.maximum(self.v["peak_storage_mm"],storage)\\n\'\n'
    "        '    def finish(self,n,storage):\\n'\n"
    "        '        v=self.v\\n'\n"
    '        \'        v["mean_analysis_score"]=v.pop("score_sum")/n;v["mean_ensemble_sd"]=v.pop("ensemble_sd_sum")/n\\n\'\n'
    '        \'        v["onset_day"]=np.where(self.first>1,self.first,np.nan)\\n\'\n'
    '        \'        v["disappearance_day"]=np.where(self.gone>0,self.gone,np.nan)\\n\'\n'
    '        \'        v["left_censored"]=(self.first==1).astype(float);v["right_censored"]=((self.first>0)&(self.gone==0)).astype(float)\\n\'\n'
    '        \'        v["no_sustained_snow"]=(self.first==0).astype(float);v["end_storage_mm"]=storage\\n\'\n'
    '        \'        v["closure_mm"]=storage-v["accumulation_mm"]+v["melt_mm"]-v["correction_mm"]\\n\'\n'
    '        \'        if np.max(np.abs(v["closure_mm"]))>.02:raise ArithmeticError("Seasonal budget closure failed")\\n\'\n'
    "        '        return v\\n'\n"
    "        '\\n'\n"
    '        \'def regional_root(c,y):return OUT/"regional_100m"/c/str(y)\\n\'\n'
    "        'def load_month(c,y,m):\\n'\n"
    '        \'    with np.load(cache_dir(c,y)/(m+".npz"),allow_pickle=False) as d:return {k:d[k].astype("float32") for k in d.files}\\n\'\n'
    "        '\\n'\n"
    "        'def density_rows(c,y,st,extra,area,v):\\n'\n"
    "        '    rows=[]\\n'\n"
    '        \'    for epoch,b in [("year_appropriate",st[:,1]),("fixed_2015",extra[:,0]),("fixed_2020",extra[:,1]),("fixed_2025_descriptive",extra[:,2])]:\\n\'\n'
    "        '        for lo,hi in [(0,1.001)]+list(zip(DENSITY[:-1],DENSITY[1:])):\\n'\n"
    "        '            ok=(b>=lo)&(b<hi)&np.isfinite(b)\\n'\n"
    "        '            if not ok.any():continue\\n'\n"
    "        '            row=dict(city=c,winter=y,split=split(y),province=province(c),density_epoch=epoch,lower=lo,upper=min(hi,1),cells=int(ok.sum()),area_km2=area[ok].sum()*.01)\\n'\n"
    "        '            for k,z in v.items():row[k]=mean(z,area*ok)\\n'\n"
    "        '            rows.append(row)\\n'\n"
    "        '    return rows\\n'\n"
    "        '\\n'\n"
    "        'def native_mapping(g,year):\\n'\n"
    "        '    rio=require_rio();rows=[]\\n'\n"
    "        '    for sensor in SENSORS[2:4]:\\n'\n"
    '        \'        with rio.open(path_for(g.city,f"{sensor}_{months(year)[0]}")) as ds:\\n\'\n'
    "        '            c,r=(~ds.transform)*g.xy;c=np.floor(c).astype(int);r=np.floor(r).astype(int)\\n'\n"
    "        '            inside=(c>=0)&(c<ds.width)&(r>=0)&(r<ds.height)\\n'\n"
    "        '            id=np.where(inside,r*ds.width+c,-1);size=ds.width*ds.height\\n'\n"
    "        '            rows.append((id,size,float(abs(ds.transform.a*ds.transform.e))))\\n'\n"
    "        '    return rows\\n'\n"
    "        'def native_terms(pred,ndsi,area,footprint):\\n'\n"
    "        '    id,size,pixelarea=footprint;ok=(id>=0)&np.isfinite(ndsi)&np.isfinite(pred)\\n'\n"
    "        '    if not ok.any():return np.empty((0,2))\\n'\n"
    "        '    w=area[ok];j=id[ok]\\n'\n"
    "        '    den=np.bincount(j,weights=w,minlength=size);a=np.bincount(j,weights=w*pred[ok],minlength=size);b=np.bincount(j,weights=w*ndsi[ok],minlength=size)\\n'\n"
    "        '    good=den*10000>=.8*pixelarea\\n'\n"
    "        '    return np.column_stack([a[good]/den[good],b[good]/den[good]])\\n'\n"
    "        '\\n'\n"
    "        'def reconstruct(c,y,g,full,nomodis=None):\\n'\n"
    "        '    dst=regional_root(c,y);dst.mkdir(parents=True,exist_ok=True)\\n'\n"
    "        '    s,p,models=full\\n'\n"
    '        \'    lock=dict(schema=SCHEMA,cache=json.loads((cache_dir(c,y)/"DONE.json").read_text())["signature"],model=[sha(modeldir("regional_full")/f"model_{seed}.joblib") for seed in s["seeds"]],daily=SAVE_DAILY)\\n\'\n'
    "        '    vf=v2_folder(c,y)\\n'\n"
    '        \'    vp=vf/"prior.tif" if vf is not None else None\\n\'\n'
    '        \'    lock["frozen_V2_prior_signature"]=fingerprint([vp]) if vp is not None and vp.exists() else None\\n\'\n'
    '        \'    marker=dst/"DONE.json"\\n\'\n'
    "        '    if marker.is_file():\\n'\n"
    "        '        if json.loads(marker.read_text())==lock:return\\n'\n"
    '        \'        raise RuntimeError("Reconstruction configuration changed: "+str(dst))\\n\'\n'
    '        \'    with np.load(cache_dir(c,y)/"static.npz",allow_pickle=False) as d:st=d["static"];extra=d["extra"];area=d["area"];ids=d["ids"]\\n\'\n'
    '        \'    if not np.array_equal(ids,g.ids):raise ValueError("Cache grid index mismatch")\\n\'\n'
    "        '    state=state_initial(len(st));season=Seasonal(len(st));daily=[];terms=[];native=[]\\n'\n"
    "        '    if nomodis is not None:\\n'\n"
    "        '        _,pn,mn=nomodis;sn=state_initial(len(st));footprints=native_mapping(g,y)\\n'\n"
    "        '    i=0\\n'\n"
    "        '    with ExitStack() as stack:\\n'\n"
    "        '        require_disk(dst)\\n'\n"
    "        '        legacy_prior=None\\n'\n"
    "        '        if vp is not None and vp.exists():\\n'\n"
    "        '            rio=require_rio();legacy_prior=stack.enter_context(rio.open(vp))\\n'\n"
    '        \'            if legacy_prior.shape!=g.mask.shape or legacy_prior.transform!=g.aff or legacy_prior.crs!=g.crs or list(legacy_prior.descriptions)!=[d+"_prior" for d in dates(y)]:\\n\'\n'
    '        \'                raise ValueError("Frozen V2 prior grid or dates differ")\\n\'\n'
    "        '        if SAVE_DAILY:\\n'\n"
    '        \'            priorfile=stack.enter_context(geo(dst/"prior.tif",g,[d+"_prior" for d in dates(y)],True))\\n\'\n'
    '        \'            postfile=stack.enter_context(geo(dst/"analysis.tif",g,[d+"_analysis" for d in dates(y)],True))\\n\'\n'
    "        '        for month in months(y):\\n'\n"
    '        \'            print("Reconstruction",c,ylab(y),month,flush=True)\\n\'\n'
    "        '            data=load_month(c,y,month)\\n'\n"
    '        \'            for met,sat,obs,era,day in zip(data["met"],data["sat"],data["obs"],data["era"],[d for d in dates(y) if d.startswith(month)]):\\n\'\n'
    '        \'                target,w=targets(obs,"both")\\n\'\n'
    "        '                x,prior,left,rule,a,m=features_for_day(met,sat,st,state,p,i)\\n'\n"
    "        '                pred,sd=predict(models,x,prior)\\n'\n"
    '        \'                previous=state[1];age=state[2];preds={"V3":pred,"calibrated_physics":prior,"persistence":previous,"gap3":rule,"ERA5":era[:,0]}\\n\'\n'
    "        '                if legacy_prior is not None:\\n'\n"
    "        '                    scale=legacy_prior.scales[i];offset=legacy_prior.offsets[i]\\n'\n"
    '        \'                    if np.issubdtype(np.dtype(legacy_prior.dtypes[i]),np.integer) and not np.isclose(scale,.0001):raise ValueError("Unexpected frozen V2 score scale")\\n\'\n'
    '        \'                    preds["V2_frozen"]=read(legacy_prior,i+1)[g.mask]*scale+offset\\n\'\n'
    '        \'                refs={"fusion":(target,w),"Sentinel2":targets(obs,"only_S2"),"Landsat":targets(obs,"only_Landsat")}\\n\'\n'
    '        \'                fields=dict(city=c,winter=y,split=split(y),province=province(c),date=day,experiment="regional_full_grid",gap_days=0)\\n\'\n'
    '        \'                for name,(z,wt) in refs.items():terms.extend(terms_rows(z,wt,preds,area,dict(**fields,reference=name,region="all",age_bin="all")))\\n\'\n'
    "        '                for lo,hi in zip(DENSITY[:-1],DENSITY[1:]):\\n'\n"
    "        '                    ok=(st[:,1]>=lo)&(st[:,1]<hi)\\n'\n"
    '        \'                    terms.extend(terms_rows(target,w*ok,preds,area,dict(**fields,reference="fusion",region=f"built_{lo}_{hi}",age_bin="all")))\\n\'\n'
    '        \'                for label,ok in [("first",age==0),("1",age==1),("2-3",(age>=2)&(age<=3)),("4-7",(age>=4)&(age<=7)),("8-14",(age>=8)&(age<=14)),("15+",age>=15)]:\\n\'\n'
    '        \'                    terms.extend(terms_rows(target,w*ok,preds,area,dict(**fields,reference="fusion",region="all",age_bin=label)))\\n\'\n'
    "        '                state,inc=next_state(state,prior,left,target,w,p)\\n'\n"
    "        '                analysis=np.clip(pred+p[-1]*w*(target-pred),0,1)\\n'\n"
    "        '                season.add(i+1,analysis,a,m,inc,state[0],w,met[:,1],sd)\\n'\n"
    "        '                if SAVE_DAILY:write_map(priorfile,g,i+1,pred,True);write_map(postfile,g,i+1,analysis,True)\\n'\n"
    "        '                row=dict(city=c,winter=y,split=split(y),date=day,ERA5=mean(era[:,0],area),ERA5_SWE_mm=mean(era[:,1],area),ERA5_snow_depth_mm=mean(era[:,2],area),ERA5_snowmelt_mm=mean(era[:,3],area),\\n'\n"
    "        '                    physical=mean(prior,area),prior=mean(pred,area),analysis=mean(analysis,area),matched_prior=mean(pred,w*area),matched_ERA5=mean(era[:,0],w*area),optical=mean(target,w*area),optical_coverage=mean((w>0),area),S2=mean(obs[:,0],obs[:,1]*area),Landsat=mean(obs[:,2],obs[:,3]*area),\\n'\n"
    "        '                    accumulation_mm=mean(a,area),melt_mm=mean(m,area),correction_mm=mean(inc,area),storage_mm=mean(state[0],area),ensemble_sd=mean(sd,area))\\n'\n"
    "        '                row.update({k:mean(sat[:,j],area) for j,k in enumerate(SAT_FIELDS)})\\n'\n"
    '        \'                row["V2_frozen"]=mean(preds["V2_frozen"],area) if "V2_frozen" in preds else np.nan\\n\'\n'
    "        '                daily.append(row)\\n'\n"
    "        '                if nomodis is not None:\\n'\n"
    "        '                    xn,q,leftn,_,_,_=features_for_day(met,sat,st,sn,pn,i);predn,_=predict(mn,xn,q)\\n'\n"
    "        '                    for j,sensor in enumerate(SENSORS[2:4]):\\n'\n"
    "        '                        xy=native_terms(predn,sat[:,j],area,footprints[j])\\n'\n"
    "        '                        if len(xy):\\n'\n"
    "        '                            native.extend(dict(city=c,winter=y,date=day,sensor=sensor,score=float(x),NDSI=float(z)) for x,z in xy)\\n'\n"
    "        '                    sn,_=next_state(sn,q,leftn,target,w,pn)\\n'\n"
    "        '                i+=1\\n'\n"
    '        \'    if i!=len(dates(y)):raise ValueError("Incomplete winter")\\n\'\n'
    '        \'    v=season.finish(i,state[0]);v["built_fraction"]=st[:,1];v["land_fraction"]=area\\n\'\n'
    '        \'    with geo(dst/"season.tif",g,list(v)) as ds:\\n\'\n'
    "        '        for i,z in enumerate(v.values(),1):write_map(ds,g,i,z)\\n'\n"
    '        \'    csv(daily,dst/"daily.csv");csv(terms,dst/"terms.csv");csv(density_rows(c,y,st,extra,area,v),dst/"density.csv")\\n\'\n'
    '        \'    csv(pd.DataFrame(native,columns=["city","winter","date","sensor","score","NDSI"]),dst/"native_MODIS_pairs.csv")\\n\'\n'
    "        '    jwrite(lock,marker)\\n'\n"
    "        '\\n'\n"
    "        'def reconstruct_all():\\n'\n"
    '        \'    full=load_model("regional_full")\\n\'\n'
    '        \'    nomodis=load_model("ablation_no_MODIS_snow") if TRAIN_ABLATIONS else None\\n\'\n'
    "        '    for c in CITIES:\\n'\n"
    "        '        g=Grid(c)\\n'\n"
    "        '        for y in YEARS:reconstruct(c,y,g,full,nomodis if y in TEST else None)\\n'\n"
    "        '\\n'\n"
    "        'def frozen_v2_all():\\n'\n"
    "        '    import legacy_v2 as v2\\n'\n"
    '        \'    old=json.loads((PREVIOUS_STUDY/"protocol.json").read_text(encoding="utf-8-sig"))\\n\'\n'
    '        \'    chosen=Path(old["source"])\\n\'\n'
    "        '    if not chosen.exists():chosen=V2_BASE/chosen.name\\n'\n"
    '        \'    if not chosen.exists():raise FileNotFoundError("Exact previously frozen Harbin V2 checkpoint folder required: "+str(chosen))\\n\'\n'
    '        \'    for seed,expected in old["weights"].items():\\n\'\n'
    '        \'        if sha(chosen/f"member_{seed}.pt")!=expected:raise ValueError("V2 checkpoint hash mismatch")\\n\'\n'
    '        \'    if sha(chosen/"settings.json")!=old["config"]:raise ValueError("V2 config mismatch")\\n\'\n'
    "        '    v2.BASE=V2_BASE;v2.RAW=RAW;v2.V2_DIR=chosen\\n'\n"
    "        '    folder,cfg,v1,params=v2.locate()\\n'\n"
    '        \'    if sha(v1/"model.json")!=old["v1"]:raise ValueError("V1 config mismatch")\\n\'\n'
    '        \'    models=v2.restore(folder,cfg["seeds"]);v2.OUT=OUT/"frozen_V2_extended";v2.OUT.mkdir(parents=True,exist_ok=True)\\n\'\n'
    "        '    v2.SAVE_DAILY=SAVE_DAILY\\n'\n"
    "        '    for c in CITIES:\\n'\n"
    '        \'        pending=[y for y in YEARS if not (PREVIOUS_STUDY/"grid_100"/c/str(y)/"DONE").exists()]\\n\'\n'
    "        '        if pending:v2.process((c,),100,tuple(pending),models,params)\\n'\n"
    "        '\\n'\n"
    "        'def v2_folder(c,y):\\n'\n"
    '        \'    a=PREVIOUS_STUDY/"grid_100"/c/str(y)\\n\'\n'
    '        \'    if (a/"DONE").is_file():return a\\n\'\n'
    '        \'    b=OUT/"frozen_V2_extended"/"grid_100"/c/str(y)\\n\'\n'
    '        \'    return b if (b/"DONE").is_file() else None\\n\'\n'
    "        '\\n'\n"
    "        'def station_eval():\\n'\n"
    '        \'    root=OUT/"reference";root.mkdir(parents=True,exist_ok=True)\\n\'\n'
    '        \'    refzip=OUT/"reference_audit"/"UrbanSnow_Reference_Audit_report.zip"\\n\'\n'
    "        '    if RUN_REFERENCE_AUDIT and not refzip.exists():\\n'\n"
    "        '        import reference_all_years as ra\\n'\n"
    '        \'        ra.HOME=HOME;ra.STUDY=OUT;ra.ROOT=OUT/"reference_audit";ra.WINTERS=YEARS\\n\'\n'
    "        '        try:ra.run()\\n'\n"
    '        \'        except Exception as e:print("NOAA audit failed:",e,flush=True)\\n\'\n'
    "        '    sources=[]\\n'\n"
    "        '    if not refzip.exists():refzip=REFERENCE_AUDIT\\n'\n"
    "        '    if refzip.exists():\\n'\n"
    "        '        with zipfile.ZipFile(refzip) as z:\\n'\n"
    '        \'            q=pd.read_csv(z.open("reference_candidates.csv"),dtype={"station_id":str,"source_flag":str});sources.append(("provisional",q))\\n\'\n'
    '        \'            if "city_coverage.csv" in z.namelist():csv(pd.read_csv(z.open("city_coverage.csv")),root/"candidate_coverage.csv")\\n\'\n'
    "        '    if APPROVED_REFERENCE.exists():\\n'\n"
    '        \'        q=pd.read_csv(APPROVED_REFERENCE,dtype={"station_id":str})\\n\'\n'
    '        \'        q=q[(pd.to_numeric(q.independent,errors="coerce")==1)&(pd.to_numeric(q.qc_pass,errors="coerce")==1)]\\n\'\n'
    '        \'        if len(q):sources.append(("user_confirmed",q))\\n\'\n'
    "        '    if not sources:return\\n'\n"
    "        '    rio=require_rio();from rasterio.warp import transform\\n'\n"
    "        '    from rasterio.windows import Window\\n'\n"
    "        '    rows=[];reject=[]\\n'\n"
    "        '    for status,q in sources:\\n'\n"
    '        \'        q=q.copy();q["datetime"]=pd.to_datetime(q.date,format="%Y-%m-%d",errors="coerce")\\n\'\n'
    '        \'        q["winter"]=q.datetime.dt.year-(q.datetime.dt.month<=4)\\n\'\n'
    "        '        q=q[q.winter.isin(YEARS)&(~q.datetime.dt.month.between(5,9))&q.city.isin(CITIES)]\\n'\n"
    '        \'        q=q[~q.duplicated(["city","station_id","date"],keep=False)]\\n\'\n'
    '        \'        for (c,y),a in q.groupby(["city","winter"]):\\n\'\n'
    '        \'            y=int(y);vp=regional_root(c,y)/"prior.tif"\\n\'\n'
    "        '            if not vp.exists():continue\\n'\n"
    "        '            f2=v2_folder(c,y)\\n'\n"
    "        '            with ExitStack() as stack:\\n'\n"
    '        \'                inputs={"V3":stack.enter_context(rio.open(vp))}\\n\'\n'
    '        \'                if f2 and (f2/"prior.tif").exists():inputs["V2"]=stack.enter_context(rio.open(f2/"prior.tif"))\\n\'\n'
    "        '                for r in a.itertuples():\\n'\n"
    "        '                    try:\\n'\n"
    '        \'                        truth=float(r.snow_present) if pd.notna(r.snow_present) and str(r.snow_present)!="" else int(float(r.snow_depth_cm)>=1)\\n\'\n'
    "        '                        if truth not in (0,1) or int(r.qc_pass)!=1:continue\\n'\n"
    "        '                        for name,ds in inputs.items():\\n'\n"
    '        \'                            x,z=transform("EPSG:4326",ds.crs,[float(r.longitude)],[float(r.latitude)])\\n\'\n'
    '        \'                            row,col=ds.index(x[0],z[0]);band=ds.descriptions.index(r.datetime.strftime("%Y%m%d")+"_prior")+1\\n\'\n'
    "        '                            if not(0<=row<ds.height and 0<=col<ds.width):continue\\n'\n"
    "        '                            value=ds.read(band,window=Window(col,row,1,1),masked=True).astype(float).filled(np.nan)[0,0]\\n'\n"
    "        '                            value=value*ds.scales[band-1]+ds.offsets[band-1]\\n'\n"
    "        '                            if np.isfinite(value) and 0<=value<=1:\\n'\n"
    '        \'                                rows.append(dict(status=status,city=c,winter=y,split=split(y),station_id=r.station_id,date=r.date,method=name,truth=int(truth),score=value,source=getattr(r,"source_flag","unknown")))\\n\'\n'
    "        '                    except Exception as e:reject.append(dict(status=status,city=c,date=r.date,error=str(e)))\\n'\n"
    '        \'    m=pd.DataFrame(rows);csv(m,root/"station_pairs.csv");csv(pd.DataFrame(reject,columns=["status","city","date","error"]),root/"rejected.csv")\\n\'\n'
    "        '    if m.empty:return\\n'\n"
    "        '    metrics=[]\\n'\n"
    "        '    def ratio(a,b):return a/b if b else np.nan\\n'\n"
    '        \'    for level,keys in [("pooled",["status","method"]),("split",["status","method","split"]),("city",["status","method","city"]),("source",["status","method","source"])]:\\n\'\n'
    "        '        for key,z in m.groupby(keys):\\n'\n"
    "        '            for threshold in (.4,.5,.6):\\n'\n"
    "        '                tn,fp,fn,tp=np.bincount(z.truth.to_numpy()*2+(z.score.to_numpy()>=threshold).astype(int),minlength=4)\\n'\n"
    "        '                se=ratio(tp,tp+fn);sp=ratio(tn,tn+fp)\\n'\n"
    "        '                metrics.append(dict(level=level,**dict(zip(keys,key if isinstance(key,tuple) else (key,))),threshold=threshold,pairs=len(z),tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=se,specificity=sp,balanced_accuracy=(se+sp)/2,CSI=ratio(tp,tp+fp+fn),accuracy=(tp+tn)/len(z),always_snow=z.truth.mean()))\\n'\n"
    '        \'    csv(metrics,root/"station_metrics.csv")\\n\'\n'
    "        '\\n'\n"
    "        'def savefig(fig,p):\\n'\n"
    "        '    p.parent.mkdir(parents=True,exist_ok=True)\\n'\n"
    '        \'    for ext in (".png",".pdf"):fig.savefig(p.with_suffix(ext),dpi=DPI,bbox_inches="tight")\\n\'\n'
    "        '    plt.close(fig)\\n'\n"
    "        'def read_completed():\\n'\n"
    "        '    tr=[];day=[];density=[];native=[];warn=[];coverage=[];support=[]\\n'\n"
    "        '    for c in CITIES:\\n'\n"
    "        '        for y in YEARS:\\n'\n"
    '        \'            root=regional_root(c,y);ok=(root/"DONE.json").exists()\\n\'\n'
    "        '            support.append(dict(city=c,winter=y,split=split(y),complete=ok,frozen_V2=v2_folder(c,y) is not None))\\n'\n"
    '        \'            if (cache_dir(c,y)/"DONE.json").exists():\\n\'\n'
    '        \'                coverage.append(pd.read_csv(cache_dir(c,y)/"coverage.csv"))\\n\'\n'
    '        \'                w=pd.read_csv(cache_dir(c,y)/"warnings.csv")\\n\'\n'
    "        '                if len(w):warn.append(w.assign(city=c,winter=y))\\n'\n"
    "        '            if ok:\\n'\n"
    '        \'                tr.append(pd.read_csv(root/"terms.csv"));day.append(pd.read_csv(root/"daily.csv"));density.append(pd.read_csv(root/"density.csv"))\\n\'\n'
    '        \'                n=pd.read_csv(root/"native_MODIS_pairs.csv")\\n\'\n'
    "        '                if len(n):native.append(n)\\n'\n"
    "        '    cat=lambda x:pd.concat(x,ignore_index=True) if x else pd.DataFrame()\\n'\n"
    '        \'    samples=[pd.read_csv(p) for p in (OUT/"sample_validation").glob("*/*/*.csv")]\\n\'\n'
    "        '    return cat(tr),cat(day),cat(density),cat(native),cat(warn),cat(coverage),pd.DataFrame(support),cat(samples)\\n'\n"
    "        '\\n'\n"
    "        'def overview(c,daily,figdir):\\n'\n"
    '        \'    rio=require_rio();fig=plt.figure(figsize=(12,16),layout="constrained")\\n\'\n'
    "        '    gs=fig.add_gridspec(8,2,width_ratios=[4.4,1.15]);axs=[];ims=[]\\n'\n"
    "        '    for i,y in enumerate(YEARS):\\n'\n"
    "        '        a=fig.add_subplot(gs[i,0]);b=fig.add_subplot(gs[i,1]);axs.append(a)\\n'\n"
    "        '        q=daily[(daily.city==c)&(daily.winter==y)].copy()\\n'\n"
    '        \'        a.set_title(f"{ylab(y)}  {split(y)}",loc="left",fontweight="bold")\\n\'\n'
    '        \'        if q.empty:a.text(.5,.5,"Not completed",ha="center",transform=a.transAxes);b.axis("off");continue\\n\'\n'
    '        \'        d=pd.to_datetime(q.date.astype(str),format="%Y%m%d")\\n\'\n'
    '        \'        a.plot(d,q.ERA5,c="#bd8860",lw=1.1,label="ERA5 snow fraction")\\n\'\n'
    '        \'        a.plot(d,q.physical,c="#84909d",lw=.9,label="Calibrated physics")\\n\'\n'
    '        \'        a.plot(d,q.prior,c="#635d9c",lw=1.0,label="V3 prior")\\n\'\n'
    '        \'        if "V2_frozen" in q:a.plot(d,q.V2_frozen,c="#8e98ab",lw=.8,ls="--",label="Frozen V2 prior")\\n\'\n'
    '        \'        a.plot(d,q.analysis,c="#087d82",lw=1.5,label="V3 updated")\\n\'\n'
    '        \'        a.scatter(d,q.S2,marker="o",s=9,c="#202b30",label="S2 (observed subset)")\\n\'\n'
    '        \'        a.scatter(d,q.Landsat,marker="^",s=10,c="#bd7633",label="Landsat (observed subset)")\\n\'\n'
    '        \'        a.plot(d,q.matched_prior,ls="none",marker=".",ms=2.5,c="#8654a2",alpha=.7,label="V3 prior (matched subset)")\\n\'\n'
    '        \'        a.set_xlim(pd.Timestamp(f"{y}-10-01"),pd.Timestamp(f"{y+1}-04-30"));a.set_ylim(-.03,1.04)\\n\'\n'
    '        \'        a.xaxis.set_major_locator(mdates.MonthLocator());a.xaxis.set_major_formatter(mdates.DateFormatter("%b"));a.set_ylabel("Snow score / fraction")\\n\'\n'
    '        \'        a.grid(alpha=.22);p=regional_root(c,y)/"season.tif"\\n\'\n'
    "        '        if p.exists():\\n'\n"
    "        '            with rio.open(p) as ds:\\n'\n"
    '        \'                a0=read(ds,ds.descriptions.index("mean_analysis_score")+1)\\n\'\n'
    '        \'            im=b.imshow(a0,cmap="viridis",vmin=0,vmax=1,interpolation="nearest");ims.append(im)\\n\'\n'
    '        \'        b.set_title("Mean updated score",fontsize=9);b.set_xticks([]);b.set_yticks([])\\n\'\n'
    '        \'        if i==0:a.legend(loc="upper center",ncol=4,fontsize=7.0,frameon=False,bbox_to_anchor=(.5,1.01))\\n\'\n'
    '        \'    if ims:fig.colorbar(ims[-1],ax=[fig.axes[i] for i in range(1,16,2)],shrink=.6,label="Snow score")\\n\'\n'
    '        \'    fig.suptitle(c+" | Eight-winter reconstruction at 100 m",fontsize=16,fontweight="bold")\\n\'\n'
    '        \'    savefig(fig,figdir/f"overview_{c}")\\n\'\n'
    "        '\\n'\n"
    '        \'def bootstrap_paired(q,baseline,metric="RMSE",B=1000,block=14):\\n\'\n'
    '        \'    rng=np.random.default_rng(42+block);methods=["V3",baseline]\\n\'\n'
    "        '    total=np.zeros((B,2,3))\\n'\n"
    '        \'    for y,r in q.groupby("winter"):\\n\'\n'
    '        \'        idx=pd.MultiIndex.from_product([dates(int(y)),methods],names=["date","method"])\\n\'\n'
    '        \'        z=r.assign(date=r.date.astype(str)).groupby(["date","method"])[["sse","sae","weight"]].sum().reindex(idx,fill_value=0).to_numpy().reshape(-1,2,3)\\n\'\n'
    "        '        n=len(z);starts=rng.integers(0,n,(B,int(np.ceil(n/block))))\\n'\n"
    "        '        pos=((starts[:,:,None]+np.arange(block))%n).reshape(B,-1)[:,:n]\\n'\n"
    "        '        f=np.zeros((B,n),np.int16);np.add.at(f,(np.arange(B)[:,None],pos),1)\\n'\n"
    '        \'        total+=np.einsum("bd,dmk->bmk",f,z)\\n\'\n'
    '        \'    with np.errstate(divide="ignore",invalid="ignore"):\\n\'\n'
    '        \'        v=100*(np.sqrt(total[:,:,0]/total[:,:,2]) if metric=="RMSE" else total[:,:,1]/total[:,:,2])\\n\'\n'
    "        '    gain=v[:,1]-v[:,0];gain=gain[np.isfinite(gain)]\\n'\n"
    "        '    return np.percentile(gain,[2.5,50,97.5]) if len(gain) else (np.nan,)*3\\n'\n"
    "        '\\n'\n"
    "        'def summarize():\\n'\n"
    "        '    tr,daily,density,native,warn,coverage,support,sample=read_completed()\\n'\n"
    '        \'    figdir=OUT/"figures";tables=OUT/"tables";figdir.mkdir(parents=True,exist_ok=True);tables.mkdir(exist_ok=True)\\n\'\n'
    '        \'    sheets={"run_completeness":support,"input_warnings":warn,"satellite_availability_daily":coverage}\\n\'\n'
    "        '    fit=[]\\n'\n"
    '        \'    for f in (OUT/"models").glob("*/fit_scores.csv"):fit.append(pd.read_csv(f).assign(experiment=f.parent.name))\\n\'\n'
    '        \'    if fit:sheets["model_fit_train_validation"]=pd.concat(fit,ignore_index=True)\\n\'\n'
    "        '    if not coverage.empty:\\n'\n"
    '        \'        covcols=[k for k in coverage if k.endswith("_available") or k.endswith("_area_fraction")]\\n\'\n'
    '        \'        cov=coverage.groupby(["city","winter"])[covcols].mean().reset_index()\\n\'\n'
    '        \'        sheets["satellite_availability_winter"]=cov\\n\'\n'
    '        \'        v=cov.groupby("winter")[covcols].mean().reindex(YEARS)\\n\'\n'
    '        \'        fig,a=plt.subplots(figsize=(10,4.8),layout="constrained");im=a.imshow(v.T,cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")\\n\'\n'
    '        \'        a.set_yticks(range(len(covcols)),[k.replace("_available","").replace("_area_fraction","") for k in covcols])\\n\'\n'
    "        '        a.set_xticks(range(len(YEARS)),[ylab(y) for y in YEARS])\\n'\n"
    '        \'        fig.colorbar(im,ax=a,label="Mean daily fraction of active cells with valid observations");a.set_title("Multisensor availability over the eight winters")\\n\'\n'
    '        \'        savefig(fig,figdir/"Fig_Multisensor_coverage")\\n\'\n'
    "        '    if not tr.empty:\\n'\n"
    '        \'        q=tr[(tr.reference=="fusion")&(tr.region=="all")&(tr.age_bin=="all")]\\n\'\n'
    '        \'        sheets["all_year_city_scores"]=score_table(q,["city","province","winter","split","method"])\\n\'\n'
    '        \'        support_v2=q[q.method=="V2_frozen"][["city","winter","date"]].drop_duplicates()\\n\'\n'
    "        '        if len(support_v2):\\n'\n"
    '        \'            paired=q.merge(support_v2,on=["city","winter","date"])\\n\'\n'
    '        \'            sheets["V2_paired_subset_scores"]=score_table(paired,["split","method"])\\n\'\n'
    '        \'        common=q if len(support_v2)==len(q[q.method=="V3"]) else q[q.method!="V2_frozen"]\\n\'\n'
    '        \'        sheets["split_pooled_scores"]=score_table(common,["split","method"])\\n\'\n'
    '        \'        sheets["winter_pooled_scores"]=score_table(common,["winter","split","method"])\\n\'\n'
    '        \'        sheets["sensor_specific_scores"]=score_table(tr[(tr.region=="all")&(tr.age_bin=="all")],["city","winter","split","reference","method"])\\n\'\n'
    '        \'        sheets["density_skill"]=score_table(tr[(tr.reference=="fusion")&(tr.region!="all")],["city","winter","split","region","method"])\\n\'\n'
    '        \'        sheets["natural_gap_skill"]=score_table(tr[(tr.reference=="fusion")&(tr.age_bin!="all")],["split","age_bin","method"])\\n\'\n'
    "        '        boot=[]\\n'\n"
    '        \'        for base in ["calibrated_physics","persistence","gap3","ERA5","V2_frozen"]:\\n\'\n'
    '        \'            z=q[(q.split=="test")&q.method.isin(["V3",base])]\\n\'\n'
    '        \'            common=z.groupby(["city","winter","date"]).method.nunique().reset_index(name="nmethod")\\n\'\n'
    '        \'            z=z.merge(common[common.nmethod==2].drop(columns="nmethod"),on=["city","winter","date"])\\n\'\n'
    "        '            if z.empty:continue\\n'\n"
    "        '            for block in (7,14,28):\\n'\n"
    '        \'                for metric in ("RMSE","MAE"):\\n\'\n'
    "        '                    lo,mid,hi=bootstrap_paired(z,base,metric,block=block)\\n'\n"
    "        '                    boot.append(dict(baseline=base,metric=metric,block_days=block,lower_pp=lo,median_pp=mid,upper_pp=hi))\\n'\n"
    '        \'        sheets["test_temporal_intervals"]=pd.DataFrame(boot)\\n\'\n'
    '        \'        p=sheets["all_year_city_scores"];a=p[p.method=="V3"].pivot(index="city",columns="winter",values="RMSE_pp").reindex(index=CITIES,columns=YEARS)\\n\'\n'
    '        \'        fig,ax=plt.subplots(figsize=(11,6),layout="constrained");im=ax.imshow(a,cmap="YlGnBu",aspect="auto",vmin=0)\\n\'\n'
    "        '        for i in range(len(a)):\\n'\n"
    "        '            for j in range(len(YEARS)):\\n'\n"
    "        '                v=a.iloc[i,j]\\n'\n"
    '        \'                if np.isfinite(v):ax.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if v>np.nanmax(a)*.65 else "#222",fontsize=9)\\n\'\n'
    '        \'        ax.set_yticks(range(len(a)),a.index);ax.set_xticks(range(len(YEARS)),[ylab(y)+"\\\\n"+split(y) for y in YEARS]);fig.colorbar(im,ax=ax,label="RMSE (pp)")\\n\'\n'
    '        \'        ax.set_title("Full-grid regional V3 pre-update agreement with optical proxy");savefig(fig,figdir/"Fig_Regional_temporal_skill")\\n\'\n'
    '        \'        v=sheets["winter_pooled_scores"];fig,ax=plt.subplots(figsize=(10,4.7),layout="constrained")\\n\'\n'
    '        \'        for m,g in v.groupby("method"):ax.plot(g.winter,g.RMSE_pp,marker="o",label=m)\\n\'\n'
    '        \'        ax.axvline(2021.5,ls=":",color=".5");ax.axvline(2022.5,ls=":",color=".5")\\n\'\n'
    '        \'        ax.set_xticks(YEARS,[ylab(y) for y in YEARS]);ax.set_ylabel("RMSE (pp)");ax.legend(ncol=3,frameon=False);ax.grid(alpha=.25)\\n\'\n'
    '        \'        ax.set_title("All eight winters | training, validation and temporal test");savefig(fig,figdir/"Fig_All_winter_model_skill")\\n\'\n'
    "        '    if not sample.empty:\\n'\n"
    '        \'        q=sample[(sample.region=="all")&(sample.age_bin=="all")]\\n\'\n'
    '        \'        sheets["sample_validation_scores"]=score_table(q,["experiment","city","province","winter","split","gap_days","reference","method"])\\n\'\n'
    '        \'        sheets["spatiotemporal_test"]=score_table(q[(q.experiment.str.startswith("heldout_"))&(q.split=="test")&(q.reference=="fusion")&(q.gap_days==0)],["province","method"])\\n\'\n'
    '        \'        sheets["spatial_all_winters"]=score_table(q[q.experiment.str.startswith("heldout_")&(q.reference=="fusion")],["province","winter","split","method"])\\n\'\n'
    '        \'        sheets["withheld_sensor_scores"]=score_table(q[q.experiment.str.startswith("holdout_")],["experiment","winter","split","reference","method"])\\n\'\n'
    '        \'        sheets["synthetic_gap_scores"]=score_table(q[(q.experiment=="regional_full")&(q.reference=="fusion")&(q.gap_days>0)],["gap_days","method"])\\n\'\n'
    '        \'        sheets["regional_retrained_ablation"]=score_table(q[q.experiment.str.startswith("ablation_")|(q.experiment.eq("regional_full")&q.split.eq("test")&q.gap_days.eq(0))].query("reference==\\\'fusion\\\'"),["experiment","method"])\\n\'\n'
    "        '        intervals=[]\\n'\n"
    '        \'        scopes={"province_holdout_test":q[(q.experiment.str.startswith("heldout_"))&(q.split=="test")&(q.reference=="fusion")],\\n\'\n'
    '        \'                "Landsat_withheld_test":q[(q.experiment=="holdout_Landsat")&(q.split=="test")],\\n\'\n'
    '        \'                "S2_withheld_test":q[(q.experiment=="holdout_S2")&(q.split=="test")]}\\n\'\n'
    '        \'        for days in (7,14,28):scopes[f"optical_gap_{days}d"]=q[(q.experiment=="regional_full")&(q.gap_days==days)&(q.reference=="fusion")]\\n\'\n'
    "        '        for label,z in scopes.items():\\n'\n"
    '        \'            for base in ("calibrated_physics","persistence","gap3","ERA5"):\\n\'\n'
    '        \'                t=z[z.method.isin(["V3",base])]\\n\'\n'
    "        '                if len(t) and t.weight.sum()>0:\\n'\n"
    "        '                    lo,mid,hi=bootstrap_paired(t,base,block=14)\\n'\n"
    "        '                    intervals.append(dict(scope=label,baseline=base,lower_pp=lo,median_pp=mid,upper_pp=hi))\\n'\n"
    '        \'        sheets["blocked_test_intervals"]=pd.DataFrame(intervals)\\n\'\n'
    "        '        ab=[]\\n'\n"
    '        \'        full=q[(q.experiment=="regional_full")&(q.split=="test")&(q.reference=="fusion")&(q.gap_days==0)&(q.method=="V3")]\\n\'\n'
    '        \'        for name,z in q[(q.experiment.str.startswith("ablation_"))&(q.reference=="fusion")&(q.method=="V3")].groupby("experiment"):\\n\'\n'
    '        \'            pair=full.merge(z,on=["city","winter","date"],suffixes=("_full","_ablation"),validate="one_to_one")\\n\'\n'
    "        '            if len(pair) and np.allclose(pair.weight_full,pair.weight_ablation):\\n'\n"
    '        \'                a=pair[["city","winter","date"]].copy()\\n\'\n'
    "        '                b=a.copy()\\n'\n"
    '        \'                for col in ("n","weight","sse","sae","bias"):\\n\'\n'
    '        \'                    a[col]=pair[col+"_full"];b[col]=pair[col+"_ablation"]\\n\'\n'
    '        \'                a["method"]="V3";b["method"]="ablation"\\n\'\n'
    '        \'                lo,mid,hi=bootstrap_paired(pd.concat([a,b]),"ablation",block=14)\\n\'\n'
    "        '                ab.append(dict(experiment=name,lower_pp=lo,median_pp=mid,upper_pp=hi,\\n'\n"
    "        '                    estimate_pp=100*(np.sqrt(b.sse.sum()/b.weight.sum())-np.sqrt(a.sse.sum()/a.weight.sum()))))\\n'\n"
    '        \'        sheets["ablation_paired_intervals"]=pd.DataFrame(ab)\\n\'\n'
    "        '        if ab:\\n'\n"
    '        \'            d=pd.DataFrame(ab).sort_values("estimate_pp");fig,a=plt.subplots(figsize=(8,4.8),layout="constrained")\\n\'\n'
    '        \'            a.errorbar(d.median_pp,np.arange(len(d)),xerr=[d.median_pp-d.lower_pp,d.upper_pp-d.median_pp],fmt="o",color="#087d82",capsize=3)\\n\'\n'
    '        \'            a.axvline(0,color=".5");a.set_yticks(range(len(d)),d.experiment.str.replace("ablation_","",regex=False));a.set_xlabel("Ablated minus full V3 RMSE (pp)");a.set_title("Retrained regional ablations | held test winters")\\n\'\n'
    '        \'            savefig(fig,figdir/"Fig_Regional_ablation")\\n\'\n'
    '        \'        fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout="constrained")\\n\'\n'
    '        \'        for a,k,index in zip(axs,["spatiotemporal_test","withheld_sensor_scores","synthetic_gap_scores"],["province","experiment","gap_days"]):\\n\'\n'
    "        '            p=sheets[k]\\n'\n"
    '        \'            if k=="withheld_sensor_scores":p=p[p.split=="test"];p=score_table(p,[index,"method"])\\n\'\n'
    "        '            if len(p):\\n'\n"
    '        \'                v=p.pivot(index=index,columns="method",values="RMSE_pp");v.plot(kind="bar",ax=a,width=.8,legend=False)\\n\'\n'
    '        \'            a.set_title(k.replace("_"," ").title());a.set_ylabel("RMSE (pp)");a.tick_params(axis="x",rotation=25);a.grid(axis="y",alpha=.2)\\n\'\n'
    '        \'        axs[0].legend(fontsize=8,frameon=False);savefig(fig,figdir/"Fig_Blocked_validation")\\n\'\n'
    "        '    if not density.empty:\\n'\n"
    '        \'        sheets["seasonal_density_dynamics"]=density\\n\'\n'
    '        \'        d=density[(density.density_epoch=="year_appropriate")&~((density.lower==0)&(density.upper==1))].copy()\\n\'\n'
    '        \'        vars=["snow_days","onset_day","disappearance_day","accumulation_mm","melt_mm","correction_mm"]\\n\'\n'
    "        '        contrasts=[]\\n'\n"
    '        \'        for (c,y),g in d.groupby(["city","winter"]):\\n\'\n'
    "        '            lo=g[g.lower==0];hi=g[g.lower==.6]\\n'\n"
    "        '            if len(lo) and len(hi):\\n'\n"
    "        '                contrasts.append(dict(city=c,winter=y,split=split(y),high_area_km2=hi.area_km2.iloc[0],**{k:hi[k].iloc[0]-lo[k].iloc[0] for k in vars}))\\n'\n"
    '        \'        con=pd.DataFrame(contrasts);sheets["density_high_minus_low"]=con\\n\'\n'
    "        '        sens=[]\\n'\n"
    '        \'        for (c,y,epoch),g in density.groupby(["city","winter","density_epoch"]):\\n\'\n'
    "        '            bins=g[~((g.lower==0)&(g.upper==1))]\\n'\n"
    "        '            lo=bins[bins.lower==0];hi=bins[bins.lower==.6]\\n'\n"
    "        '            if len(lo) and len(hi):\\n'\n"
    '        \'                for threshold,k in [(.4,"snow_days_04"),(.5,"snow_days"),(.6,"snow_days_06")]:\\n\'\n'
    "        '                    sens.append(dict(city=c,winter=y,epoch=epoch,threshold=threshold,high_area_km2=hi.area_km2.iloc[0],high_minus_low_days=hi[k].iloc[0]-lo[k].iloc[0]))\\n'\n"
    '        \'        sheets["density_epoch_threshold_sensitivity"]=pd.DataFrame(sens)\\n\'\n'
    "        '        if len(con):\\n'\n"
    '        \'            fig,a=plt.subplots(figsize=(11,4.7),layout="constrained")\\n\'\n'
    '        \'            v=con.pivot(index="city",columns="winter",values="snow_days").reindex(index=CITIES,columns=YEARS)\\n\'\n'
    '        \'            for _,r in v.iterrows():a.plot(YEARS,r,c="#b6c1c5",lw=.8,marker=".")\\n\'\n'
    '        \'            a.plot(YEARS,v.mean(),c="#087d82",lw=2.2,marker="o",label="Equal-city mean")\\n\'\n'
    '        \'            a.axhline(0,color=".5");a.set_xticks(YEARS,[ylab(y) for y in YEARS]);a.set_ylabel("High minus low density (snow days)")\\n\'\n'
    '        \'            a.set_title("Winter-to-winter density contrasts");a.legend(frameon=False);a.grid(alpha=.2)\\n\'\n'
    '        \'            savefig(fig,figdir/"Fig_Density_all_winters")\\n\'\n'
    "        '        grad=[];rng=np.random.default_rng(42)\\n'\n"
    "        '        for k in vars:\\n'\n"
    '        \'            for label,z in [("all",con),("high_area_ge_1",con[con.high_area_km2>=1]),("exclude_Dalian_Anshan",con[~con.city.isin(["Dalian","Anshan"])])]:\\n\'\n'
    '        \'                a=z.groupby("city")[k].mean().dropna().to_numpy()\\n\'\n'
    "        '                if len(a):\\n'\n"
    "        '                    v=a[rng.integers(0,len(a),(2000,len(a)))].mean(1);lo,hi=np.percentile(v,[2.5,97.5])\\n'\n"
    "        '                    grad.append(dict(metric=k,scope=label,n_cities=len(a),n_city_winters=z[k].count(),mean_equal_city=a.mean(),lower_city_boot=lo,upper_city_boot=hi))\\n'\n"
    '        \'        sheets["density_cluster_intervals"]=pd.DataFrame(grad)\\n\'\n'
    '        \'        fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")\\n\'\n'
    "        '        for a,k in zip(axs.flat,vars):\\n'\n"
    '        \'            v=d.groupby(["city","lower"])[k].mean().unstack().reindex(columns=[0,.1,.3,.6])\\n\'\n'
    '        \'            for _,r in v.iterrows():a.plot(range(4),r,c="#aebbc4",lw=.8,marker=".")\\n\'\n'
    '        \'            a.plot(range(4),v.mean(),c="#087d82",lw=2,marker="o")\\n\'\n'
    '        \'            a.set_xticks(range(4),["<10%","10–<30%","30–<60%","≥60%"]);a.set_ylabel(k.replace("_"," "));a.grid(alpha=.2)\\n\'\n'
    '        \'        fig.suptitle("Urban-density gradients across eight winters | city-equal mean");savefig(fig,figdir/"Fig_Urban_gradients")\\n\'\n'
    "        '        rio=require_rio()\\n'\n"
    '        \'        for name,cmap,nmax in [("snow_days","Blues",213),("mean_analysis_score","viridis",1),("disappearance_day","viridis",213)]:\\n\'\n'
    '        \'            fig,axs=plt.subplots(len(CITIES),len(YEARS),figsize=(16,22),layout="constrained");im=None\\n\'\n'
    "        '            for i,c in enumerate(CITIES):\\n'\n"
    "        '                for j,y in enumerate(YEARS):\\n'\n"
    '        \'                    a=axs[i,j];p=regional_root(c,y)/"season.tif"\\n\'\n'
    "        '                    if p.exists():\\n'\n"
    '        \'                        with rio.open(p) as ds:im=a.imshow(read(ds,ds.descriptions.index(name)+1),cmap=cmap,vmin=0,vmax=nmax,interpolation="nearest")\\n\'\n'
    '        \'                    else:a.text(.5,.5,"Not run",ha="center",transform=a.transAxes,fontsize=7)\\n\'\n'
    "        '                    a.set_xticks([]);a.set_yticks([])\\n'\n"
    "        '                    if i==0:a.set_title(ylab(y),fontsize=8)\\n'\n"
    "        '                    if j==0:a.set_ylabel(c,fontsize=9)\\n'\n"
    '        \'            if im is not None:fig.colorbar(im,ax=axs,shrink=.4,label=name.replace("_"," "))\\n\'\n'
    '        \'            savefig(fig,figdir/f"Map_96_{name}")\\n\'\n'
    "        '    if not native.empty:\\n'\n"
    "        '        from scipy.stats import spearmanr\\n'\n"
    "        '        rows=[]\\n'\n"
    '        \'        for (c,y,s),q in native.groupby(["city","winter","sensor"]):\\n\'\n'
    "        '            rho=spearmanr(q.score,q.NDSI).statistic if q.score.nunique()>1 and q.NDSI.nunique()>1 else np.nan\\n'\n"
    "        '            rows.append(dict(city=c,winter=y,sensor=s,n_native_footprint_days=len(q),spearman_rho=rho))\\n'\n"
    '        \'        sheets["native_withheld_MODIS_association"]=pd.DataFrame(rows)\\n\'\n'
    "        '    if not daily.empty:\\n'\n"
    '        \'        sheets["daily_all_cities"]=daily\\n\'\n'
    "        '        for c in CITIES:overview(c,daily,figdir)\\n'\n"
    "        '    vv=[]\\n'\n"
    "        '    for c in CITIES:\\n'\n"
    "        '        for y in YEARS:\\n'\n"
    "        '            p=v2_folder(c,y)\\n'\n"
    '        \'            if p is not None and (p/"terms.csv").exists():vv.append(pd.read_csv(p/"terms.csv").assign(split=split(y),province=province(c)))\\n\'\n'
    '        \'    if vv:sheets["frozen_V2_all_year_scores"]=score_table(pd.concat(vv),["city","winter","split","method"])\\n\'\n'
    '        \'    for f in (OUT/"reference").glob("*.csv"):\\n\'\n'
    '        \'        if f.name!="station_pairs.csv":sheets["reference_"+f.stem]=pd.read_csv(f)\\n\'\n'
    '        \'    for name,q in sheets.items():csv(q,tables/(name+".csv"))\\n\'\n'
    "        '    try:\\n'\n"
    '        \'        with pd.ExcelWriter(tables/"UrbanSnow_Regional_Tables.xlsx",engine="openpyxl") as wr:\\n\'\n'
    "        '            used=set()\\n'\n"
    "        '            for k,q in sheets.items():\\n'\n"
    "        '                name=k[:31];i=1\\n'\n"
    "        '                while name in used:i+=1;name=k[:27]+str(i)\\n'\n"
    "        '                used.add(name);q.to_excel(wr,sheet_name=name,index=False)\\n'\n"
    '        \'                ws=wr.sheets[name];ws.freeze_panes="A2";ws.auto_filter.ref=ws.dimensions\\n\'\n'
    "        '    except ImportError:pass\\n'\n"
    "        '    result=dict(expected_city_winters=len(CITIES)*len(YEARS),completed_V3=int(support.complete.sum()),completed_frozen_V2=int(support.frozen_V2.sum()),\\n'\n"
    '        \'                full_grid_terms=len(tr),sample_validation_terms=len(sample),spatial_design="province-held-out (three folds)",periods={"train":TRAIN,"validation":VALID,"test":TEST},\\n\'\n'
    '        \'                reference_independence="provisional unless separately confirmed",fine_resolution="not run; no new 30 m validation",data_limitation="retrospective optical proxy and static maps; prior test results already inspected")\\n\'\n'
    '        \'    jwrite(result,OUT/"regional_status.json")\\n\'\n'
    "        '    print(json.dumps(result,indent=2),flush=True)\\n'\n"
    "        '\\n'\n"
    "        'def report():\\n'\n"
    '        \'    p=OUT/"UrbanSnow_Regional_report.zip";temp=p.with_suffix(".partial")\\n\'\n'
    '        \'    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as z:\\n\'\n'
    '        \'        for sub in ("tables","figures","audit","reference"):\\n\'\n'
    '        \'            for f in (OUT/sub).glob("*"):\\n\'\n'
    '        \'                if f.is_file() and f.suffix in (".csv",".xlsx",".png",".json"):z.write(f,f.relative_to(OUT))\\n\'\n'
    '        \'        for f in (OUT/"regional_status.json",OUT/"model_experiments.json",OUT/"regional_protocol.json",OUT/"last_failure.txt"):\\n\'\n'
    "        '            if f.is_file():z.write(f,f.name)\\n'\n"
    '        \'        for f in (OUT/"models").glob("*/*.csv"):z.write(f,f.relative_to(OUT))\\n\'\n'
    '        \'        for f in (OUT/"models").glob("*/protocol.json"):z.write(f,f.relative_to(OUT))\\n\'\n'
    '        \'    temp.replace(p);print("Upload this report:",p,flush=True)\\n\'\n'
    "        '\\n'\n"
    "        'def main():\\n'\n"
    '        \'    if not RAW.is_dir():raise FileNotFoundError(f"Original raw data directory unavailable: {RAW}")\\n\'\n'
    "        '    OUT.mkdir(parents=True,exist_ok=True)\\n'\n"
    "        '    protocol=dict(schema=SCHEMA,years=YEARS,train=TRAIN,validation=VALID,test=TEST,provinces=PROVINCES,models=spec(),sample_n=SAMPLE_N,train_per_day=TRAIN_PER_DAY,phys_trials=PHYS_TRIALS,raw=str(RAW),daily=SAVE_DAILY)\\n'\n"
    '        \'    protocol=json.loads(json.dumps(protocol));lock=OUT/"regional_protocol.json"\\n\'\n'
    '        \'    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError("Protocol changed. Use a new OUT folder instead of mixing runs.")\\n\'\n'
    "        '    jwrite(protocol,lock)\\n'\n"
    "        '    try:\\n'\n"
    "        '        if RUN_PREPROCESS:preprocess()\\n'\n"
    "        '        if RUN_TRAIN:train_all()\\n'\n"
    "        '        if RUN_FROZEN_V2:frozen_v2_all()\\n'\n"
    "        '        if RUN_RECONSTRUCT:reconstruct_all()\\n'\n"
    "        '        if RUN_VALIDATION:validate_all()\\n'\n"
    "        '        if RUN_RECONSTRUCT and SAVE_DAILY:station_eval()\\n'\n"
    "        '        if RUN_FIGURES:summarize()\\n'\n"
    "        '    except Exception:\\n'\n"
    '        \'        (OUT/"last_failure.txt").write_text(traceback.format_exc(),encoding="utf8")\\n\'\n'
    "        '        raise\\n'\n"
    "        '    finally:\\n'\n"
    "        '        report()\\n'\n"
    "        '    return OUT\\n'\n"
    "        '\\n'\n"
    '        \'if __name__=="__main__":main()\\n\'\n'
    '    )\n'
    ')\n'
    'u=types.ModuleType("urbansnow_repair_module")\n'
    'sys.modules[u.__name__]=u\n'
    'exec(compile(_REGIONAL_SOURCE,"urbansnow_repair_module.py","exec"),u.__dict__)\n'
    'import json, types, sys, hashlib\n'
    'import pandas as pd\n'
    'import numpy as np\n'
    'import rasterio as rio\n'
    '\n'
    'def monthly_pair(descriptions, year, month):\n'
    '    prefix = f"{year}{month:02d}"\n'
    '    keys = {}\n'
    '    for i,desc in enumerate(descriptions,1):\n'
    '        if not desc or "_" not in desc: continue\n'
    '        date,field = desc.split("_",1)\n'
    '        if len(date)==8 and date.startswith(prefix) and field in ("avg_rad","cf_cvg"):\n'
    '            if field in keys.setdefault(date,{}): raise ValueError(f"Duplicate {date} {field}")\n'
    '            keys[date][field]=i\n'
    '    if len(keys)!=1: raise ValueError(f"{prefix}: expected one monthly composite, found {list(keys)}")\n'
    '    date, fields = next(iter(keys.items()))\n'
    '    if set(fields)!={"avg_rad","cf_cvg"}: raise ValueError(f"{prefix}: incomplete bands {fields}")\n'
    '    return date,fields\n'
    '\n'
    'u.monthly_pair=monthly_pair\n'
    '\n'
    'def audit():\n'
    '    REPAIR.mkdir(parents=True,exist_ok=True)\n'
    '    records=[]\n'
    '    for c in u.CITIES:\n'
    '        f=RAW/f"Rooftop_Snow_NE_{c}"/f"{c}_VIIRS_monthly_2024.tif"\n'
    '        try:\n'
    '            with rio.open(f) as ds:\n'
    '                for m in (6,7,8):\n'
    '                    try:\n'
    '                        date,fields=monthly_pair(ds.descriptions,2024,m)\n'
    '                        rad=ds.read(fields["avg_rad"],masked=True).astype(float).filled(np.nan)\n'
    '                        cov=ds.read(fields["cf_cvg"],masked=True).astype(float).filled(np.nan)\n'
    '                        ok=np.isfinite(rad)&(rad>=0)&np.isfinite(cov)&(cov>0)\n'
    '                        if not ok.any(): raise ValueError("No valid radiance/coverage pixels")\n'
    '                        records.append(dict(city=c,month=m,actual_date=date,valid_fraction=float(ok.mean()),mean_coverage=float(cov[ok].mean()),status="PASS",error=""))\n'
    '                    except Exception as e: records.append(dict(city=c,month=m,status="FAIL",error=str(e)))\n'
    '        except Exception as e:records.append(dict(city=c,month=0,status="FAIL",error=str(e)))\n'
    '    vi=pd.DataFrame(records);vi.to_csv(REPAIR/"VIIRS_2024_audit.csv",index=False)\n'
    '    f=RAW/"Rooftop_Snow_NE_Anshan"/"Anshan_Landsat_30m_202411.tif"\n'
    '    records=[]\n'
    '    try:\n'
    '        with rio.open(f) as ds:\n'
    '            ix=u.labels(ds)\n'
    '            expected=("20241106","20241122","20241130")\n'
    '            for day in expected:\n'
    '                if day not in ix or not {"valid","snow_candidate","ndsi_x10000","QA_PIXEL"}<=set(ix[day]):\n'
    '                    records.append(dict(band=0,description=day,status="FAIL",error="Expected original date or bands absent"))\n'
    '            for i,desc in enumerate(ds.descriptions,1):\n'
    '                try:\n'
    '                    for _,window in ds.block_windows(i):ds.read(i,window=window)\n'
    '                    records.append(dict(band=i,description=desc,status="PASS",error=""))\n'
    '                except Exception as e:records.append(dict(band=i,description=desc,status="FAIL",error=str(e)))\n'
    '    except Exception as e:records.append(dict(band=0,description="",status="FAIL",error=str(e)))\n'
    '    ls=pd.DataFrame(records);ls.to_csv(REPAIR/"Anshan_Landsat_202411_audit.csv",index=False)\n'
    '    print(vi.to_string(index=False))\n'
    '    print("Landsat failed bands:",len(ls.query("status==\'FAIL\'")))\n'
    '    print("Audit folder:",REPAIR)\n'
    '    return len(vi)==36 and (vi.status=="PASS").all() and len(ls)>0 and (ls.status=="PASS").all()\n'
    '\n'
    'def repair():\n'
    '    if not audit(): raise RuntimeError("Repair blocked by failed raw satellite audit. Inspect both audit CSVs.")\n'
    '    print("PASS: satellite audits. Automatically starting 12-city frozen V3 repair.",flush=True)\n'
    '    if not (ORIGINAL/"models"/"regional_full"/"DONE.json").exists():raise FileNotFoundError("Completed original regional_full model required")\n'
    '    u.HOME=HOME;u.RAW=RAW;u.OUT=REPAIR;u.CACHE=REPAIR/"cache"\n'
    '    u.modeldir=lambda name: ORIGINAL/"models"/name\n'
    '    u.stable_seed=lambda c,y=0:int(hashlib.sha256(f"{c}/{y}/regional_v3_1".encode()).hexdigest()[:8],16)\n'
    '    u.v2_folder=lambda city,year: None\n'
    '    full=u.load_model("regional_full")\n'
    '    nomodis=u.load_model("ablation_no_MODIS_snow") if RUN_NATIVE_MODIS_CHECK else None\n'
    '    seeds=full[0]["seeds"]\n'
    '    hashes={str(s):u.sha(u.modeldir("regional_full")/f"model_{s}.joblib") for s in seeds}\n'
    '    lock={"schema":u.SCHEMA,"original":str(ORIGINAL),"models":hashes,"year":2024,\n'
    '          "method":"calendar-month exact pair; Landsat restored; V3 frozen; no V2 comparison",\n'
    '          "native_MODIS":RUN_NATIVE_MODIS_CHECK,"sample":"original fixed IDs"}\n'
    '    protocol=REPAIR/"repair_protocol.json"\n'
    '    if protocol.exists() and json.loads(protocol.read_text())!=lock:raise ValueError("Repair protocol changed; use a fresh directory")\n'
    '    u.jwrite(lock,protocol)\n'
    '    scores=[]\n'
    '    for c in u.CITIES:\n'
    '        print("Correcting",c,flush=True)\n'
    '        g=u.Grid(c);u.prepare(c,2024,g)\n'
    '        warning=pd.read_csv(u.cache_dir(c,2024)/"warnings.csv")\n'
    '        if warning.sensor.isin(["VIIRS_summer","Landsat_30m"]).any():raise ValueError("Unresolved critical input warning: "+c)\n'
    '        with np.load(u.cache_dir(c,2024)/"sample.npz") as a, np.load(ORIGINAL/"cache"/c/"2024"/"sample.npz") as b:\n'
    '            if not np.array_equal(a["ids"],b["ids"]):raise ValueError("Repaired sample differs from original: "+c)\n'
    '        u.reconstruct(c,2024,g,full,nomodis=nomodis)\n'
    '        a=pd.read_csv(u.regional_root(c,2024)/"terms.csv")\n'
    '        scores.append(a[(a.reference=="fusion")&(a.region=="all")&(a.age_bin=="all")])\n'
    '        u.score_table(pd.concat(scores,ignore_index=True),["city","winter","method"]).to_csv(REPAIR/"repaired_2024_scores.csv",index=False)\n'
    '        print(f"Corrected V3 {len(scores)}/12: {c}",flush=True)\n'
    '    q=u.score_table(pd.concat(scores,ignore_index=True),["city","winter","method"])\n'
    '    q.to_csv(REPAIR/"repaired_2024_scores.csv",index=False)\n'
    '    u.score_table(pd.concat(scores,ignore_index=True),["winter","method"]).to_csv(REPAIR/"repaired_2024_pooled_scores.csv",index=False)\n'
    '    old=[]\n'
    '    for c in u.CITIES:\n'
    '        a=pd.read_csv(ORIGINAL/"regional_100m"/c/"2023"/"terms.csv")\n'
    '        old.append(a[(a.reference=="fusion")&(a.region=="all")&(a.age_bin=="all")&(a.method!="V2_frozen")])\n'
    '    u.score_table(pd.concat(old+scores,ignore_index=True),["method"]).to_csv(REPAIR/"repaired_two_test_winter_pooled_scores.csv",index=False)\n'
    '    if RUN_BLOCKED_VALIDATION:\n'
    '        u.YEARS=(2024,);u.validate_all()\n'
    '        parts=[pd.read_csv(f) for f in (REPAIR/"sample_validation").glob("*/*/2024.csv")]\n'
    '        u.score_table(pd.concat(parts,ignore_index=True),["experiment","reference","gap_days","method"]).to_csv(REPAIR/"repaired_2024_sample_validation.csv",index=False)\n'
    '    print("Finished 12 corrected V3 city-winters. Original archive and results retained.",flush=True)\n'
    '    print(REPAIR)\n'
)
GRADIENT_SOURCE = (
    'from pathlib import Path\n'
    'import json, zipfile, hashlib, platform, traceback\n'
    'import numpy as np\n'
    'import pandas as pd\n'
    'import matplotlib.pyplot as plt\n'
    'from scipy.spatial import cKDTree\n'
    '\n'
    'HOME=Path.cwd()\n'
    'BASE=HOME/"UrbanSnow_Regional_2017_2025"\n'
    'REPAIR=HOME/"UrbanSnow_Regional_2024_QC"\n'
    'OUT=HOME/"UrbanSnow_Gradients_Mechanisms_v4_repaired"\n'
    'EXTRA=HOME/"UrbanSnow_Environmental_Controls"\n'
    'USE_REPAIRED_2024=True\n'
    'REQUIRE_FABDEM=False\n'
    'BLOCK_M=2000\n'
    'DENSITY_EPOCH="year_appropriate"\n'
    'CAP_PER_BLOCK_BIN=25\n'
    'MIN_GROUP=20\n'
    'SEED=20261220\n'
    'CITIES=("Harbin","Qiqihar","Daqing","Jiamusi","Mudanjiang","Changchun","Jilin","Siping","Shenyang","Fushun","Anshan","Dalian")\n'
    'YEARS=tuple(range(2017,2025))\n'
    'KNOTS=np.array([.1,.3,.6])\n'
    'GRID=np.arange(.05,.701,.05)\n'
    'CONTROL_NAMES=["elevation_100m","slope_10deg","NDVI","tree_frac","crop_frac","water_frac","northness","eastness","distance_water_km","land_fraction"]\n'
    'WEATHER_NAMES=["snowfall_10mm","air_C_10","SW_MJ_10","PDD_10","RH_100","wind_10"]\n'
    'REF=.1\n'
    'N_BOOT=999\n'
    'THRESHOLDS=(.4,.5,.6)\n'
    '\n'
    'def dates(y):return pd.date_range(f"{y}-10-01",f"{y+1}-04-30")\n'
    'def root(y):return REPAIR if USE_REPAIRED_2024 and y==2024 else BASE\n'
    'def dirs(c,y):return root(y)/"cache"/c/str(y),RECON/"regional_100m"/c/str(y)\n'
    'def save(d,p):p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(d).to_csv(p,index=False,encoding="utf-8-sig")\n'
    'def spline(b):\n'
    '    b=np.asarray(b,float).reshape(-1);return np.column_stack([b,*[np.maximum(0,b-k) for k in KNOTS]])\n'
    'def weighted_center(a,w,g):\n'
    '    n=int(g.max())+1;den=np.bincount(g,weights=w,minlength=n)\n'
    '    return a-np.column_stack([np.bincount(g,weights=w*a[:,k],minlength=n)[g]/den[g] for k in range(a.shape[1])])\n'
    'def support(b,w,g):\n'
    '    ref=np.bincount(g,weights=(np.abs(b-REF)<=.050001).astype(float),minlength=g.max()+1)\n'
    '    return np.array([np.sum((ref>=5)&(np.bincount(g,weights=(np.abs(b-v)<=.050001).astype(float),minlength=len(ref))>=5)) for v in GRID])\n'
    '\n'
    'def terms(b,z,x,w,g):\n'
    '    b,z,w=np.asarray(b,float),np.asarray(z,float),np.asarray(w,float);x=np.asarray(x,float)\n'
    '    ok=np.isfinite(b)&np.isfinite(z)&np.isfinite(w)&(w>0)&np.isfinite(x).all(axis=1)&(b>=0)&(b<=1)\n'
    '    if ok.sum()<MIN_GROUP:return None\n'
    '    b,z,x,w,g=b[ok],z[ok],x[ok],w[ok],g[ok]\n'
    '    _,g=np.unique(g,return_inverse=True)\n'
    '    counts=np.bincount(g); mins=np.full(len(counts),np.inf);maxs=np.full(len(counts),-np.inf)\n'
    '    np.minimum.at(mins,g,b);np.maximum.at(maxs,g,b)\n'
    '    ok=(counts[g]>=MIN_GROUP)&((maxs-mins)[g]>=.10)\n'
    '    if ok.sum()<MIN_GROUP:return None\n'
    '    b,z,x,w,g=b[ok],z[ok],x[ok],w[ok],g[ok]\n'
    '    _,g=np.unique(g,return_inverse=True)\n'
    '    A=np.column_stack([spline(b),x,z]);A=weighted_center(A,w,g)\n'
    '    X,Y=A[:,:-1],A[:,-1];ww=w/w.sum()\n'
    '    return dict(G=(X.T*ww)@X,h=(X.T*ww)@Y,yy=np.dot(ww,Y*Y),n=len(b),blocks=len(np.unique(g)),support=support(b,w,g))\n'
    '\n'
    'def merge_terms(seq):\n'
    '    if not seq:return None\n'
    '    return dict(G=np.mean([t["G"] for t in seq],axis=0),h=np.mean([t["h"] for t in seq],axis=0),yy=np.mean([t["yy"] for t in seq]),\n'
    '                n=sum(t["n"] for t in seq),blocks=sum(t["blocks"] for t in seq),\n'
    '                support=np.sum([t["support"]>0 for t in seq],axis=0),groups=len(seq))\n'
    'def fit(G,h):\n'
    '    return np.linalg.pinv(G,rcond=1e-10)@h\n'
    'def contrast_estimable(G,L):\n'
    '    return np.linalg.norm(L-G@np.linalg.pinv(G,rcond=1e-10)@L)<1e-6\n'
    '\n'
    'def read_band(ds,name,ids):\n'
    '    j=ds.descriptions.index(name)+1\n'
    '    x=ds.read(j,masked=True).astype(float).filled(np.nan).ravel()[ids]\n'
    '    return x*ds.scales[j-1]+ds.offsets[j-1]\n'
    'def warp_extra(path,ds):\n'
    '    import rasterio as rio\n'
    '    from rasterio.warp import reproject,Resampling\n'
    '    a=np.full(ds.shape,np.nan,"float32")\n'
    '    with rio.open(path) as src:\n'
    '        v=src.read(1,masked=True).astype("float32").filled(np.nan)*src.scales[0]+src.offsets[0]\n'
    '        reproject(v,a,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,dst_transform=ds.transform,dst_crs=ds.crs,dst_nodata=np.nan,resampling=Resampling.average)\n'
    '    return a\n'
    'def static_controls(st,ids,ds,c):\n'
    '    f=EXTRA/c/f"{c}_FABDEM_30m.tif"\n'
    '    if ALL_FABDEM:dem=warp_extra(f,ds);terrain="FABDEM"\n'
    '    elif REQUIRE_FABDEM:raise FileNotFoundError(f)\n'
    '    else:\n'
    '        dem=warp_extra(HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_Copernicus_DSM_30m.tif",ds);terrain="Copernicus DSM (provisional)"\n'
    '    gy,gx=np.gradient(dem,ds.res[1],ds.res[0]); sl=np.degrees(np.arctan(np.hypot(gx,gy)))\n'
    '    aspect=np.arctan2(-gx,gy);flat=sl<.1\n'
    '    north=np.where(flat,0,np.cos(aspect));east=np.where(flat,0,np.sin(aspect))\n'
    '    from scipy.ndimage import distance_transform_edt\n'
    '    waterfile=HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_WorldCover_2020.tif"\n'
    '    if not waterfile.exists():raise FileNotFoundError(waterfile)\n'
    '    import rasterio as rio\n'
    '    from rasterio.warp import reproject,Resampling\n'
    '    frac=np.full(ds.shape,np.nan,"float32")\n'
    '    with rio.open(waterfile) as src:\n'
    '        z=src.read(1,masked=True).astype("float32").filled(np.nan)\n'
    '        reproject(np.where(np.isfinite(z),(z==80).astype("float32"),np.nan),frac,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,dst_transform=ds.transform,dst_crs=ds.crs,dst_nodata=np.nan,resampling=Resampling.average)\n'
    '    water=np.isfinite(frac)&(frac>=.1)\n'
    '    dist=distance_transform_edt(~water,sampling=(ds.res[1],ds.res[0]))/1000 if water.any() else np.full(ds.shape,24.)\n'
    '    X=np.column_stack([dem.ravel()[ids]/100,sl.ravel()[ids]/10,st[:,17],st[:,20],st[:,23],st[:,27],north.ravel()[ids],east.ravel()[ids],np.minimum(24,dist.ravel()[ids]),st[:,0]])\n'
    '    return X,terrain\n'
    'def sample_indices(b,blocks,area,c,y):\n'
    '    rng=np.random.default_rng(SEED+int(hashlib.sha256(f"{c}/{y}".encode()).hexdigest()[:8],16))\n'
    '    bins=np.minimum(9,np.floor(np.clip(b,0,1)*10).astype(int))\n'
    '    group=blocks*10+bins; order=np.argsort(group,kind="stable")\n'
    '    parts=np.split(order,np.flatnonzero(np.diff(group[order]))+1)\n'
    '    idx=[];w=[]\n'
    '    for p in parts:\n'
    '        n=min(len(p),CAP_PER_BLOCK_BIN);j=rng.choice(p,n,replace=False)\n'
    '        idx.extend(j);w.extend(area[j]*len(p)/n)\n'
    '    return np.array(idx,int),np.array(w,float)\n'
    'def event_ranges(s):\n'
    '    i=0\n'
    '    while i<len(s):\n'
    '        if not np.isfinite(s[i]) or s[i]<1:i+=1;continue\n'
    '        j=i\n'
    '        while j+1<len(s) and np.isfinite(s[j+1]) and s[j+1]>=1:j+=1\n'
    '        if i>=2 and np.all(s[i-2:i]<1) and s[i:j+1].sum()>=2:\n'
    '            for lag in (7,14):\n'
    '                if j+lag<len(s) and np.all(s[j+1:j+lag+1]<1):yield i,j,lag\n'
    '        i=j+1\n'
    'def weather(z):\n'
    '    return np.column_stack([z[:,1]/10,z[:,0]/10,z[:,2]/10,z[:,3]/10,z[:,5]/100,z[:,6]/10])\n'
    'def run_city(c,y):\n'
    '    import rasterio as rio\n'
    '    cd,md=dirs(c,y);dsdates=dates(y)\n'
    '    for p in (cd/"DONE.json",md/"DONE.json"):\n'
    '        if not p.exists():raise FileNotFoundError(p)\n'
    '    with np.load(cd/"static.npz",allow_pickle=False) as t:st=t["static"].astype(float);ids=t["ids"];area=t["area"].astype(float)\n'
    '    if st.shape[1]!=68:\n'
    '        raise ValueError(f"Unexpected static schema {st.shape}")\n'
    '    b=st[:,1] if DENSITY_EPOCH=="year_appropriate" else st[:,2]\n'
    '    if not np.isfinite(b).all() or np.any((b<0)|(b>1)):raise ValueError("Invalid built fraction")\n'
    '    with rio.open(md/"season.tif") as season, rio.open(md/"prior.tif") as prior, rio.open(md/"analysis.tif") as analysis:\n'
    '        if prior.crs is None or not prior.crs.is_projected or not np.allclose(prior.res,[100,100]):raise ValueError("Expected projected 100 m grid")\n'
    '        for ds,kind in [(prior,"prior"),(analysis,"analysis")]:\n'
    '            if list(ds.descriptions)!=[d.strftime("%Y%m%d")+"_"+kind for d in dsdates] or ds.shape!=season.shape or ds.crs!=season.crs or ds.transform!=season.transform:raise ValueError("Map alignment/date error")\n'
    '        X,terrain=static_controls(st,ids,season,c)\n'
    '        if len(X)!=len(b):raise ValueError("Static index mismatch")\n'
    '        rr,cc=np.unravel_index(ids,season.shape);block=(rr//int(BLOCK_M/100))*(season.width//int(BLOCK_M/100)+1)+cc//int(BLOCK_M/100)\n'
    '        idx,w=sample_indices(b,block,area,c,y);bs=b[idx];model_b=st[idx,1];g=block[idx];xs=X[idx]\n'
    '        n=len(idx);D=len(dsdates);obs=np.full((D,n,4),np.nan,"float32");met=np.full((D,n,11),np.nan,"float32");scores=np.empty((D,n,2),"float32")\n'
    '        snow=np.zeros(D); i=0\n'
    '        lst=np.full((D,n,4),np.nan,"float32")\n'
    '        for month in dsdates.strftime("%Y%m").unique():\n'
    '            with np.load(cd/(month+".npz"),allow_pickle=False) as q:\n'
    '                o=q["obs"];m=q["met"];sat=q["sat"]\n'
    '                if o.shape[1]!=len(ids) or m.shape[1]!=len(ids) or m.shape[2]!=11:raise ValueError("Cache shape mismatch")\n'
    '                for local,(a,z) in enumerate(zip(o,m)):\n'
    '                    obs[i]=a[idx];met[i]=z[idx]\n'
    '                    snow[i]=np.average(z[:,1].astype(float),weights=area)\n'
    '                    lst[i]=sat[local,idx,2:6]\n'
    '                    scores[i,:,0]=read_band(prior,dsdates[i].strftime("%Y%m%d")+"_prior",ids[idx])\n'
    '                    scores[i,:,1]=read_band(analysis,dsdates[i].strftime("%Y%m%d")+"_analysis",ids[idx])\n'
    '                    i+=1\n'
    '        if i!=D or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)):raise ValueError("Incomplete score series")\n'
    '        weather_season=weather(np.column_stack([np.mean(met[:,:,0],0),np.sum(met[:,:,1],0),np.mean(met[:,:,2],0),np.sum(met[:,:,3],0),np.mean(met[:,:,4],0),np.mean(met[:,:,5],0),np.mean(met[:,:,6],0)]))\n'
    '        out={};diagnostics=[]\n'
    '        def add(name,z,weights,cov,stage):\n'
    '            t=terms(bs,z,cov,weights,g)\n'
    '            if t is not None:out.setdefault((name,stage),[]).append(t)\n'
    '        def all_stages(name,z,weights,wx):\n'
    '            cov=np.column_stack([xs,wx]);good=np.isfinite(cov).all(1);weights=np.where(good,weights,0)\n'
    '            add(name,z,weights,np.empty((n,0)),"unadjusted_local")\n'
    '            add(name,z,weights,xs,"terrain_vegetation")\n'
    '            add(name,z,weights,cov,"weather_conditional")\n'
    '        for col,kind in enumerate(("prior","analysis")):\n'
    '            for th in THRESHOLDS:all_stages(f"{kind}_snow_days_{th:.1f}",(scores[:,:,col]>=th).sum(0),w,weather_season)\n'
    '        for name in ("disappearance","preupdate_disappearance","V3_harmonized_disappearance","delta_disappearance_V4_minus_V3","accumulation_latent_mm","melt_latent_mm","correction_latent_mm"):\n'
    '            all_stages(name,read_band(season,name,ids[idx]),w,weather_season)\n'
    '        for k,kind in enumerate(("Sentinel2","Landsat")):\n'
    '            for d in range(D):\n'
    '                z=obs[d,:,2*k];v=obs[d,:,2*k+1];valid=(v>=.5)&np.isfinite(z)&(z>=0)&(z<=1)\n'
    '                if valid.sum()<MIN_GROUP:continue\n'
    '                all_stages(f"{kind}_clear_fraction_pp",z*100,w*np.where(valid,v,0),weather(met[d]))\n'
    '            for i,j,lag in event_ranges(snow):\n'
    '                for label,a,e,window in [("gain",i-1,j,slice(i,j+1)),("loss",j,j+lag,slice(j+1,j+lag+1))]:\n'
    '                    va,ve=obs[a,:,2*k+1],obs[e,:,2*k+1]\n'
    '                    aa,ee=obs[a,:,2*k],obs[e,:,2*k]\n'
    '                    valid=(va>=.5)&(ve>=.5)&np.isfinite(aa)&np.isfinite(ee)&(aa>=0)&(aa<=1)&(ee>=0)&(ee<=1)\n'
    '                    if label=="loss":valid &= aa>=.5\n'
    '                    wx=weather(np.mean(met[window],axis=0))\n'
    '                    delta=(ee-aa if label=="gain" else aa-ee)*100\n'
    '                    weights=w*np.where(valid,np.minimum(va,ve),0)\n'
    '                    add(f"{kind}_event_{label}_{lag}d_pp",delta,np.where(np.isfinite(np.column_stack([xs,wx,aa])).all(1),weights,0),np.column_stack([xs,wx,aa]),"weather_plus_initial_score")\n'
    '                    diagnostics.append(dict(city=c,winter=y,sensor=kind,start=dsdates[i].date(),end=dsdates[j].date(),lag=lag,phase=label,clear_endpoint_cells=int(valid.sum()),valid_blocks=int(len(np.unique(g[valid])))))\n'
    '        for i,j,lag in event_ranges(snow):\n'
    '            wx=weather(np.mean(met[j+1:j+lag+1],axis=0))\n'
    '            peak=scores[j,:,1]\n'
    '            time=np.full(n,lag+1,float)\n'
    '            for k in range(1,lag-1):\n'
    '                hit=(time==lag+1)&np.all(scores[j+k:j+k+3,:,1]<.5,axis=0);time[hit]=k\n'
    '            cov=np.column_stack([xs,wx,peak])\n'
    '            for sensor,jj in [("Terra_day",0),("Terra_night",1),("Aqua_day",2),("Aqua_night",3)]:\n'
    '                a=lst[j+1:j+lag+1,:,jj];ok=np.isfinite(a)\n'
    '                diagnostics.append(dict(city=c,winter=y,sensor=sensor,start=dsdates[i].date(),end=dsdates[j].date(),lag=lag,phase="thermal_context",valid_sample_fraction=float(ok.mean()),mean_LST_C=float(np.mean(a[ok])) if ok.any() else np.nan))\n'
    '            add(f"V4_restricted_disappearance_{lag}d",time,np.where(peak>=.5,w,0),cov,"weather_plus_initial_score")\n'
    '            add(f"V4_postevent_loss_{lag}d_pp",(peak-scores[j+lag,:,1])*100,np.where(peak>=.5,w,0),cov,"weather_plus_initial_score")\n'
    '        summary=[]\n'
    '        for lo in np.arange(0,1,.1):\n'
    '            hi=lo+.1;q=(bs>=lo)&((bs<hi) if hi<.99999 else (bs<=1))\n'
    '            summary.append(dict(city=c,winter=y,terrain=terrain,lower=lo,upper=hi,n_sample=int(q.sum()),weighted_area_km2=float(w[q].sum()*.01),complete_controls=int((q&np.isfinite(xs).all(1)).sum())))\n'
    '        result={f"{k[0]}|{k[1]}":merge_terms(v) for k,v in out.items()}\n'
    '        return result,summary,diagnostics\n'
    '\n'
    'def aggregate(parts):\n'
    '    rows=[];sens=[]; rng=np.random.default_rng(SEED)\n'
    '    for outcome in sorted(set(k for d in parts.values() for k in d)):\n'
    '        name,stage=outcome.split("|")\n'
    '        bycity={}\n'
    '        for (c,y),d in parts.items():\n'
    '            if outcome in d:bycity.setdefault(c,[]).append((y,d[outcome]))\n'
    '        cs=sorted(bycity);n=len(cs)\n'
    '        if n<3:continue\n'
    '        grams=np.array([np.mean([t["G"] for y,t in bycity[c]],0) for c in cs])\n'
    '        hh=np.array([np.mean([t["h"] for y,t in bycity[c]],0) for c in cs])\n'
    '        G=grams.mean(0);h=hh.mean(0);beta=fit(G,h)\n'
    '        draws=rng.integers(n,size=(N_BOOT,n));bb=np.array([fit(grams[j].mean(0),hh[j].mean(0)) for j in draws])\n'
    '        L0=np.pad(spline(GRID)-spline([REF]),((0,0),(0,len(beta)-4)))\n'
    '        min_support=5 if "clear_fraction" in name else (2 if "event" in name or "disappearance" in name else 1)\n'
    '        citysup=np.array([np.any([t["support"]>=min_support for y,t in bycity[c]],axis=0) for c in cs]).sum(0)\n'
    '        wintersup=np.sum([t["support"]>=min_support for c in cs for y,t in bycity[c]],axis=0)\n'
    '        for k,(b,L) in enumerate(zip(GRID,L0)):\n'
    '            est=contrast_estimable(G,L);okay=est and citysup[k]>=6 and wintersup[k]>=12\n'
    '            ci=np.quantile(bb@L,[.025,.975]) if okay else [np.nan,np.nan]\n'
    '            rows.append(dict(outcome=name,stage=stage,density=b,reference=REF,cities=n,citywinters=sum(len(v) for v in bycity.values()),support_cities=int(citysup[k]),support_citywinters=int(wintersup[k]),supported=okay,estimate=float(L@beta) if okay else np.nan,lower95=ci[0],upper95=ci[1],rank=int(np.linalg.matrix_rank(G)),parameters=len(beta)))\n'
    '            if np.isclose(b,.6) and okay:\n'
    '                for k2,c in enumerate(cs):\n'
    '                    ix=np.arange(n)!=k2\n'
    '                    sens.append(dict(outcome=name,stage=stage,omitted_city=c,contrast_60_minus_10=float(L@fit(grams[ix].mean(0),hh[ix].mean(0)))))\n'
    '        lin=np.r_[0,np.arange(4,len(beta))];bl=fit(G[np.ix_(lin,lin)],h[lin]);nonlinear=float(bl@G[np.ix_(lin,lin)]@bl-2*bl@h[lin]-(beta@G@beta-2*beta@h))\n'
    '        sens.append(dict(outcome=name,stage=stage,omitted_city="none",nonlinear_loss_reduction=nonlinear))\n'
    '    return pd.DataFrame(rows),pd.DataFrame(sens)\n'
    '\n'
    'def plots(q):\n'
    '    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})\n'
    '    fig,axes=plt.subplots(2,2,figsize=(8,6),layout="constrained")\n'
    '    names=["Sentinel2_clear_fraction_pp","Landsat_clear_fraction_pp","prior_snow_days_0.5","analysis_snow_days_0.5"]\n'
    '    for ax,name in zip(axes.ravel(),names):\n'
    '        for stage,color in [("unadjusted_local","#888888"),("terrain_vegetation","#D89444"),("weather_conditional","#246D8B")]:\n'
    '            a=q[(q.outcome==name)&(q.stage==stage)].sort_values("density")\n'
    '            ax.plot(a.density*100,a.estimate,color=color,label=stage.replace("_"," "))\n'
    '            ax.fill_between(a.density.to_numpy()*100,a.lower95.to_numpy(float),a.upper95.to_numpy(float),color=color,alpha=.12)\n'
    '        ax.axhline(0,color="black",lw=.6);ax.set_title(name.replace("_"," "));ax.set_xlabel("Built surface (%)");ax.set_ylabel("Difference from 10% (pp)" if "fraction_pp" in name else "Difference from 10% (days)")\n'
    '    axes[0,0].legend(frameon=False,fontsize=7)\n'
    '    for ext in ("pdf","png"):fig.savefig(OUT/f"Fig_Nonlinear_gradients.{ext}",dpi=400)\n'
    '    plt.close(fig)\n'
    '    r=q[np.isclose(q.density,.6)&q.outcome.str.contains("event|disappearance",regex=True)&q.supported].copy()\n'
    '    for unit,mask in [("pp",r.outcome.str.endswith("_pp")),("mm",r.outcome.str.endswith("_mm")),("days",r.outcome.str.contains("disappearance"))]:\n'
    '        v=r[mask]\n'
    '        if v.empty:continue\n'
    '        fig,ax=plt.subplots(figsize=(8,max(3,len(v)*.36)),layout="constrained");y=np.arange(len(v));ax.hlines(y,v.lower95,v.upper95,color="#246D8B");ax.plot(v.estimate,y,"o",color="#246D8B");ax.set_yticks(y,v.outcome);ax.axvline(0,color="black",lw=.7);ax.set_xlabel(f"60% minus 10% built fraction ({unit})")\n'
    '        for ext in ("pdf","png"):fig.savefig(OUT/f"Fig_Event_contrasts_{unit}.{ext}",dpi=400)\n'
    '        plt.close(fig)\n'
    'def main():\n'
    '    OUT.mkdir(parents=True,exist_ok=True)\n'
    '    if USE_REPAIRED_2024:\n'
    '        if not (REPAIR/"repair_protocol.json").exists() or not all((dirs(c,2024)[1]/"DONE.json").exists() and (dirs(c,2024)[0]/"DONE.json").exists() for c in CITIES):raise RuntimeError("Run repaired 2024 cohort for all 12 cities first. Never silently mix original and repaired 2024.")\n'
    '    global ALL_FABDEM\n'
    '    present=[(EXTRA/c/f"{c}_FABDEM_30m.tif").exists() for c in CITIES]\n'
    '    ALL_FABDEM=all(present)\n'
    '    if any(present) and not ALL_FABDEM:print("Partial FABDEM coverage: using consistently labelled DSM for all cities.",flush=True)\n'
    '    if REQUIRE_FABDEM and not all(present):raise RuntimeError("FABDEM for all 12 cities is required.")\n'
    '    if DENSITY_EPOCH not in ("year_appropriate","fixed_2015"):raise ValueError("Invalid DENSITY_EPOCH")\n'
    '    protocol=dict(reconstruction=str(RECON),method="V4_full_density_v1",density_epoch=DENSITY_EPOCH,base=str(BASE),repair=str(REPAIR),repaired=USE_REPAIRED_2024,block_m=BLOCK_M,cap=CAP_PER_BLOCK_BIN,seed=SEED,thresholds=THRESHOLDS,knots=KNOTS.tolist(),require_fabdem=REQUIRE_FABDEM,all_fabdem=ALL_FABDEM,years=YEARS,cities=CITIES,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,controls=CONTROL_NAMES,weather=WEATHER_NAMES)\n'
    '    protocol=json.loads(json.dumps(protocol));lock=OUT/"protocol.json"\n'
    '    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError("Protocol changed: choose fresh OUT")\n'
    '    lock.write_text(json.dumps(protocol,indent=2))\n'
    '    parts={};support_rows=[];event_rows=[];status=[]\n'
    '    for c in CITIES:\n'
    '        for y in YEARS:\n'
    '            print(c,y,flush=True)\n'
    '            folder=OUT/"parts"/c/str(y);folder.mkdir(parents=True,exist_ok=True);marker=folder/"results.json"\n'
    '            cd,md=dirs(c,y)\n'
    '            sources=[cd/"DONE.json",cd/"static.npz",md/"DONE.json",md/"season.tif",md/"prior.tif",md/"analysis.tif"]+[cd/f"{m}.npz" for m in dates(y).strftime("%Y%m").unique()]\n'
    '            sources+=[EXTRA/c/f"{c}_FABDEM_30m.tif",HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_WorldCover_2020.tif",HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_Copernicus_DSM_30m.tif",BASE/"models"/"regional_full"/"physics.json"]\n'
    '            sig=[[str(p),p.stat().st_size,p.stat().st_mtime_ns] if p.exists() else [str(p),None] for p in sources]\n'
    '            try:\n'
    '                if marker.exists():\n'
    '                    d=json.loads(marker.read_text())\n'
    '                    if d["signature"]!=sig:raise ValueError("Inputs changed: fresh OUT required")\n'
    '                    result={k:{**t,"G":np.array(t["G"]),"h":np.array(t["h"]),"support":np.array(t["support"])} for k,t in d["terms"].items()};ss=d["support"];ee=d["events"]\n'
    '                else:\n'
    '                    result,ss,ee=run_city(c,y)\n'
    '                    d=dict(signature=sig,terms=result,support=ss,events=ee)\n'
    '                    tmp=marker.with_suffix(".partial");tmp.write_text(json.dumps(d,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v)));tmp.replace(marker)\n'
    '                parts[(c,y)]=result;support_rows+=ss;event_rows+=ee;status.append(dict(city=c,winter=y,status="complete",outcomes=len(result)))\n'
    '            except Exception as e:\n'
    '                status.append(dict(city=c,winter=y,status="FAILED",error=str(e)));print(traceback.format_exc(),flush=True)\n'
    '            save(status,OUT/"run_completeness.csv")\n'
    '    save(support_rows,OUT/"density_support.csv");save(event_rows,OUT/"optical_event_support.csv")\n'
    '    if len(parts)!=96:raise RuntimeError(f"Only {len(parts)}/96 completed; inspect run_completeness.csv; no pooled results issued.")\n'
    '    q,s=aggregate(parts)\n'
    '    if q.empty:raise RuntimeError("No estimable outcomes; inspect support and missing controls.")\n'
    '    save(q,OUT/"nonlinear_curves.csv");save(s,OUT/"leave_one_city_out.csv");save(q[np.isclose(q.density,.6)],OUT/"contrast_60_minus_10.csv")\n'
    '    sens=[]\n'
    '    for scope,sub in [("2017_2023_exclude_repaired_winter",{k:v for k,v in parts.items() if k[1]<=2023}),("2023_2024_retrospective",{k:v for k,v in parts.items() if k[1]>=2023})]:\n'
    '        d,_=aggregate(sub)\n'
    '        if not d.empty:sens.append(d.assign(scope=scope))\n'
    '    if sens:save(pd.concat(sens,ignore_index=True),OUT/"winter_subset_sensitivity.csv")\n'
    '    plots(q)\n'
    '    fig,ax=plt.subplots(figsize=(6,4),layout="constrained")\n'
    '    for stage,col in [("unadjusted_local","#888888"),("terrain_vegetation","#D89444"),("weather_conditional","#246D8B")]:\n'
    '        a=q[(q.outcome=="disappearance")&(q.stage==stage)].sort_values("density")\n'
    '        ax.plot(a.density*100,a.estimate,color=col,label=stage.replace("_"," "))\n'
    '        ax.fill_between(a.density.to_numpy()*100,a.lower95.to_numpy(float),a.upper95.to_numpy(float),color=col,alpha=.15)\n'
    '    ax.axhline(0,color="black",lw=.6);ax.set(xlabel="Built surface (%)",ylabel="Disappearance difference from 10% (days)");ax.legend(frameon=False,fontsize=8)\n'
    '    for ext in ("pdf","png"):fig.savefig(OUT/f"Fig_Disappearance_density.{ext}",dpi=400)\n'
    '    plt.close(fig)\n'
    '    status={"completed_city_winters":96,"data_version":"repaired_2024" if USE_REPAIRED_2024 else "original_diagnostic","interpretation":"descriptive conditional associations; 12-city cluster intervals, not causal or pixelwise prediction bounds","supported_curve_rows":int(q.supported.sum()),"terrain_sources":sorted(set(z["terrain"] for z in support_rows))}\n'
    '    (OUT/"status.json").write_text(json.dumps(status,indent=2))\n'
    '    with zipfile.ZipFile(OUT/"UrbanSnow_Gradients_Mechanisms_report.zip","w",zipfile.ZIP_DEFLATED) as z:\n'
    '        for f in OUT.iterdir():\n'
    '            if f.suffix in (".csv",".json",".pdf",".png"):z.write(f,f.name)\n'
    '    print(status)\n'
)

def extended_figures():
    import rasterio as rio
    for y in YEARS:
        series=collect([OUT/"regional_100m"/c/str(y)/"daily_city_series.csv" for c in CITIES])
        fig,axes=plt.subplots(3,4,figsize=(12,7.5),sharex=True,sharey=True,layout="constrained")
        for c,ax in zip(CITIES,axes.ravel()):
            q=series[series.city==c].copy();t=pd.to_datetime(q.date.astype(str),format="%Y%m%d")
            ax.plot(t,q.V4_analysis,c="#056D7B",lw=1.2,label="V4 analysis")
            ax.plot(t,q.V3_analysis,c="#BA7641",lw=.9,label="Frozen V3 analysis")
            ax.plot(t,q.ERA5,c="#969EA3",lw=.8,label="ERA5 fraction")
            ax.set_title(c);ax.set_ylim(-.03,1.03)
            ax.tick_params(axis="x",labelrotation=25,labelsize=7)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.05),ncol=3,frameon=False)
        fig.supylabel("Area-weighted snow score / fraction")
        figure_save(fig,f"Daily_trajectories_{y}")
        for band,label in [("delta_snow_days_V4_minus_V3","V4 minus V3 snow days"),("delta_disappearance_V4_minus_V3","V4 minus V3 disappearance (days)")]:
            fig,axes=plt.subplots(3,4,figsize=(10,8),layout="constrained")
            for c,ax in zip(CITIES,axes.ravel()):
                with rio.open(OUT/"regional_100m"/c/str(y)/"season.tif") as ds:
                    a=read_band(ds,band);im=ax.imshow(np.ma.masked_invalid(a),cmap="RdBu_r",vmin=-30,vmax=30)
                ax.set_title(c);ax.set_xticks([]);ax.set_yticks([])
            fig.colorbar(im,ax=axes,shrink=.75,label=label,extend="both")
            fig.suptitle(f"{y}/{str(y+1)[-2:]}")
            figure_save(fig,f"Map_{band}_{y}")

def module_from_text(name,source):
    import types,sys
    m=types.ModuleType(name);m.__file__=str(OUT/(name+".py"));sys.modules[name]=m
    exec(compile(source,name,"exec"),m.__dict__)
    return m

def repair_stage():
    rep=module_from_text("urbansnow_repair",REPAIR_SOURCE)
    rep.HOME=HOME;rep.RAW=HOME/"GoogleDriveDownload";rep.ORIGINAL=BASE;rep.REPAIR=REPAIR
    rep.RUN_REPAIR=True
    rep.RUN_BLOCKED_VALIDATION=False
    rep.repair()
    for c in CITIES:
        signature(c,2024)
    for name in ("VIIRS_2024_audit.csv","Anshan_Landsat_202411_audit.csv","repaired_2024_scores.csv","repaired_2024_pooled_scores.csv","repaired_two_test_winter_pooled_scores.csv"):
        src=REPAIR/name
        if not src.is_file():raise RuntimeError(f"Repair incomplete: {src}")
    q=pd.read_csv(REPAIR/"repaired_2024_pooled_scores.csv")
    if q.empty:raise RuntimeError("No repaired 2024 optical skill terms")
    fig,ax=plt.subplots(figsize=(6,3.8),layout="constrained")
    q=q.sort_values("RMSE_pp");ax.barh(q.method,q.RMSE_pp,color="#46858E");ax.invert_yaxis()
    ax.set_xlabel("Common-support optical RMSE (pp)");ax.set_title("Corrected 2024/25 frozen V3 benchmark")
    figure_save(fig,"Fig0_Repaired_2024_benchmark")

def gradient_stage():
    g=module_from_text("urbansnow_density",GRADIENT_SOURCE)
    g.HOME=HOME;g.BASE=BASE;g.REPAIR=REPAIR;g.RECON=OUT;g.OUT=OUT/"environmental_gradients";g.EXTRA=HOME/"UrbanSnow_Environmental_Controls"
    g.main()

def final_package():
    import shutil
    table=OUT/"tables";table.mkdir(exist_ok=True)
    repout=OUT/"repair_audit";repout.mkdir(exist_ok=True)
    for name in ("VIIRS_2024_audit.csv","Anshan_Landsat_202411_audit.csv","repaired_2024_scores.csv","repaired_2024_pooled_scores.csv","repaired_two_test_winter_pooled_scores.csv","repair_protocol.json"):
        if (REPAIR/name).is_file():shutil.copy2(REPAIR/name,repout/name)
    datasets=list(table.glob("*.csv"))+list(repout.glob("*.csv"))+list((OUT/"station").glob("*.csv"))+list((OUT/"environmental_gradients").glob("*.csv"))
    try:
        with pd.ExcelWriter(OUT/"UrbanSnow_statistical_tables.xlsx",engine="openpyxl") as ew:
            cover=pd.DataFrame({"Information":["All 12 cities, October-April, 2017/18-2024/25","Optical skill is not in-situ validation","Latent storage/accumulation/melt are model diagnostics","Density associations are descriptive, not causal","Detailed high-volume tables remain CSV","See run_status.json and pipeline_status.csv for completeness"]})
            cover.to_excel(ew,index=False,sheet_name="Readme")
            used={"Readme"};index=[]
            for f in datasets:
                try:q=pd.read_csv(f)
                except pd.errors.EmptyDataError:continue
                if len(q)>150000:index.append(dict(file=str(f.relative_to(OUT)),sheet="CSV only",rows=len(q)));continue
                k=f.stem[:27];base=k;i=1
                while k in used:i+=1;k=base[:25]+"_"+str(i)
                used.add(k);q.to_excel(ew,index=False,sheet_name=k);index.append(dict(file=str(f.relative_to(OUT)),sheet=k,rows=len(q)))
            pd.DataFrame(index).to_excel(ew,index=False,sheet_name="Table_index")
    except Exception as e:
        print("Workbook could not be saved; CSVs retained:",e,flush=True)
        (OUT/"workbook_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
    status=pd.read_csv(OUT/"pipeline_status.csv")
    report_lines=["# UrbanSnow full reconstruction report","",status.to_string(index=False),"",
        "## Scientific scope","Reconstructed snow scores and disappearance timing, not observed SWE or calibrated snow probability. Daily V4 prior does not use same-day optical updates. Three-seed spread and threshold sensitivity are not calibrated predictive intervals. Sensor holdout and snow timing brackets are satellite proxy tests, not in-situ validation. Previously viewed test winters are retrospective. Density contrasts are descriptive conditional associations; urban snow removal and subgrid meteorology remain unresolved. FABDEM is used only when available consistently for all twelve cities; otherwise the terrain proxy is Copernicus DSM. Station reference must be reviewed, independently measured and time aligned; missing data give PENDING status.",
        "","## Files","Daily and seasonal GeoTIFFs and weights remain on local disk. CSVs, spreadsheet, PDF/PNG figures, status files, and protocols are packaged here."]
    if (OUT/"REPORT.md").exists():report_lines.extend(["","## Core report",(OUT/"REPORT.md").read_text(encoding="utf-8")])
    (OUT/"FULL_REPORT.md").write_text("\n".join(report_lines),encoding="utf-8")
    files=[OUT/"FULL_REPORT.md",OUT/"REPORT.md",OUT/"pipeline_status.csv",OUT/"run_status.json",OUT/"protocol.json",OUT/"UrbanSnow_statistical_tables.xlsx",*OUT.glob("*failure*.txt")]
    for d in ("tables","figures","station","repair_audit","environmental_gradients"):
        files.extend(f for f in (OUT/d).glob("*") if f.is_file() and f.suffix.lower() in (".csv",".json",".pdf",".png",".txt",".md"))
    zpath=OUT/"UrbanSnow_Full_Results_Report.zip"
    with zipfile.ZipFile(zpath,"w",zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.is_file():z.write(f,f.relative_to(OUT))
    print("RESULTS REPORT:",zpath,flush=True)

def run_all():
    OUT.mkdir(parents=True,exist_ok=True)
    print("Full automatic UrbanSnow workflow", flush=True)
    print("Input:",HOME,"Output:",OUT,"Device:",DEVICE,flush=True)
    rows=[]
    def stage(name,fn):
        t=time.time();rows.append(dict(stage=name,status="RUNNING",elapsed_minutes=0,error=""));csv(OUT/"pipeline_status.csv",rows)
        print("\n==========",name,"==========",flush=True)
        try:
            fn()
        except BaseException as e:
            rows[-1].update(status="FAILED",elapsed_minutes=round((time.time()-t)/60,2),error=str(e));csv(OUT/"pipeline_status.csv",rows)
            raise
        rows[-1].update(status="COMPLETE",elapsed_minutes=round((time.time()-t)/60,2));csv(OUT/"pipeline_status.csv",rows)
        print("COMPLETE:",name,flush=True)
    try:
        stage("01_audits_and_frozen_2024_repair",repair_stage)
        stage("02_novel_reconstruction_and_validation",main)
        stage("03_core_tables_and_figures",report)
        stage("04_environmental_gradients_and_mechanisms",gradient_stage)
    except BaseException:
        (OUT/"pipeline_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        try:report()
        except Exception as e:print("Partial core report unavailable:",e,flush=True)
        try:final_package()
        except Exception as e:print("Partial ZIP unavailable:",e,flush=True)
        raise
    else:
        stage("05_final_package",final_package)
        final_package()
        print("FULL WORKFLOW COMPLETE. Check station status separately if data unavailable.",flush=True)
if __name__=="__main__":
    run_all()
