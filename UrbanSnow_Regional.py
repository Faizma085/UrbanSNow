from pathlib import Path
import os, json, calendar, hashlib, shutil, traceback, zipfile, time
from contextlib import ExitStack
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import joblib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import TwoSlopeNorm

HOME = Path.cwd()
RAW = HOME / "GoogleDriveDownload"
OUT = HOME / "UrbanSnow_Regional_2017_2025"
CACHE = OUT / "cache"
PREVIOUS_STUDY = HOME / "UrbanSnow_Study"
V2_BASE = HOME / "Harbin_100m"
REFERENCE_AUDIT = HOME/"UrbanSnow_reference_audit"/"UrbanSnow_Reference_Audit_report.zip"
APPROVED_REFERENCE = HOME/"snow_reference.csv"
RUN_FROZEN_V2 = True
RUN_PREPROCESS = True
RUN_TRAIN = True
RUN_RECONSTRUCT = True
RUN_VALIDATION = True
RUN_FIGURES = True
RUN_REFERENCE_AUDIT = True
SAVE_DAILY = True
SAMPLE_N = 1024
TRAIN_PER_DAY = 192
PHYS_TRIALS = 32
SEEDS = (17,41,83)
TRAIN_ABLATIONS = True
DPI = 300
NTHREADS = min(8,os.cpu_count() or 1)
MIN_FREE_GB = 3

PROVINCES={
    "Heilongjiang":("Harbin","Qiqihar","Daqing","Jiamusi","Mudanjiang"),
    "Jilin":("Changchun","Jilin","Siping"),
    "Liaoning":("Shenyang","Fushun","Anshan","Dalian")}
CITIES=tuple(c for g in PROVINCES.values() for c in g)
YEARS=tuple(range(2017,2025)); TRAIN=YEARS[:5]; VALID=(2022,); TEST=(2023,2024)
SENSORS=("S2_20m","Landsat_30m","MOD10A1","MYD10A1","MOD11A1","MYD11A1")
MET_FIELDS=("air_C","snowfall_mm","SW_J_m2","PDD_C_day","skin_C","RH_pct","wind_speed_m_s","precip_mm","LW_J_m2","air_day_C","air_night_C")
SAT_FIELDS=("Terra_NDSI","Aqua_NDSI","Terra_LST_day","Terra_LST_night","Aqua_LST_day","Aqua_LST_night")
WC_CLASSES=(10,20,30,40,50,60,70,80,90,95,100)
STATIC_FIELDS=("land_fraction","built_epoch","built2015","built2020","built10m2018","nres10m2018","nres_epoch","height2018","DEM","slope",
               "VIIRS_summer_log_rad","S2_summer_blue","S2_summer_green","S2_summer_red","S2_summer_nir","S2_summer_swir1","S2_summer_swir2","S2_summer_NDVI","S2_summer_NDBI","S2_summer_NDSI") + tuple(f"wc2020_{k}" for k in WC_CLASSES)+tuple(f"wc2021_{k}" for k in WC_CLASSES)+tuple(f"ghslclass_{k}" for k in range(26))
DYN_FIELDS=MET_FIELDS+SAT_FIELDS
HISTORY_FIELDS=("physical_prior","latent_prior_mm","last_optical","days_since_optical","last_support","three_day_rule","day_of_winter")
FEATURES=HISTORY_FIELDS+DYN_FIELDS+STATIC_FIELDS
SCHEMA="regional_v3_1"
CUTOFF=.5; DENSITY=(0,.1,.3,.6,1.001)
PRODUCT_MONTHLY=("ERA5_daily",)+SENSORS
HISTORICAL_INPUTS=("WorldCover_2020","WorldCover_2021","GHSL_built_surface_100m_2015",
                   "GHSL_built_surface_100m_2020","GHSL_built_surface_100m_2025",
                   "GHSL_built_surface_10m_2018","GHSL_characteristics_2018","GHSL_height_2018","Copernicus_DSM_30m")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"savefig.facecolor":"white"})

def split(y):
    return "train" if y in TRAIN else ("validation" if y in VALID else "test")
def province(city):return next(p for p,cs in PROVINCES.items() if city in cs)
def dates(y):return pd.date_range(f"{y}-10-01",f"{y+1}-04-30").strftime("%Y%m%d").tolist()
def months(y):return list(dict.fromkeys(d[:6] for d in dates(y)))
def ylab(y):return f"{y}/{str(y+1)[-2:]}"
def csv(data,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".partial");pd.DataFrame(data).to_csv(t,index=False,encoding="utf-8-sig");t.replace(p)
def jwrite(d,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".partial");t.write_text(json.dumps(d,indent=2,default=str),encoding="utf8");t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fingerprint(paths):
    rows=[]
    for p in paths:
        p=Path(p)
        if p.exists():
            s=p.stat();rows.append((str(p),s.st_size,s.st_mtime_ns))
        else:rows.append((str(p),"missing"))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()
def require_disk(path):
    if shutil.disk_usage(path).free<MIN_FREE_GB*1024**3:raise OSError(f"Less than {MIN_FREE_GB} GB free under {path}")
def stable_seed(city,y=0):return int(hashlib.sha256(f"{city}/{y}/{SCHEMA}".encode()).hexdigest()[:8],16)
def require_rio():
    import rasterio as rio
    return rio
def path_for(city,stem):return RAW/f"Rooftop_Snow_NE_{city}"/f"{city}_{stem}.tif"
def product_inputs(c,y):
    return [path_for(c,k) for k in HISTORICAL_INPUTS]+[path_for(c,f"S2_summer_reference_{y}"),path_for(c,f"VIIRS_monthly_{y}")]+[path_for(c,f"{p}_{m}") for m in months(y) for p in PRODUCT_MONTHLY]

def audit_files():
    rows=[]
    for c in CITIES:
        for y in YEARS:
            for p in product_inputs(c,y):
                exists=p.is_file();rows.append(dict(city=c,winter=y,file=p.name,exists=exists,bytes=p.stat().st_size if exists else 0))
    q=pd.DataFrame(rows);csv(q,OUT/"audit"/"file_inventory.csv")
    print("Local inventory:",int(q.exists.sum()),"of",len(q),"expected file references",flush=True)
    return q

def read(ds,idx):return ds.read(idx,masked=True,out_dtype="float32").filled(np.nan)
def labels(ds):
    d=defaultdict(dict)
    for i,k in enumerate(ds.descriptions,1):
        if not k or k.startswith("NO_OBSERVATIONS"):continue
        day,field=k.split("_",1)
        if field in d[day]:raise ValueError(f"Duplicated band {k}: {ds.name}")
        d[day][field]=i
    return d

class Grid:
    def __init__(self,c):
        from rasterio.warp import transform
        rio=require_rio();self.city=c;self.n=240;self.res=100
        with rio.open(path_for(c,"WorldCover_2021")) as ds:
            if ds.res!=(10,10) or ds.transform.e!=-10 or ds.transform.b!=0 or ds.transform.d!=0 or not ds.crs.is_projected:
                raise ValueError(f"Unexpected WorldCover projection: {ds.name}")
            i=(ds.height-2400)//2;j=(ds.width-2400)//2
            if min(i,j)<0:raise ValueError("WorldCover smaller than 24 km window")
            self.crs=ds.crs; self.fine=ds.transform*rio.Affine.translation(j,i)
            wc=read(ds,1)[i:i+2400,j:j+2400]
        self.aff=self.fine*rio.Affine.scale(10,10)
        self.land=np.isin(wc,[10,20,30,40,50,60,70,90,95,100]);self.landfrac=self.blocks(self.land)/100
        self.mask=self.landfrac>=.5;self.ids=np.flatnonzero(self.mask);self.area=self.landfrac[self.mask].astype("float32")
        if not len(self.ids):raise ValueError("Empty land mask")
        r,col=np.unravel_index(self.ids,self.mask.shape);x,y=self.aff*(col+.5,r+.5)
        lon,lat=transform(self.crs,"EPSG:4326",x,y);self.lon=np.array(lon);self.lat=np.array(lat)
        ph=np.deg2rad(self.lat);self.xy=(6371007.181*np.deg2rad(self.lon)*np.cos(ph),6371007.181*ph)
        self.mapping={}
    def blocks(self,x):return x.reshape(240,10,240,10).sum((1,3),dtype="float32")
    def warp(self,ds,a,method="average"):
        from rasterio.warp import reproject,Resampling
        b=np.full(a.shape[:-2]+(240,240),np.nan,"float32")
        reproject(a,b,src_transform=ds.transform,src_crs=ds.crs,src_nodata=np.nan,
                  dst_transform=self.aff,dst_crs=self.crs,dst_nodata=np.nan,resampling=getattr(Resampling,method))
        return b
    def static(self,y,warnings):
        rio=require_rio();p=lambda stem:path_for(self.city,stem)
        def band(stem,name,scale=1,method="average",limits=None):
            try:
                with rio.open(p(stem)) as ds:
                    if name not in ds.descriptions:raise ValueError(f"Missing band {name}")
                    a=read(ds,ds.descriptions.index(name)+1)*scale
                    if limits:a=np.where((a>=limits[0])&(a<=limits[1]),a,np.nan)
                    return self.warp(ds,a,method)
            except Exception as e:
                warnings.append(dict(date=str(y),sensor=stem,error=str(e)))
                return np.full((240,240),np.nan,"float32")
        built15=band("GHSL_built_surface_100m_2015","built_surface",.0001,limits=(0,1))
        built20=band("GHSL_built_surface_100m_2020","built_surface",.0001,limits=(0,1))
        built25=band("GHSL_built_surface_100m_2025","built_surface",.0001,limits=(0,1))
        built=built15 if y<2020 else built20
        if not np.isfinite(built[self.mask]).all():raise ValueError("Missing year-appropriate built fraction")
        b10=band("GHSL_built_surface_10m_2018","built_surface",.01,limits=(0,1))
        nres10=band("GHSL_built_surface_10m_2018","built_surface_nres",limits=(0,1))
        nres_epoch=band(f"GHSL_built_surface_100m_{2015 if y<2020 else 2020}","built_surface_nres",.0001,limits=(0,1))
        height=band("GHSL_height_2018","built_height",limits=(0,500))
        dem=band("Copernicus_DSM_30m","DEM",limits=(-500,9000))
        gy,gx=np.gradient(dem,100,100);slope=np.degrees(np.arctan(np.hypot(gx,gy))).astype("float32")
        light=np.full((240,240),np.nan,"float32")
        try:
            with rio.open(p(f"VIIRS_monthly_{y}")) as ds:
                ix=labels(ds);num=den=None
                for m in (6,7,8):
                    d=f"{y}{m:02}01";z,w=read(ds,[ix[d]["avg_rad"],ix[d]["cf_cvg"]])
                    w=np.where(np.isfinite(z)&(z>=0)&np.isfinite(w)&(w>0),w,0)
                    if num is None:num=np.zeros_like(z);den=np.zeros_like(z)
                    num+=np.where(w>0,z*w,0);den+=w
                x=np.full_like(num,np.nan);np.divide(num,den,out=x,where=den>0)
                light=np.log1p(self.warp(ds,x,"average"))
        except Exception as e:warnings.append(dict(date=str(y),sensor="VIIRS_summer",error=str(e)))
        summer=[]
        try:
            with rio.open(p(f"S2_summer_reference_{y}")) as ds:
                names=["blue","green","red","nir","swir1","swir2"]
                a=read(ds,[ds.descriptions.index(k+"_x10000")+1 for k in names])/10000
                clear=read(ds,ds.descriptions.index("n_clear")+1)
                a=np.where((a>=0)&(a<=1.6)&(clear[None]>0),a,np.nan);summer=list(self.warp(ds,a,"average"))
        except Exception as e:
            warnings.append(dict(date=str(y),sensor="S2_summer_reference",error=str(e)));summer=[np.full((240,240),np.nan,"float32") for _ in range(6)]
        def ndi(a,b):return np.divide(a-b,a+b,out=np.full_like(a,np.nan),where=np.isfinite(a+b)&(a+b>1e-5))
        blue,green,red,nir,sw1,sw2=summer
        fields=[self.landfrac,built,built15,(built20 if y>=2020 else np.full_like(built20,np.nan)),b10,nres10,nres_epoch,height,dem,slope,light,*summer,ndi(nir,red),ndi(sw1,nir),ndi(green,sw1)]
        for stem,classes in [("WorldCover_2020",WC_CLASSES),("WorldCover_2021",WC_CLASSES),("GHSL_characteristics_2018",range(26))]:
            try:
                with rio.open(p(stem)) as ds:
                    a=read(ds,1)
                    for k in classes:fields.append(self.warp(ds,np.where(np.isfinite(a),(a==k).astype("float32"),np.nan)))
            except Exception as e:
                warnings.append(dict(date=str(y),sensor=stem,error=str(e)));fields.extend([np.full((240,240),np.nan,"float32") for _ in classes])
        st=np.stack([a[self.mask] for a in fields],axis=1).astype("float32")
        assert st.shape[1]==len(STATIC_FIELDS)
        extra=np.stack([built15[self.mask],built20[self.mask],built25[self.mask]],axis=1)
        return st,extra
    def optical(self,ds,idx):
        from rasterio.warp import reproject,Resampling
        v,c,nd=read(ds,[idx[k] for k in ("valid","snow_candidate","ndsi_x10000")])
        good=(v==1)&((c==0)|(c==1))&(np.abs(nd)<=10000)
        if "SCL" in idx:
            scl=read(ds,idx["SCL"]);good&=np.isin(scl,[4,5,11])
        elif "QA_PIXEL" in idx:
            qa=read(ds,idx["QA_PIXEL"]);ok=np.isfinite(qa)
            flags=np.where(ok,qa,0).astype("uint32")
            good&=ok&((flags & 31)==0)&((flags & 128)==0)
        else:raise ValueError("Original optical QA band absent")
        src=np.where(good,c,255).astype("uint8")
        dst=np.full(self.land.shape,255,"uint8")
        reproject(src,dst,src_transform=ds.transform,src_crs=ds.crs,src_nodata=255,dst_transform=self.fine,dst_crs=self.crs,dst_nodata=255,resampling=Resampling.nearest)
        n=self.blocks(self.land&(dst<2));snow=self.blocks(self.land&(dst==1));weight=n/np.maximum(1,self.landfrac*100)
        weight[weight<.5]=0
        return np.stack([(snow/np.maximum(n,1))[self.mask],weight[self.mask]],axis=1)
    def modis(self,ds,idx,snow,night=False):
        key=(ds.transform,ds.shape)
        if key not in self.mapping:
            if not np.isclose(ds.res[0],463.31271653*(1 if snow else 2),rtol=1e-4):raise ValueError("Unexpected MODIS native resolution")
            c,r=(~ds.transform)*self.xy;r=np.floor(r).astype(int);c=np.floor(c).astype(int)
            inside=(r>=0)&(r<ds.height)&(c>=0)&(c<ds.width)
            if inside.mean()<.98:raise ValueError("MODIS registration mismatch")
            self.mapping[key]=(r.clip(0,ds.height-1),c.clip(0,ds.width-1),inside)
        r,c,inside=self.mapping[key]
        fields=("NDSI_QAfiltered","valid") if snow else (("night_C","night_valid") if night else ("day_C","day_valid"))
        z,v=read(ds,[idx[k] for k in fields])[:,r,c]
        ok=inside&(v==1)&np.isfinite(z)&((z>=0)&(z<=100) if snow else (z>=-75)&(z<=65))
        return np.where(ok,z/(100 if snow else 1),np.nan).astype("float32")
    def meteorology(self,ds,ix,day,warnings):
        req=MET_FIELDS[:3]; n=len(self.ids)
        count=read(ds,[ix["n_state_hours"],ix["n_flux_hours"]])
        raw=[]
        for k in MET_FIELDS+("snow_cover_fraction","SWE_m","snow_depth_m","snowmelt_mm"):
            if k not in ix:
                if k in req:raise ValueError(f"Missing required forcing {k} {day}")
                raw.append(np.full(ds.shape,np.nan,"float32"));continue
            v=read(ds,ix[k]);mask=count[1]==24 if k in ("snowfall_mm","SW_J_m2","precip_mm","LW_J_m2","snowmelt_mm") else count[0]==24
            v[~mask]=np.nan
            raw.append(v)
        raw=np.stack(raw)
        x=self.warp(ds,raw,"bilinear")[:,self.mask].T
        if ds.crs.to_epsg()!=4326:raise ValueError("Unexpected ERA5 grid")
        col,row=(~ds.transform)*(self.lon,self.lat);points=np.column_stack([row-.5,col-.5])
        missing_required=~np.isfinite(x[:,:3]).all(1)
        for j in range(len(raw)):
            missing=~np.isfinite(x[:,j]);rr,cc=np.where(np.isfinite(raw[j]))
            if missing.any() and len(rr):
                dist,idx=cKDTree(np.column_stack([rr,cc])).query(points[missing])
                ii=np.flatnonzero(missing);good=dist<=1.5
                x[ii[good],j]=raw[j,rr[idx[good]],cc[idx[good]]]
        if not np.isfinite(x[:,:3]).all():raise ValueError("Required ERA5 forcing unavailable within 1.5 native-cell units: "+day)
        if missing_required.any():warnings.append(dict(date=day,sensor="ERA5_nearest",error=f"{missing_required.sum()} cells required bounded coastal fallback"))
        for k in ("snowfall_mm","SW_J_m2","LW_J_m2","precip_mm","PDD_C_day"):
            j=MET_FIELDS.index(k);x[:,j]=np.maximum(x[:,j],0)
        x[:,MET_FIELDS.index("SW_J_m2")]*=1e-6;x[:,MET_FIELDS.index("LW_J_m2")]*=1e-6
        era=x[:,len(MET_FIELDS):];era[:,0]=np.where((era[:,0]>=0)&(era[:,0]<=100),era[:,0]/100,np.nan)
        era[:,1:3]*=1000
        return x[:,:len(MET_FIELDS)],era
    def month(self,m,days,warnings):
        rio=require_rio();n=len(self.ids);met=[];sat=[];obs=[];era=[]
        with ExitStack() as stack:
            datasets={}
            for s in PRODUCT_MONTHLY:
                try:
                    ds=stack.enter_context(rio.open(path_for(self.city,f"{s}_{m}")));datasets[s]=(ds,labels(ds))
                except Exception as e:
                    if s=="ERA5_daily":raise
                    warnings.append(dict(date=m,sensor=s,error=str(e)))
            for d in days:
                ds,ix=datasets["ERA5_daily"];a,b=self.meteorology(ds,ix[d],d,warnings);met.append(a);era.append(b)
                z=np.zeros((n,4),"float32")
                for j,s in enumerate(SENSORS[:2]):
                    if s in datasets:
                        ds,ix=datasets[s]
                        if d in ix:
                            try:z[:,2*j:2*j+2]=self.optical(ds,ix[d])
                            except Exception as e:warnings.append(dict(date=d,sensor=s,error=str(e)))
                obs.append(z)
                z=np.full((n,6),np.nan,"float32")
                for j,(s,snow,night) in enumerate([(SENSORS[2],True,False),(SENSORS[3],True,False),(SENSORS[4],False,False),(SENSORS[4],False,True),(SENSORS[5],False,False),(SENSORS[5],False,True)]):
                    if s in datasets:
                        ds,ix=datasets[s]
                        if d in ix:
                            try:z[:,j]=self.modis(ds,ix[d],snow,night)
                            except Exception as e:warnings.append(dict(date=d,sensor=s,error=str(e)))
                sat.append(z)
        return dict(met=np.asarray(met,dtype="float16"),sat=np.asarray(sat,dtype="float16"),obs=np.asarray(obs,dtype="float16"),era=np.asarray(era,dtype="float16"))

def cache_dir(c,y):return CACHE/c/str(y)
def npz_atomic(p,**arrays):
    t=Path(p).with_suffix(".partial")
    with t.open("wb") as f:np.savez_compressed(f,**arrays)
    t.replace(p)
def prepare(c,y,g):
    root=cache_dir(c,y);root.mkdir(parents=True,exist_ok=True)
    sig=fingerprint(product_inputs(c,y))
    marker=root/"DONE.json"
    if marker.is_file():
        old=json.loads(marker.read_text())
        if old.get("schema")==SCHEMA and old.get("signature")==sig and old.get("sample_n")==SAMPLE_N and all((root/(m+".npz")).exists() for m in months(y)) and (root/"sample.npz").exists():return
        raise RuntimeError(f"Stale cache: {root}; move it out before rebuilding after inputs/settings change")
    warn=[];static,extra=g.static(y,warn)
    sample=np.sort(np.random.default_rng(stable_seed(c)).choice(len(g.ids),min(SAMPLE_N,len(g.ids)),replace=False))
    npz_atomic(root/"static.npz",static=static,extra=extra,ids=g.ids,area=g.area,indices=sample)
    sample_blocks=defaultdict(list);coverage=[]
    for m in months(y):
        require_disk(root);days=[d for d in dates(y) if d.startswith(m)]
        print("Cache",c,ylab(y),m,flush=True)
        a=g.month(m,days,warn)
        npz_atomic(root/(m+".npz"),**a)
        for k,z in a.items():sample_blocks[k].append(z[:,sample])
        for i,d in enumerate(days):
            row=dict(city=c,winter=y,date=d,S2_area_fraction=float(np.mean(a["obs"][i,:,1]>0)),Landsat_area_fraction=float(np.mean(a["obs"][i,:,3]>0)))
            for j,k in enumerate(SAT_FIELDS):row[k+"_available"]=float(np.isfinite(a["sat"][i,:,j]).mean())
            coverage.append(row)
    npz_atomic(root/"sample.npz",**{k:np.concatenate(v) for k,v in sample_blocks.items()},static=static[sample],extra=extra[sample],area=g.area[sample],ids=g.ids[sample])
    csv(pd.DataFrame(warn,columns=["date","sensor","error"]),root/"warnings.csv");csv(coverage,root/"coverage.csv")
    jwrite(dict(schema=SCHEMA,signature=sig,sample_n=SAMPLE_N,days=len(dates(y)),cells=len(g.ids)),marker)

def preprocess():
    audit_files()
    for c in CITIES:
        g=Grid(c)
        for y in YEARS:prepare(c,y,g)

PARAMS=("eta","urban_accumulation_penalty","ddf","urban_melt_factor","radiation_coefficient","depletion_mm","gain")
def targets(o,mode):
    if mode=="only_S2":return o[...,0],o[...,1]
    if mode=="only_Landsat":return o[...,2],o[...,3]
    w1,w2=o[...,1],o[...,3];d=w1+w2
    return (o[...,0]*w1+o[...,2]*w2)/np.maximum(d,1e-6),np.maximum(w1,w2)
def physics(storage,built,met,p):
    eta,pen,ddf,urban,kappa,scale,gain=p
    a=met[...,1]*eta*(1-pen*built)
    m=np.minimum(storage+a,ddf*(1+urban*built)*np.maximum(0,met[...,0])+kappa*met[...,2]/.334)
    left=np.maximum(0,storage+a-m);prior=-np.expm1(-left/scale)
    return prior,left,a,m
def update(prior,left,y,w,p):
    target=prior+p[-1]*w*(y-prior)
    desired=-p[-2]*np.log1p(-np.clip(target,0,.99999))
    inc=np.where(w>0,np.clip(desired-left,-3,3),0)
    state=np.maximum(0,left+inc)
    return state,state-left

def load_sample(c,y):
    with np.load(cache_dir(c,y)/"sample.npz",allow_pickle=False) as d:return {k:d[k].astype("float32" if k!="ids" else "int64") for k in d.files}

def calibration_score(keys,candidates,mode):
    sums=np.zeros(len(candidates));den=0.
    p=candidates.T[:,:,None]
    for c,y in keys:
        d=load_sample(c,y);met=d["met"];obs=d["obs"];b=d["static"][:,1];area=d["area"]
        storage=np.zeros((len(candidates),len(b)),"float32")
        for a,o in zip(met,obs):
            z,w=targets(o,mode);pred,left,_,_=physics(storage,b,a,p)
            wt=w*area
            sums+=np.sum((pred-z)**2*wt,axis=1,dtype="float64");den+=float(wt.sum())
            storage,_=update(pred,left,z,w,p)
    if den<=0:raise ValueError("No valid training targets")
    return 100*np.sqrt(sums/den)

def calibrate(train,valid,mode):
    rng=np.random.default_rng(51);lo=[.55,0,1,0,0,1,.1];hi=[1,.6,6,1,.035,12,.85]
    cand=rng.uniform(lo,hi,(PHYS_TRIALS,7)).astype("float32")
    cand[0]=[1,0,3,0,0,5,0]
    t=calibration_score(train,cand,mode);idx=np.argsort(t)[:min(8,len(t))];v=calibration_score(valid,cand[idx],mode)
    sel=idx[np.argmin(v)]
    df=pd.DataFrame(cand,columns=PARAMS);df["train_RMSE_pp"]=t;df["validation_RMSE_pp"]=np.nan;df.loc[idx,"validation_RMSE_pp"]=v;df["selected"]=df.index==sel
    return cand[sel],df

def feature_mask(name,mode):
    use=np.ones(len(FEATURES),bool)
    for i,k in enumerate(FEATURES):
        if mode=="only_Landsat" and k.startswith("S2_summer"):use[i]=False
        if name=="no_MODIS_snow" and k in SAT_FIELDS[:2]:use[i]=False
        if name=="no_MODIS_LST" and k in SAT_FIELDS[2:]:use[i]=False
        if name=="no_urban_context" and k in STATIC_FIELDS:use[i]=False
        if name=="no_summer_VIIRS" and (k.startswith("S2_summer") or k.startswith("VIIRS")):use[i]=False
        if name=="no_physical_anchor" and k in ("physical_prior","latent_prior_mm","three_day_rule"):use[i]=False
        if name=="weather_physics_only" and (k in SAT_FIELDS or k in STATIC_FIELDS):use[i]=False
    return use

def state_initial(n):
    return [np.zeros(n,"float32"),np.zeros(n,"float32"),np.zeros(n,"int16"),np.zeros(n,"float32")]
def features_for_day(met,sat,st,state,p,i):
    store,last,age,lastw=state
    prior,left,a,m=physics(store,st[:,1],met,p)
    rule=np.where((age>0)&(age<=3),last,prior)
    x=np.column_stack([prior,left,last,np.minimum(age,60),lastw,rule,np.full(len(prior),(i+1)/213),met,sat,st]).astype("float32")
    if x.shape[1]!=len(FEATURES):raise AssertionError("Feature mismatch")
    return x,prior,left,rule,a,m
def next_state(state,prior,left,y,w,p):
    store,inc=update(prior,left,y,w,p);hist=w>0
    return [store,np.where(hist,y,state[1]),np.where(hist,1,np.where(state[2]>0,state[2]+1,0)).astype("int16"),np.where(hist,w,state[3])],inc
def training_rows(keys,p,mode,seed,cap):
    xx=[];yy=[];ww=[]
    for c,y in keys:
        d=load_sample(c,y);state=state_initial(len(d["static"]));rng=np.random.default_rng(stable_seed(c,y)+seed)
        for i,(met,sat,obs) in enumerate(zip(d["met"],d["sat"],d["obs"])):
            target,w=targets(obs,mode);ix=np.flatnonzero(w>0)
            if len(ix)>cap:ix=rng.choice(ix,cap,replace=False)
            x,prior,left,rule,a,m=features_for_day(met,sat,d["static"],state,p,i)
            if len(ix):
                xx.append(x[ix]);yy.append(target[ix]);ww.append(w[ix]*d["area"][ix])
            state,_=next_state(state,prior,left,target,w,p)
    if not xx:raise ValueError("Empty labels")
    return np.concatenate(xx),np.concatenate(yy),np.concatenate(ww)

def spec():
    allc=list(CITIES);sp=[]
    def add(name,cs,mode="both",variant="full",seeds=(17,)):
        sp.append(dict(name=name,cities=list(cs),mode=mode,variant=variant,seeds=list(seeds)))
    add("regional_full",allc,seeds=SEEDS)
    for p,cs in PROVINCES.items():add("heldout_"+p,[c for c in allc if c not in cs])
    add("holdout_Landsat",allc,"only_S2");add("holdout_S2",allc,"only_Landsat")
    if TRAIN_ABLATIONS:
        for v in ("no_MODIS_snow","no_MODIS_LST","no_urban_context","no_summer_VIIRS","no_physical_anchor","weather_physics_only"):add("ablation_"+v,allc,variant=v,seeds=SEEDS)
    return sp

def modeldir(name):return OUT/"models"/name
def train_all():
    specs=spec();jwrite(specs,OUT/"model_experiments.json")
    for s in specs:
        root=modeldir(s["name"]);root.mkdir(parents=True,exist_ok=True)
        train=[(c,y) for c in s["cities"] for y in TRAIN];valid=[(c,y) for c in s["cities"] for y in VALID]
        lock=dict(schema=SCHEMA,**s,train=train,validation=valid,feature_names=list(FEATURES),samples=SAMPLE_N,train_per_day=TRAIN_PER_DAY,trials=PHYS_TRIALS,
                  cache_signatures={f"{c}/{y}":json.loads((cache_dir(c,y)/"DONE.json").read_text())["signature"] for c,y in train+valid})
        lock=json.loads(json.dumps(lock))
        if (root/"protocol.json").is_file() and json.loads((root/"protocol.json").read_text())!=lock:raise ValueError("Model protocol changed: "+str(root))
        jwrite(lock,root/"protocol.json")
        if (root/"DONE.json").is_file() and all((root/f"model_{seed}.joblib").exists() for seed in s["seeds"]):
            print("Model already fitted",s["name"]);continue
        print("Fitting",s["name"],"training city-winters",len(train),flush=True)
        parent=root
        if s["name"].startswith("ablation_"):parent=modeldir("regional_full")
        if (parent/"physics.json").exists():
            p=np.array(json.loads((parent/"physics.json").read_text())["parameters"],"float32")
            if parent!=root:shutil.copy2(parent/"physics_calibration.csv",root/"physics_calibration.csv")
        else:
            p,cal=calibrate(train,valid,s["mode"]);csv(cal,root/"physics_calibration.csv")
        jwrite({"names":PARAMS,"parameters":p.tolist()},root/"physics.json")
        use=feature_mask(s["variant"],s["mode"])
        Xv,Yv,Wv=training_rows(valid,p,s["mode"],0,SAMPLE_N)
        rows=[]
        for seed in s["seeds"]:
            X,Y,W=training_rows(train,p,s["mode"],seed,TRAIN_PER_DAY)
            model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=31,learning_rate=.07,l2_regularization=1.0,
                      min_samples_leaf=40,early_stopping=False,random_state=seed)
            with threadpool_limits(limits=NTHREADS):
                model.fit(X[:,use],Y,sample_weight=W)
                est=np.clip(model.predict(Xv[:,use]),0,1)
            old=Xv[:,0]
            options=(1.0,) if s["variant"]=="no_physical_anchor" else (.25,.5,.75,.9)
            loss=[np.sqrt(np.average((a*est+(1-a)*old-Yv)**2,weights=Wv)) for a in options]
            beta=float(options[np.argmin(loss)])
            train_pred=None
            with threadpool_limits(limits=NTHREADS):train_pred=np.clip(model.predict(X[:,use]),0,1)*beta+X[:,0]*(1-beta)
            rows.extend([dict(seed=seed,split="train",RMSE_pp=100*np.sqrt(np.average((train_pred-Y)**2,weights=W)),n=len(Y),beta=beta),
                         dict(seed=seed,split="validation",RMSE_pp=100*min(loss),n=len(Yv),beta=beta)])
            obj=dict(model=model,mask=use,beta=beta,features=FEATURES)
            tmp=root/f"model_{seed}.partial";joblib.dump(obj,tmp,compress=3);tmp.replace(root/f"model_{seed}.joblib")
            del X,Y,W,train_pred
        csv(rows,root/"fit_scores.csv");jwrite(dict(name=s["name"],models=s["seeds"]),root/"DONE.json")

def load_model(name):
    root=modeldir(name);s=json.loads((root/"protocol.json").read_text());d=json.loads((root/"physics.json").read_text())
    if not (root/"DONE.json").exists():raise FileNotFoundError(f"Incomplete model {name}")
    models=[joblib.load(root/f"model_{seed}.joblib") for seed in s["seeds"]]
    return s,np.array(d["parameters"],"float32"),models

def predict(models,x,prior):
    z=[]
    with threadpool_limits(limits=NTHREADS):
        for m in models:
            e=np.clip(m["model"].predict(x[:,m["mask"]]),0,1)
            z.append(m["beta"]*e+(1-m["beta"])*prior)
    a=np.stack(z);return np.clip(a.mean(0),0,1),a.std(0)

def weighted_terms(y,w,p):
    good=(w>0)&np.isfinite(y)&np.isfinite(p)
    e=(p[good]-y[good]).astype("float64");w=w[good].astype("float64")
    return dict(n=int(good.sum()),weight=w.sum(),sse=np.sum(w*e*e),sae=np.sum(w*np.abs(e)),bias=np.sum(w*e))

def terms_rows(y,w,preds,area,fields):
    ok=w>0
    for p in preds.values():ok&=np.isfinite(p)
    w=np.where(ok,w*area,0)
    return [dict(**fields,method=k,**weighted_terms(y,w,p)) for k,p in preds.items()]

def score_table(q,keys):
    if q.empty:return pd.DataFrame()
    s=q.groupby(keys,dropna=False,as_index=False)[["n","weight","sse","sae","bias"]].sum()
    s=s[s.weight>0].copy();s["RMSE_pp"]=100*np.sqrt(s.sse/s.weight);s["MAE_pp"]=100*s.sae/s.weight;s["bias_pp"]=100*s.bias/s.weight
    return s

def sample_run(c,y,name,d,model,gap=0,mode_override=None):
    s,p,models=model;mode=s["mode"] if mode_override is None else mode_override
    st=d["static"];area=d["area"];state=state_initial(len(st));rows=[];daily=[]
    for i,(met,sat,obs,era,day) in enumerate(zip(d["met"],d["sat"],d["obs"],d["era"],dates(y))):
        target,w=targets(obs,mode)
        x,prior,left,rule,a,m=features_for_day(met,sat,st,state,p,i);pred,sd=predict(models,x,prior)
        previous=state[1];age=state[2]
        preds={"V3":pred,"calibrated_physics":prior,"persistence":previous,"gap3":rule,"ERA5":era[:,0]}
        masked=gap>0 and any(start<=i<start+gap for start in (40,115))
        fields=dict(city=c,winter=y,split=split(y),province=province(c),date=day,experiment=name,gap_days=gap)
        if gap==0 or masked:
            refs={"fusion":targets(obs,"both"),"Sentinel2":targets(obs,"only_S2"),"Landsat":targets(obs,"only_Landsat")}
            if name=="holdout_S2":refs={"Sentinel2":refs["Sentinel2"]}
            if name=="holdout_Landsat":refs={"Landsat":refs["Landsat"]}
            for r,(truth,weight) in refs.items():
                rows.extend(terms_rows(truth,weight,preds,area,dict(**fields,reference=r,region="all",age_bin="all")))
                if gap==0 and name=="regional_full" and r=="fusion":
                    for label,ok in [("first",age==0),("1",age==1),("2-3",(age>=2)&(age<=3)),("4-7",(age>=4)&(age<=7)),("8-14",(age>=8)&(age<=14)),("15+",age>=15)]:
                        if np.any((weight>0)&ok):rows.extend(terms_rows(truth,weight*ok,preds,area,dict(**fields,reference=r,region="all",age_bin=label)))
        w_use=np.zeros_like(w) if masked else w
        state,inc=next_state(state,prior,left,target,w_use,p)
        if np.max(np.abs(state[0]-left-inc))>1e-4:raise ArithmeticError("State closure")
    return rows

def validate_all():
    root=OUT/"sample_validation";root.mkdir(parents=True,exist_ok=True)
    specs=spec()
    for s in specs:
        name=s["name"];model=load_model(name)
        for c in CITIES:
            if name.startswith("heldout_") and c in s["cities"]:continue
            for y in YEARS:
                if name.startswith("ablation_") and y not in TEST:continue
                dest=root/name/c/f"{y}.csv"
                if dest.exists():continue
                print("Validation",name,c,ylab(y),flush=True);d=load_sample(c,y)
                rows=sample_run(c,y,name,d,model)
                if name=="regional_full" and y in TEST:
                    for duration in (7,14,28):rows+=sample_run(c,y,name,d,model,gap=duration)
                csv(rows,dest)

def geo(path,g,names,compact=False):
    rio=require_rio();f=rio.open(path,"w",driver="GTiff",width=g.n,height=g.n,count=len(names),dtype="uint16" if compact else "float32",
        nodata=65535 if compact else -9999,transform=g.aff,crs=g.crs,compress="deflate",tiled=True,blockxsize=128,blockysize=128,predictor=2 if compact else 3,interleave="band",BIGTIFF="IF_SAFER")
    f.descriptions=tuple(names)
    if compact:f.scales=(.0001,)*len(names)
    return f
def write_map(f,g,i,z,compact=False):
    if compact:
        if not np.isfinite(z).all():raise ValueError("Nonfinite reconstruction")
        a=np.full(g.mask.shape,65535,"uint16");a.flat[g.ids]=np.rint(np.clip(z,0,1)*10000).astype("uint16")
    else:
        a=np.full(g.mask.shape,-9999,"float32");a.flat[g.ids]=np.where(np.isfinite(z),z,-9999)
    f.write(a,i)
def mean(z,w):
    ok=np.isfinite(z)&(w>0)
    return float(np.average(z[ok],weights=w[ok])) if ok.any() else np.nan
class Seasonal:
    def __init__(self,n):
        self.v={k:np.zeros(n,"float32") for k in ("snow_days","score_sum","accumulation_mm","melt_mm","correction_mm","snowfall_mm","peak_storage_mm","optical_days","ensemble_sd_sum","snow_days_04","snow_days_06")}
        self.first=np.zeros(n,"int16");self.last=self.first.copy();self.gone=self.first.copy();self.streak=self.first.copy();self.dry=self.first.copy()
    def add(self,i,score,a,m,inc,storage,obsw,snow,sd):
        self.streak=np.where(score>=CUTOFF,self.streak+1,0);stable=self.streak>=3
        self.first[(self.first==0)&stable]=i-2;self.last[stable]=i
        self.dry=np.where(score<CUTOFF,self.dry+1,0);self.gone[stable]=0
        ok=(self.gone==0)&(self.first>0)&(self.dry>=3);self.gone[ok]=i-2
        for k,z in [("snow_days",score>=CUTOFF),("score_sum",score),("accumulation_mm",a),("melt_mm",m),("correction_mm",inc),("snowfall_mm",snow),("optical_days",obsw>0),("ensemble_sd_sum",sd),("snow_days_04",score>=.4),("snow_days_06",score>=.6)]:self.v[k]+=z
        self.v["peak_storage_mm"]=np.maximum(self.v["peak_storage_mm"],storage)
    def finish(self,n,storage):
        v=self.v
        v["mean_analysis_score"]=v.pop("score_sum")/n;v["mean_ensemble_sd"]=v.pop("ensemble_sd_sum")/n
        v["onset_day"]=np.where(self.first>1,self.first,np.nan)
        v["disappearance_day"]=np.where(self.gone>0,self.gone,np.nan)
        v["left_censored"]=(self.first==1).astype(float);v["right_censored"]=((self.first>0)&(self.gone==0)).astype(float)
        v["no_sustained_snow"]=(self.first==0).astype(float);v["end_storage_mm"]=storage
        v["closure_mm"]=storage-v["accumulation_mm"]+v["melt_mm"]-v["correction_mm"]
        if np.max(np.abs(v["closure_mm"]))>.02:raise ArithmeticError("Seasonal budget closure failed")
        return v

def regional_root(c,y):return OUT/"regional_100m"/c/str(y)
def load_month(c,y,m):
    with np.load(cache_dir(c,y)/(m+".npz"),allow_pickle=False) as d:return {k:d[k].astype("float32") for k in d.files}

def density_rows(c,y,st,extra,area,v):
    rows=[]
    for epoch,b in [("year_appropriate",st[:,1]),("fixed_2015",extra[:,0]),("fixed_2020",extra[:,1]),("fixed_2025_descriptive",extra[:,2])]:
        for lo,hi in [(0,1.001)]+list(zip(DENSITY[:-1],DENSITY[1:])):
            ok=(b>=lo)&(b<hi)&np.isfinite(b)
            if not ok.any():continue
            row=dict(city=c,winter=y,split=split(y),province=province(c),density_epoch=epoch,lower=lo,upper=min(hi,1),cells=int(ok.sum()),area_km2=area[ok].sum()*.01)
            for k,z in v.items():row[k]=mean(z,area*ok)
            rows.append(row)
    return rows

def native_mapping(g,year):
    rio=require_rio();rows=[]
    for sensor in SENSORS[2:4]:
        with rio.open(path_for(g.city,f"{sensor}_{months(year)[0]}")) as ds:
            c,r=(~ds.transform)*g.xy;c=np.floor(c).astype(int);r=np.floor(r).astype(int)
            inside=(c>=0)&(c<ds.width)&(r>=0)&(r<ds.height)
            id=np.where(inside,r*ds.width+c,-1);size=ds.width*ds.height
            rows.append((id,size,float(abs(ds.transform.a*ds.transform.e))))
    return rows
def native_terms(pred,ndsi,area,footprint):
    id,size,pixelarea=footprint;ok=(id>=0)&np.isfinite(ndsi)&np.isfinite(pred)
    if not ok.any():return np.empty((0,2))
    w=area[ok];j=id[ok]
    den=np.bincount(j,weights=w,minlength=size);a=np.bincount(j,weights=w*pred[ok],minlength=size);b=np.bincount(j,weights=w*ndsi[ok],minlength=size)
    good=den*10000>=.8*pixelarea
    return np.column_stack([a[good]/den[good],b[good]/den[good]])

def reconstruct(c,y,g,full,nomodis=None):
    dst=regional_root(c,y);dst.mkdir(parents=True,exist_ok=True)
    s,p,models=full
    lock=dict(schema=SCHEMA,cache=json.loads((cache_dir(c,y)/"DONE.json").read_text())["signature"],model=[sha(modeldir("regional_full")/f"model_{seed}.joblib") for seed in s["seeds"]],daily=SAVE_DAILY)
    vf=v2_folder(c,y)
    vp=vf/"prior.tif" if vf is not None else None
    lock["frozen_V2_prior_signature"]=fingerprint([vp]) if vp is not None and vp.exists() else None
    marker=dst/"DONE.json"
    if marker.is_file():
        if json.loads(marker.read_text())==lock:return
        raise RuntimeError("Reconstruction configuration changed: "+str(dst))
    with np.load(cache_dir(c,y)/"static.npz",allow_pickle=False) as d:st=d["static"];extra=d["extra"];area=d["area"];ids=d["ids"]
    if not np.array_equal(ids,g.ids):raise ValueError("Cache grid index mismatch")
    state=state_initial(len(st));season=Seasonal(len(st));daily=[];terms=[];native=[]
    if nomodis is not None:
        _,pn,mn=nomodis;sn=state_initial(len(st));footprints=native_mapping(g,y)
    i=0
    with ExitStack() as stack:
        require_disk(dst)
        legacy_prior=None
        if vp is not None and vp.exists():
            rio=require_rio();legacy_prior=stack.enter_context(rio.open(vp))
            if legacy_prior.shape!=g.mask.shape or legacy_prior.transform!=g.aff or legacy_prior.crs!=g.crs or list(legacy_prior.descriptions)!=[d+"_prior" for d in dates(y)]:
                raise ValueError("Frozen V2 prior grid or dates differ")
        if SAVE_DAILY:
            priorfile=stack.enter_context(geo(dst/"prior.tif",g,[d+"_prior" for d in dates(y)],True))
            postfile=stack.enter_context(geo(dst/"analysis.tif",g,[d+"_analysis" for d in dates(y)],True))
        for month in months(y):
            print("Reconstruction",c,ylab(y),month,flush=True)
            data=load_month(c,y,month)
            for met,sat,obs,era,day in zip(data["met"],data["sat"],data["obs"],data["era"],[d for d in dates(y) if d.startswith(month)]):
                target,w=targets(obs,"both")
                x,prior,left,rule,a,m=features_for_day(met,sat,st,state,p,i)
                pred,sd=predict(models,x,prior)
                previous=state[1];age=state[2];preds={"V3":pred,"calibrated_physics":prior,"persistence":previous,"gap3":rule,"ERA5":era[:,0]}
                if legacy_prior is not None:
                    scale=legacy_prior.scales[i];offset=legacy_prior.offsets[i]
                    if np.issubdtype(np.dtype(legacy_prior.dtypes[i]),np.integer) and not np.isclose(scale,.0001):raise ValueError("Unexpected frozen V2 score scale")
                    preds["V2_frozen"]=read(legacy_prior,i+1)[g.mask]*scale+offset
                refs={"fusion":(target,w),"Sentinel2":targets(obs,"only_S2"),"Landsat":targets(obs,"only_Landsat")}
                fields=dict(city=c,winter=y,split=split(y),province=province(c),date=day,experiment="regional_full_grid",gap_days=0)
                for name,(z,wt) in refs.items():terms.extend(terms_rows(z,wt,preds,area,dict(**fields,reference=name,region="all",age_bin="all")))
                for lo,hi in zip(DENSITY[:-1],DENSITY[1:]):
                    ok=(st[:,1]>=lo)&(st[:,1]<hi)
                    terms.extend(terms_rows(target,w*ok,preds,area,dict(**fields,reference="fusion",region=f"built_{lo}_{hi}",age_bin="all")))
                for label,ok in [("first",age==0),("1",age==1),("2-3",(age>=2)&(age<=3)),("4-7",(age>=4)&(age<=7)),("8-14",(age>=8)&(age<=14)),("15+",age>=15)]:
                    terms.extend(terms_rows(target,w*ok,preds,area,dict(**fields,reference="fusion",region="all",age_bin=label)))
                state,inc=next_state(state,prior,left,target,w,p)
                analysis=np.clip(pred+p[-1]*w*(target-pred),0,1)
                season.add(i+1,analysis,a,m,inc,state[0],w,met[:,1],sd)
                if SAVE_DAILY:write_map(priorfile,g,i+1,pred,True);write_map(postfile,g,i+1,analysis,True)
                row=dict(city=c,winter=y,split=split(y),date=day,ERA5=mean(era[:,0],area),ERA5_SWE_mm=mean(era[:,1],area),ERA5_snow_depth_mm=mean(era[:,2],area),ERA5_snowmelt_mm=mean(era[:,3],area),
                    physical=mean(prior,area),prior=mean(pred,area),analysis=mean(analysis,area),matched_prior=mean(pred,w*area),matched_ERA5=mean(era[:,0],w*area),optical=mean(target,w*area),optical_coverage=mean((w>0),area),S2=mean(obs[:,0],obs[:,1]*area),Landsat=mean(obs[:,2],obs[:,3]*area),
                    accumulation_mm=mean(a,area),melt_mm=mean(m,area),correction_mm=mean(inc,area),storage_mm=mean(state[0],area),ensemble_sd=mean(sd,area))
                row.update({k:mean(sat[:,j],area) for j,k in enumerate(SAT_FIELDS)})
                row["V2_frozen"]=mean(preds["V2_frozen"],area) if "V2_frozen" in preds else np.nan
                daily.append(row)
                if nomodis is not None:
                    xn,q,leftn,_,_,_=features_for_day(met,sat,st,sn,pn,i);predn,_=predict(mn,xn,q)
                    for j,sensor in enumerate(SENSORS[2:4]):
                        xy=native_terms(predn,sat[:,j],area,footprints[j])
                        if len(xy):
                            native.extend(dict(city=c,winter=y,date=day,sensor=sensor,score=float(x),NDSI=float(z)) for x,z in xy)
                    sn,_=next_state(sn,q,leftn,target,w,pn)
                i+=1
    if i!=len(dates(y)):raise ValueError("Incomplete winter")
    v=season.finish(i,state[0]);v["built_fraction"]=st[:,1];v["land_fraction"]=area
    with geo(dst/"season.tif",g,list(v)) as ds:
        for i,z in enumerate(v.values(),1):write_map(ds,g,i,z)
    csv(daily,dst/"daily.csv");csv(terms,dst/"terms.csv");csv(density_rows(c,y,st,extra,area,v),dst/"density.csv")
    csv(pd.DataFrame(native,columns=["city","winter","date","sensor","score","NDSI"]),dst/"native_MODIS_pairs.csv")
    jwrite(lock,marker)

def reconstruct_all():
    full=load_model("regional_full")
    nomodis=load_model("ablation_no_MODIS_snow") if TRAIN_ABLATIONS else None
    for c in CITIES:
        g=Grid(c)
        for y in YEARS:reconstruct(c,y,g,full,nomodis if y in TEST else None)

def frozen_v2_all():
    import legacy_v2 as v2
    old=json.loads((PREVIOUS_STUDY/"protocol.json").read_text(encoding="utf-8-sig"))
    chosen=Path(old["source"])
    if not chosen.exists():chosen=V2_BASE/chosen.name
    if not chosen.exists():raise FileNotFoundError("Exact previously frozen Harbin V2 checkpoint folder required: "+str(chosen))
    for seed,expected in old["weights"].items():
        if sha(chosen/f"member_{seed}.pt")!=expected:raise ValueError("V2 checkpoint hash mismatch")
    if sha(chosen/"settings.json")!=old["config"]:raise ValueError("V2 config mismatch")
    v2.BASE=V2_BASE;v2.RAW=RAW;v2.V2_DIR=chosen
    folder,cfg,v1,params=v2.locate()
    if sha(v1/"model.json")!=old["v1"]:raise ValueError("V1 config mismatch")
    models=v2.restore(folder,cfg["seeds"]);v2.OUT=OUT/"frozen_V2_extended";v2.OUT.mkdir(parents=True,exist_ok=True)
    v2.SAVE_DAILY=SAVE_DAILY
    for c in CITIES:
        pending=[y for y in YEARS if not (PREVIOUS_STUDY/"grid_100"/c/str(y)/"DONE").exists()]
        if pending:v2.process((c,),100,tuple(pending),models,params)

def v2_folder(c,y):
    a=PREVIOUS_STUDY/"grid_100"/c/str(y)
    if (a/"DONE").is_file():return a
    b=OUT/"frozen_V2_extended"/"grid_100"/c/str(y)
    return b if (b/"DONE").is_file() else None

def station_eval():
    root=OUT/"reference";root.mkdir(parents=True,exist_ok=True)
    refzip=OUT/"reference_audit"/"UrbanSnow_Reference_Audit_report.zip"
    if RUN_REFERENCE_AUDIT and not refzip.exists():
        import reference_all_years as ra
        ra.HOME=HOME;ra.STUDY=OUT;ra.ROOT=OUT/"reference_audit";ra.WINTERS=YEARS
        try:ra.run()
        except Exception as e:print("NOAA audit failed:",e,flush=True)
    sources=[]
    if not refzip.exists():refzip=REFERENCE_AUDIT
    if refzip.exists():
        with zipfile.ZipFile(refzip) as z:
            q=pd.read_csv(z.open("reference_candidates.csv"),dtype={"station_id":str,"source_flag":str});sources.append(("provisional",q))
            if "city_coverage.csv" in z.namelist():csv(pd.read_csv(z.open("city_coverage.csv")),root/"candidate_coverage.csv")
    if APPROVED_REFERENCE.exists():
        q=pd.read_csv(APPROVED_REFERENCE,dtype={"station_id":str})
        q=q[(pd.to_numeric(q.independent,errors="coerce")==1)&(pd.to_numeric(q.qc_pass,errors="coerce")==1)]
        if len(q):sources.append(("user_confirmed",q))
    if not sources:return
    rio=require_rio();from rasterio.warp import transform
    from rasterio.windows import Window
    rows=[];reject=[]
    for status,q in sources:
        q=q.copy();q["datetime"]=pd.to_datetime(q.date,format="%Y-%m-%d",errors="coerce")
        q["winter"]=q.datetime.dt.year-(q.datetime.dt.month<=4)
        q=q[q.winter.isin(YEARS)&(~q.datetime.dt.month.between(5,9))&q.city.isin(CITIES)]
        q=q[~q.duplicated(["city","station_id","date"],keep=False)]
        for (c,y),a in q.groupby(["city","winter"]):
            y=int(y);vp=regional_root(c,y)/"prior.tif"
            if not vp.exists():continue
            f2=v2_folder(c,y)
            with ExitStack() as stack:
                inputs={"V3":stack.enter_context(rio.open(vp))}
                if f2 and (f2/"prior.tif").exists():inputs["V2"]=stack.enter_context(rio.open(f2/"prior.tif"))
                for r in a.itertuples():
                    try:
                        truth=float(r.snow_present) if pd.notna(r.snow_present) and str(r.snow_present)!="" else int(float(r.snow_depth_cm)>=1)
                        if truth not in (0,1) or int(r.qc_pass)!=1:continue
                        for name,ds in inputs.items():
                            x,z=transform("EPSG:4326",ds.crs,[float(r.longitude)],[float(r.latitude)])
                            row,col=ds.index(x[0],z[0]);band=ds.descriptions.index(r.datetime.strftime("%Y%m%d")+"_prior")+1
                            if not(0<=row<ds.height and 0<=col<ds.width):continue
                            value=ds.read(band,window=Window(col,row,1,1),masked=True).astype(float).filled(np.nan)[0,0]
                            value=value*ds.scales[band-1]+ds.offsets[band-1]
                            if np.isfinite(value) and 0<=value<=1:
                                rows.append(dict(status=status,city=c,winter=y,split=split(y),station_id=r.station_id,date=r.date,method=name,truth=int(truth),score=value,source=getattr(r,"source_flag","unknown")))
                    except Exception as e:reject.append(dict(status=status,city=c,date=r.date,error=str(e)))
    m=pd.DataFrame(rows);csv(m,root/"station_pairs.csv");csv(pd.DataFrame(reject,columns=["status","city","date","error"]),root/"rejected.csv")
    if m.empty:return
    metrics=[]
    def ratio(a,b):return a/b if b else np.nan
    for level,keys in [("pooled",["status","method"]),("split",["status","method","split"]),("city",["status","method","city"]),("source",["status","method","source"])]:
        for key,z in m.groupby(keys):
            for threshold in (.4,.5,.6):
                tn,fp,fn,tp=np.bincount(z.truth.to_numpy()*2+(z.score.to_numpy()>=threshold).astype(int),minlength=4)
                se=ratio(tp,tp+fn);sp=ratio(tn,tn+fp)
                metrics.append(dict(level=level,**dict(zip(keys,key if isinstance(key,tuple) else (key,))),threshold=threshold,pairs=len(z),tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=se,specificity=sp,balanced_accuracy=(se+sp)/2,CSI=ratio(tp,tp+fp+fn),accuracy=(tp+tn)/len(z),always_snow=z.truth.mean()))
    csv(metrics,root/"station_metrics.csv")

def savefig(fig,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    for ext in (".png",".pdf"):fig.savefig(p.with_suffix(ext),dpi=DPI,bbox_inches="tight")
    plt.close(fig)
def read_completed():
    tr=[];day=[];density=[];native=[];warn=[];coverage=[];support=[]
    for c in CITIES:
        for y in YEARS:
            root=regional_root(c,y);ok=(root/"DONE.json").exists()
            support.append(dict(city=c,winter=y,split=split(y),complete=ok,frozen_V2=v2_folder(c,y) is not None))
            if (cache_dir(c,y)/"DONE.json").exists():
                coverage.append(pd.read_csv(cache_dir(c,y)/"coverage.csv"))
                w=pd.read_csv(cache_dir(c,y)/"warnings.csv")
                if len(w):warn.append(w.assign(city=c,winter=y))
            if ok:
                tr.append(pd.read_csv(root/"terms.csv"));day.append(pd.read_csv(root/"daily.csv"));density.append(pd.read_csv(root/"density.csv"))
                n=pd.read_csv(root/"native_MODIS_pairs.csv")
                if len(n):native.append(n)
    cat=lambda x:pd.concat(x,ignore_index=True) if x else pd.DataFrame()
    samples=[pd.read_csv(p) for p in (OUT/"sample_validation").glob("*/*/*.csv")]
    return cat(tr),cat(day),cat(density),cat(native),cat(warn),cat(coverage),pd.DataFrame(support),cat(samples)

def overview(c,daily,figdir):
    rio=require_rio();fig=plt.figure(figsize=(12,16),layout="constrained")
    gs=fig.add_gridspec(8,2,width_ratios=[4.4,1.15]);axs=[];ims=[]
    for i,y in enumerate(YEARS):
        a=fig.add_subplot(gs[i,0]);b=fig.add_subplot(gs[i,1]);axs.append(a)
        q=daily[(daily.city==c)&(daily.winter==y)].copy()
        a.set_title(f"{ylab(y)}  {split(y)}",loc="left",fontweight="bold")
        if q.empty:a.text(.5,.5,"Not completed",ha="center",transform=a.transAxes);b.axis("off");continue
        d=pd.to_datetime(q.date.astype(str),format="%Y%m%d")
        a.plot(d,q.ERA5,c="#bd8860",lw=1.1,label="ERA5 snow fraction")
        a.plot(d,q.physical,c="#84909d",lw=.9,label="Calibrated physics")
        a.plot(d,q.prior,c="#635d9c",lw=1.0,label="V3 prior")
        if "V2_frozen" in q:a.plot(d,q.V2_frozen,c="#8e98ab",lw=.8,ls="--",label="Frozen V2 prior")
        a.plot(d,q.analysis,c="#087d82",lw=1.5,label="V3 updated")
        a.scatter(d,q.S2,marker="o",s=9,c="#202b30",label="S2 (observed subset)")
        a.scatter(d,q.Landsat,marker="^",s=10,c="#bd7633",label="Landsat (observed subset)")
        a.plot(d,q.matched_prior,ls="none",marker=".",ms=2.5,c="#8654a2",alpha=.7,label="V3 prior (matched subset)")
        a.set_xlim(pd.Timestamp(f"{y}-10-01"),pd.Timestamp(f"{y+1}-04-30"));a.set_ylim(-.03,1.04)
        a.xaxis.set_major_locator(mdates.MonthLocator());a.xaxis.set_major_formatter(mdates.DateFormatter("%b"));a.set_ylabel("Snow score / fraction")
        a.grid(alpha=.22);p=regional_root(c,y)/"season.tif"
        if p.exists():
            with rio.open(p) as ds:
                a0=read(ds,ds.descriptions.index("mean_analysis_score")+1)
            im=b.imshow(a0,cmap="viridis",vmin=0,vmax=1,interpolation="nearest");ims.append(im)
        b.set_title("Mean updated score",fontsize=9);b.set_xticks([]);b.set_yticks([])
        if i==0:a.legend(loc="upper center",ncol=4,fontsize=7.0,frameon=False,bbox_to_anchor=(.5,1.01))
    if ims:fig.colorbar(ims[-1],ax=[fig.axes[i] for i in range(1,16,2)],shrink=.6,label="Snow score")
    fig.suptitle(c+" | Eight-winter reconstruction at 100 m",fontsize=16,fontweight="bold")
    savefig(fig,figdir/f"overview_{c}")

def bootstrap_paired(q,baseline,metric="RMSE",B=1000,block=14):
    rng=np.random.default_rng(42+block);methods=["V3",baseline]
    total=np.zeros((B,2,3))
    for y,r in q.groupby("winter"):
        idx=pd.MultiIndex.from_product([dates(int(y)),methods],names=["date","method"])
        z=r.assign(date=r.date.astype(str)).groupby(["date","method"])[["sse","sae","weight"]].sum().reindex(idx,fill_value=0).to_numpy().reshape(-1,2,3)
        n=len(z);starts=rng.integers(0,n,(B,int(np.ceil(n/block))))
        pos=((starts[:,:,None]+np.arange(block))%n).reshape(B,-1)[:,:n]
        f=np.zeros((B,n),np.int16);np.add.at(f,(np.arange(B)[:,None],pos),1)
        total+=np.einsum("bd,dmk->bmk",f,z)
    with np.errstate(divide="ignore",invalid="ignore"):
        v=100*(np.sqrt(total[:,:,0]/total[:,:,2]) if metric=="RMSE" else total[:,:,1]/total[:,:,2])
    gain=v[:,1]-v[:,0];gain=gain[np.isfinite(gain)]
    return np.percentile(gain,[2.5,50,97.5]) if len(gain) else (np.nan,)*3

def summarize():
    tr,daily,density,native,warn,coverage,support,sample=read_completed()
    figdir=OUT/"figures";tables=OUT/"tables";figdir.mkdir(parents=True,exist_ok=True);tables.mkdir(exist_ok=True)
    sheets={"run_completeness":support,"input_warnings":warn,"satellite_availability_daily":coverage}
    fit=[]
    for f in (OUT/"models").glob("*/fit_scores.csv"):fit.append(pd.read_csv(f).assign(experiment=f.parent.name))
    if fit:sheets["model_fit_train_validation"]=pd.concat(fit,ignore_index=True)
    if not coverage.empty:
        covcols=[k for k in coverage if k.endswith("_available") or k.endswith("_area_fraction")]
        cov=coverage.groupby(["city","winter"])[covcols].mean().reset_index()
        sheets["satellite_availability_winter"]=cov
        v=cov.groupby("winter")[covcols].mean().reindex(YEARS)
        fig,a=plt.subplots(figsize=(10,4.8),layout="constrained");im=a.imshow(v.T,cmap="YlGnBu",vmin=0,vmax=1,aspect="auto")
        a.set_yticks(range(len(covcols)),[k.replace("_available","").replace("_area_fraction","") for k in covcols])
        a.set_xticks(range(len(YEARS)),[ylab(y) for y in YEARS])
        fig.colorbar(im,ax=a,label="Mean daily fraction of active cells with valid observations");a.set_title("Multisensor availability over the eight winters")
        savefig(fig,figdir/"Fig_Multisensor_coverage")
    if not tr.empty:
        q=tr[(tr.reference=="fusion")&(tr.region=="all")&(tr.age_bin=="all")]
        sheets["all_year_city_scores"]=score_table(q,["city","province","winter","split","method"])
        support_v2=q[q.method=="V2_frozen"][["city","winter","date"]].drop_duplicates()
        if len(support_v2):
            paired=q.merge(support_v2,on=["city","winter","date"])
            sheets["V2_paired_subset_scores"]=score_table(paired,["split","method"])
        common=q if len(support_v2)==len(q[q.method=="V3"]) else q[q.method!="V2_frozen"]
        sheets["split_pooled_scores"]=score_table(common,["split","method"])
        sheets["winter_pooled_scores"]=score_table(common,["winter","split","method"])
        sheets["sensor_specific_scores"]=score_table(tr[(tr.region=="all")&(tr.age_bin=="all")],["city","winter","split","reference","method"])
        sheets["density_skill"]=score_table(tr[(tr.reference=="fusion")&(tr.region!="all")],["city","winter","split","region","method"])
        sheets["natural_gap_skill"]=score_table(tr[(tr.reference=="fusion")&(tr.age_bin!="all")],["split","age_bin","method"])
        boot=[]
        for base in ["calibrated_physics","persistence","gap3","ERA5","V2_frozen"]:
            z=q[(q.split=="test")&q.method.isin(["V3",base])]
            common=z.groupby(["city","winter","date"]).method.nunique().reset_index(name="nmethod")
            z=z.merge(common[common.nmethod==2].drop(columns="nmethod"),on=["city","winter","date"])
            if z.empty:continue
            for block in (7,14,28):
                for metric in ("RMSE","MAE"):
                    lo,mid,hi=bootstrap_paired(z,base,metric,block=block)
                    boot.append(dict(baseline=base,metric=metric,block_days=block,lower_pp=lo,median_pp=mid,upper_pp=hi))
        sheets["test_temporal_intervals"]=pd.DataFrame(boot)
        p=sheets["all_year_city_scores"];a=p[p.method=="V3"].pivot(index="city",columns="winter",values="RMSE_pp").reindex(index=CITIES,columns=YEARS)
        fig,ax=plt.subplots(figsize=(11,6),layout="constrained");im=ax.imshow(a,cmap="YlGnBu",aspect="auto",vmin=0)
        for i in range(len(a)):
            for j in range(len(YEARS)):
                v=a.iloc[i,j]
                if np.isfinite(v):ax.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if v>np.nanmax(a)*.65 else "#222",fontsize=9)
        ax.set_yticks(range(len(a)),a.index);ax.set_xticks(range(len(YEARS)),[ylab(y)+"\n"+split(y) for y in YEARS]);fig.colorbar(im,ax=ax,label="RMSE (pp)")
        ax.set_title("Full-grid regional V3 pre-update agreement with optical proxy");savefig(fig,figdir/"Fig_Regional_temporal_skill")
        v=sheets["winter_pooled_scores"];fig,ax=plt.subplots(figsize=(10,4.7),layout="constrained")
        for m,g in v.groupby("method"):ax.plot(g.winter,g.RMSE_pp,marker="o",label=m)
        ax.axvline(2021.5,ls=":",color=".5");ax.axvline(2022.5,ls=":",color=".5")
        ax.set_xticks(YEARS,[ylab(y) for y in YEARS]);ax.set_ylabel("RMSE (pp)");ax.legend(ncol=3,frameon=False);ax.grid(alpha=.25)
        ax.set_title("All eight winters | training, validation and temporal test");savefig(fig,figdir/"Fig_All_winter_model_skill")
    if not sample.empty:
        q=sample[(sample.region=="all")&(sample.age_bin=="all")]
        sheets["sample_validation_scores"]=score_table(q,["experiment","city","province","winter","split","gap_days","reference","method"])
        sheets["spatiotemporal_test"]=score_table(q[(q.experiment.str.startswith("heldout_"))&(q.split=="test")&(q.reference=="fusion")&(q.gap_days==0)],["province","method"])
        sheets["spatial_all_winters"]=score_table(q[q.experiment.str.startswith("heldout_")&(q.reference=="fusion")],["province","winter","split","method"])
        sheets["withheld_sensor_scores"]=score_table(q[q.experiment.str.startswith("holdout_")],["experiment","winter","split","reference","method"])
        sheets["synthetic_gap_scores"]=score_table(q[(q.experiment=="regional_full")&(q.reference=="fusion")&(q.gap_days>0)],["gap_days","method"])
        sheets["regional_retrained_ablation"]=score_table(q[q.experiment.str.startswith("ablation_")|(q.experiment.eq("regional_full")&q.split.eq("test")&q.gap_days.eq(0))].query("reference=='fusion'"),["experiment","method"])
        intervals=[]
        scopes={"province_holdout_test":q[(q.experiment.str.startswith("heldout_"))&(q.split=="test")&(q.reference=="fusion")],
                "Landsat_withheld_test":q[(q.experiment=="holdout_Landsat")&(q.split=="test")],
                "S2_withheld_test":q[(q.experiment=="holdout_S2")&(q.split=="test")]}
        for days in (7,14,28):scopes[f"optical_gap_{days}d"]=q[(q.experiment=="regional_full")&(q.gap_days==days)&(q.reference=="fusion")]
        for label,z in scopes.items():
            for base in ("calibrated_physics","persistence","gap3","ERA5"):
                t=z[z.method.isin(["V3",base])]
                if len(t) and t.weight.sum()>0:
                    lo,mid,hi=bootstrap_paired(t,base,block=14)
                    intervals.append(dict(scope=label,baseline=base,lower_pp=lo,median_pp=mid,upper_pp=hi))
        sheets["blocked_test_intervals"]=pd.DataFrame(intervals)
        ab=[]
        full=q[(q.experiment=="regional_full")&(q.split=="test")&(q.reference=="fusion")&(q.gap_days==0)&(q.method=="V3")]
        for name,z in q[(q.experiment.str.startswith("ablation_"))&(q.reference=="fusion")&(q.method=="V3")].groupby("experiment"):
            pair=full.merge(z,on=["city","winter","date"],suffixes=("_full","_ablation"),validate="one_to_one")
            if len(pair) and np.allclose(pair.weight_full,pair.weight_ablation):
                a=pair[["city","winter","date"]].copy()
                b=a.copy()
                for col in ("n","weight","sse","sae","bias"):
                    a[col]=pair[col+"_full"];b[col]=pair[col+"_ablation"]
                a["method"]="V3";b["method"]="ablation"
                lo,mid,hi=bootstrap_paired(pd.concat([a,b]),"ablation",block=14)
                ab.append(dict(experiment=name,lower_pp=lo,median_pp=mid,upper_pp=hi,
                    estimate_pp=100*(np.sqrt(b.sse.sum()/b.weight.sum())-np.sqrt(a.sse.sum()/a.weight.sum()))))
        sheets["ablation_paired_intervals"]=pd.DataFrame(ab)
        if ab:
            d=pd.DataFrame(ab).sort_values("estimate_pp");fig,a=plt.subplots(figsize=(8,4.8),layout="constrained")
            a.errorbar(d.median_pp,np.arange(len(d)),xerr=[d.median_pp-d.lower_pp,d.upper_pp-d.median_pp],fmt="o",color="#087d82",capsize=3)
            a.axvline(0,color=".5");a.set_yticks(range(len(d)),d.experiment.str.replace("ablation_","",regex=False));a.set_xlabel("Ablated minus full V3 RMSE (pp)");a.set_title("Retrained regional ablations | held test winters")
            savefig(fig,figdir/"Fig_Regional_ablation")
        fig,axs=plt.subplots(1,3,figsize=(14,4.7),layout="constrained")
        for a,k,index in zip(axs,["spatiotemporal_test","withheld_sensor_scores","synthetic_gap_scores"],["province","experiment","gap_days"]):
            p=sheets[k]
            if k=="withheld_sensor_scores":p=p[p.split=="test"];p=score_table(p,[index,"method"])
            if len(p):
                v=p.pivot(index=index,columns="method",values="RMSE_pp");v.plot(kind="bar",ax=a,width=.8,legend=False)
            a.set_title(k.replace("_"," ").title());a.set_ylabel("RMSE (pp)");a.tick_params(axis="x",rotation=25);a.grid(axis="y",alpha=.2)
        axs[0].legend(fontsize=8,frameon=False);savefig(fig,figdir/"Fig_Blocked_validation")
    if not density.empty:
        sheets["seasonal_density_dynamics"]=density
        d=density[(density.density_epoch=="year_appropriate")&~((density.lower==0)&(density.upper==1))].copy()
        vars=["snow_days","onset_day","disappearance_day","accumulation_mm","melt_mm","correction_mm"]
        contrasts=[]
        for (c,y),g in d.groupby(["city","winter"]):
            lo=g[g.lower==0];hi=g[g.lower==.6]
            if len(lo) and len(hi):
                contrasts.append(dict(city=c,winter=y,split=split(y),high_area_km2=hi.area_km2.iloc[0],**{k:hi[k].iloc[0]-lo[k].iloc[0] for k in vars}))
        con=pd.DataFrame(contrasts);sheets["density_high_minus_low"]=con
        sens=[]
        for (c,y,epoch),g in density.groupby(["city","winter","density_epoch"]):
            bins=g[~((g.lower==0)&(g.upper==1))]
            lo=bins[bins.lower==0];hi=bins[bins.lower==.6]
            if len(lo) and len(hi):
                for threshold,k in [(.4,"snow_days_04"),(.5,"snow_days"),(.6,"snow_days_06")]:
                    sens.append(dict(city=c,winter=y,epoch=epoch,threshold=threshold,high_area_km2=hi.area_km2.iloc[0],high_minus_low_days=hi[k].iloc[0]-lo[k].iloc[0]))
        sheets["density_epoch_threshold_sensitivity"]=pd.DataFrame(sens)
        if len(con):
            fig,a=plt.subplots(figsize=(11,4.7),layout="constrained")
            v=con.pivot(index="city",columns="winter",values="snow_days").reindex(index=CITIES,columns=YEARS)
            for _,r in v.iterrows():a.plot(YEARS,r,c="#b6c1c5",lw=.8,marker=".")
            a.plot(YEARS,v.mean(),c="#087d82",lw=2.2,marker="o",label="Equal-city mean")
            a.axhline(0,color=".5");a.set_xticks(YEARS,[ylab(y) for y in YEARS]);a.set_ylabel("High minus low density (snow days)")
            a.set_title("Winter-to-winter density contrasts");a.legend(frameon=False);a.grid(alpha=.2)
            savefig(fig,figdir/"Fig_Density_all_winters")
        grad=[];rng=np.random.default_rng(42)
        for k in vars:
            for label,z in [("all",con),("high_area_ge_1",con[con.high_area_km2>=1]),("exclude_Dalian_Anshan",con[~con.city.isin(["Dalian","Anshan"])])]:
                a=z.groupby("city")[k].mean().dropna().to_numpy()
                if len(a):
                    v=a[rng.integers(0,len(a),(2000,len(a)))].mean(1);lo,hi=np.percentile(v,[2.5,97.5])
                    grad.append(dict(metric=k,scope=label,n_cities=len(a),n_city_winters=z[k].count(),mean_equal_city=a.mean(),lower_city_boot=lo,upper_city_boot=hi))
        sheets["density_cluster_intervals"]=pd.DataFrame(grad)
        fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")
        for a,k in zip(axs.flat,vars):
            v=d.groupby(["city","lower"])[k].mean().unstack().reindex(columns=[0,.1,.3,.6])
            for _,r in v.iterrows():a.plot(range(4),r,c="#aebbc4",lw=.8,marker=".")
            a.plot(range(4),v.mean(),c="#087d82",lw=2,marker="o")
            a.set_xticks(range(4),["<10%","10–<30%","30–<60%","≥60%"]);a.set_ylabel(k.replace("_"," "));a.grid(alpha=.2)
        fig.suptitle("Urban-density gradients across eight winters | city-equal mean");savefig(fig,figdir/"Fig_Urban_gradients")
        rio=require_rio()
        for name,cmap,nmax in [("snow_days","Blues",213),("mean_analysis_score","viridis",1),("disappearance_day","viridis",213)]:
            fig,axs=plt.subplots(len(CITIES),len(YEARS),figsize=(16,22),layout="constrained");im=None
            for i,c in enumerate(CITIES):
                for j,y in enumerate(YEARS):
                    a=axs[i,j];p=regional_root(c,y)/"season.tif"
                    if p.exists():
                        with rio.open(p) as ds:im=a.imshow(read(ds,ds.descriptions.index(name)+1),cmap=cmap,vmin=0,vmax=nmax,interpolation="nearest")
                    else:a.text(.5,.5,"Not run",ha="center",transform=a.transAxes,fontsize=7)
                    a.set_xticks([]);a.set_yticks([])
                    if i==0:a.set_title(ylab(y),fontsize=8)
                    if j==0:a.set_ylabel(c,fontsize=9)
            if im is not None:fig.colorbar(im,ax=axs,shrink=.4,label=name.replace("_"," "))
            savefig(fig,figdir/f"Map_96_{name}")
    if not native.empty:
        from scipy.stats import spearmanr
        rows=[]
        for (c,y,s),q in native.groupby(["city","winter","sensor"]):
            rho=spearmanr(q.score,q.NDSI).statistic if q.score.nunique()>1 and q.NDSI.nunique()>1 else np.nan
            rows.append(dict(city=c,winter=y,sensor=s,n_native_footprint_days=len(q),spearman_rho=rho))
        sheets["native_withheld_MODIS_association"]=pd.DataFrame(rows)
    if not daily.empty:
        sheets["daily_all_cities"]=daily
        for c in CITIES:overview(c,daily,figdir)
    vv=[]
    for c in CITIES:
        for y in YEARS:
            p=v2_folder(c,y)
            if p is not None and (p/"terms.csv").exists():vv.append(pd.read_csv(p/"terms.csv").assign(split=split(y),province=province(c)))
    if vv:sheets["frozen_V2_all_year_scores"]=score_table(pd.concat(vv),["city","winter","split","method"])
    for f in (OUT/"reference").glob("*.csv"):
        if f.name!="station_pairs.csv":sheets["reference_"+f.stem]=pd.read_csv(f)
    for name,q in sheets.items():csv(q,tables/(name+".csv"))
    try:
        with pd.ExcelWriter(tables/"UrbanSnow_Regional_Tables.xlsx",engine="openpyxl") as wr:
            used=set()
            for k,q in sheets.items():
                name=k[:31];i=1
                while name in used:i+=1;name=k[:27]+str(i)
                used.add(name);q.to_excel(wr,sheet_name=name,index=False)
                ws=wr.sheets[name];ws.freeze_panes="A2";ws.auto_filter.ref=ws.dimensions
    except ImportError:pass
    result=dict(expected_city_winters=len(CITIES)*len(YEARS),completed_V3=int(support.complete.sum()),completed_frozen_V2=int(support.frozen_V2.sum()),
                full_grid_terms=len(tr),sample_validation_terms=len(sample),spatial_design="province-held-out (three folds)",periods={"train":TRAIN,"validation":VALID,"test":TEST},
                reference_independence="provisional unless separately confirmed",fine_resolution="not run; no new 30 m validation",data_limitation="retrospective optical proxy and static maps; prior test results already inspected")
    jwrite(result,OUT/"regional_status.json")
    print(json.dumps(result,indent=2),flush=True)

def report():
    p=OUT/"UrbanSnow_Regional_report.zip";temp=p.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as z:
        for sub in ("tables","figures","audit","reference"):
            for f in (OUT/sub).glob("*"):
                if f.is_file() and f.suffix in (".csv",".xlsx",".png",".json"):z.write(f,f.relative_to(OUT))
        for f in (OUT/"regional_status.json",OUT/"model_experiments.json",OUT/"regional_protocol.json",OUT/"last_failure.txt"):
            if f.is_file():z.write(f,f.name)
        for f in (OUT/"models").glob("*/*.csv"):z.write(f,f.relative_to(OUT))
        for f in (OUT/"models").glob("*/protocol.json"):z.write(f,f.relative_to(OUT))
    temp.replace(p);print("Upload this report:",p,flush=True)

def main():
    if not RAW.is_dir():raise FileNotFoundError(f"Original raw data directory unavailable: {RAW}")
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(schema=SCHEMA,years=YEARS,train=TRAIN,validation=VALID,test=TEST,provinces=PROVINCES,models=spec(),sample_n=SAMPLE_N,train_per_day=TRAIN_PER_DAY,phys_trials=PHYS_TRIALS,raw=str(RAW),daily=SAVE_DAILY)
    protocol=json.loads(json.dumps(protocol));lock=OUT/"regional_protocol.json"
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError("Protocol changed. Use a new OUT folder instead of mixing runs.")
    jwrite(protocol,lock)
    try:
        if RUN_PREPROCESS:preprocess()
        if RUN_TRAIN:train_all()
        if RUN_FROZEN_V2:frozen_v2_all()
        if RUN_RECONSTRUCT:reconstruct_all()
        if RUN_VALIDATION:validate_all()
        if RUN_RECONSTRUCT and SAVE_DAILY:station_eval()
        if RUN_FIGURES:summarize()
    except Exception:
        (OUT/"last_failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        report()
    return OUT

if __name__=="__main__":main()
