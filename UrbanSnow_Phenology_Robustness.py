from pathlib import Path
import json, zipfile, hashlib, platform, traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
HOME=Path.cwd()
BASE=HOME/"UrbanSnow_Regional_2017_2025"
REPAIR=HOME/"UrbanSnow_Regional_2024_QC"
V4=HOME/"UrbanSnow_Novel_V4_Full"
OUT=HOME/"UrbanSnow_Phenology_Robustness"
EXTRA=HOME/"UrbanSnow_Environmental_Controls"
USE_REPAIRED_2024=True
REQUIRE_FABDEM=False
BLOCK_M=2000
DENSITY_EPOCH="year_appropriate"
CAP_PER_BLOCK_BIN=25
MIN_GROUP=20
SEED=20261220
CITIES=("Harbin","Qiqihar","Daqing","Jiamusi","Mudanjiang","Changchun","Jilin","Siping","Shenyang","Fushun","Anshan","Dalian")
YEARS=tuple(range(2017,2025))
KNOTS=np.array([.1,.3,.6])
GRID=np.arange(.05,.701,.05)
REF=.1
N_BOOT=999
COMBOS=((.5,3),(.4,3),(.6,3),(.5,5),(.5,7))
CONTROL_NAMES=["elevation_100m","slope_10deg","NDVI","tree_frac","crop_frac","water_frac","northness","eastness","distance_water_km","land_fraction"]
WEATHER_NAMES=["snowfall_10mm","air_C_10","SW_MJ_10","PDD_10","RH_100","wind_10"]
def dates(y):return pd.date_range(f"{y}-10-01",f"{y+1}-04-30")

def root(y):return REPAIR if USE_REPAIRED_2024 and y==2024 else BASE

def save(d,p):p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(d).to_csv(p,index=False,encoding="utf-8-sig")

def spline(b):
    b=np.asarray(b,float).reshape(-1);return np.column_stack([b,*[np.maximum(0,b-k) for k in KNOTS]])

def weighted_center(a,w,g):
    n=int(g.max())+1;den=np.bincount(g,weights=w,minlength=n)
    return a-np.column_stack([np.bincount(g,weights=w*a[:,k],minlength=n)[g]/den[g] for k in range(a.shape[1])])

def support(b,w,g):
    ref=np.bincount(g,weights=(np.abs(b-REF)<=.050001).astype(float),minlength=g.max()+1)
    return np.array([np.sum((ref>=5)&(np.bincount(g,weights=(np.abs(b-v)<=.050001).astype(float),minlength=len(ref))>=5)) for v in GRID])

def terms(b,z,x,w,g):
    b,z,w=np.asarray(b,float),np.asarray(z,float),np.asarray(w,float);x=np.asarray(x,float)
    ok=np.isfinite(b)&np.isfinite(z)&np.isfinite(w)&(w>0)&np.isfinite(x).all(axis=1)&(b>=0)&(b<=1)
    if ok.sum()<MIN_GROUP:return None
    b,z,x,w,g=b[ok],z[ok],x[ok],w[ok],g[ok]
    _,g=np.unique(g,return_inverse=True)
    counts=np.bincount(g); mins=np.full(len(counts),np.inf);maxs=np.full(len(counts),-np.inf)
    np.minimum.at(mins,g,b);np.maximum.at(maxs,g,b)
    ok=(counts[g]>=MIN_GROUP)&((maxs-mins)[g]>=.10)
    if ok.sum()<MIN_GROUP:return None
    b,z,x,w,g=b[ok],z[ok],x[ok],w[ok],g[ok]
    _,g=np.unique(g,return_inverse=True)
    A=np.column_stack([spline(b),x,z]);A=weighted_center(A,w,g)
    X,Y=A[:,:-1],A[:,-1];ww=w/w.sum()
    return dict(G=(X.T*ww)@X,h=(X.T*ww)@Y,yy=np.dot(ww,Y*Y),n=len(b),blocks=len(np.unique(g)),support=support(b,w,g))

def merge_terms(seq):
    if not seq:return None
    return dict(G=np.mean([t["G"] for t in seq],axis=0),h=np.mean([t["h"] for t in seq],axis=0),yy=np.mean([t["yy"] for t in seq]),
                n=sum(t["n"] for t in seq),blocks=sum(t["blocks"] for t in seq),
                support=np.sum([t["support"]>0 for t in seq],axis=0),groups=len(seq))

def fit(G,h):
    return np.linalg.pinv(G,rcond=1e-10)@h

def contrast_estimable(G,L):
    return np.linalg.norm(L-G@np.linalg.pinv(G,rcond=1e-10)@L)<1e-6

def read_band(ds,name,ids):
    j=ds.descriptions.index(name)+1
    x=ds.read(j,masked=True).astype(float).filled(np.nan).ravel()[ids]
    return x*ds.scales[j-1]+ds.offsets[j-1]

def warp_extra(path,ds):
    import rasterio as rio
    from rasterio.warp import reproject,Resampling
    a=np.full(ds.shape,np.nan,"float32")
    with rio.open(path) as src:
        v=src.read(1,masked=True).astype("float32").filled(np.nan)*src.scales[0]+src.offsets[0]
        reproject(v,a,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,dst_transform=ds.transform,dst_crs=ds.crs,dst_nodata=np.nan,resampling=Resampling.average)
    return a

def static_controls(st,ids,ds,c):
    f=EXTRA/c/f"{c}_FABDEM_30m.tif"
    if ALL_FABDEM:dem=warp_extra(f,ds);terrain="FABDEM"
    elif REQUIRE_FABDEM:raise FileNotFoundError(f)
    else:
        dem=warp_extra(HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_Copernicus_DSM_30m.tif",ds);terrain="Copernicus DSM (provisional)"
    gy,gx=np.gradient(dem,ds.res[1],ds.res[0]); sl=np.degrees(np.arctan(np.hypot(gx,gy)))
    aspect=np.arctan2(-gx,gy);flat=sl<.1
    north=np.where(flat,0,np.cos(aspect));east=np.where(flat,0,np.sin(aspect))
    from scipy.ndimage import distance_transform_edt
    waterfile=HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_WorldCover_2020.tif"
    if not waterfile.exists():raise FileNotFoundError(waterfile)
    import rasterio as rio
    from rasterio.warp import reproject,Resampling
    frac=np.full(ds.shape,np.nan,"float32")
    with rio.open(waterfile) as src:
        z=src.read(1,masked=True).astype("float32").filled(np.nan)
        reproject(np.where(np.isfinite(z),(z==80).astype("float32"),np.nan),frac,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,dst_transform=ds.transform,dst_crs=ds.crs,dst_nodata=np.nan,resampling=Resampling.average)
    water=np.isfinite(frac)&(frac>=.1)
    dist=distance_transform_edt(~water,sampling=(ds.res[1],ds.res[0]))/1000 if water.any() else np.full(ds.shape,24.)
    X=np.column_stack([dem.ravel()[ids]/100,sl.ravel()[ids]/10,st[:,17],st[:,20],st[:,23],st[:,27],north.ravel()[ids],east.ravel()[ids],np.minimum(24,dist.ravel()[ids]),st[:,0]])
    return X,terrain

def sample_indices(b,blocks,area,c,y):
    rng=np.random.default_rng(SEED+int(hashlib.sha256(f"{c}/{y}".encode()).hexdigest()[:8],16))
    bins=np.minimum(9,np.floor(np.clip(b,0,1)*10).astype(int))
    group=blocks*10+bins; order=np.argsort(group,kind="stable")
    parts=np.split(order,np.flatnonzero(np.diff(group[order]))+1)
    idx=[];w=[]
    for p in parts:
        n=min(len(p),CAP_PER_BLOCK_BIN);j=rng.choice(p,n,replace=False)
        idx.extend(j);w.extend(area[j]*len(p)/n)
    return np.array(idx,int),np.array(w,float)

def weather(z):
    return np.column_stack([z[:,1]/10,z[:,0]/10,z[:,2]/10,z[:,3]/10,z[:,5]/100,z[:,6]/10])

def aggregate(parts):
    rows=[];sens=[]; rng=np.random.default_rng(SEED)
    for outcome in sorted(set(k for d in parts.values() for k in d)):
        name,stage=outcome.split("|")
        bycity={}
        for (c,y),d in parts.items():
            if outcome in d:bycity.setdefault(c,[]).append((y,d[outcome]))
        cs=sorted(bycity);n=len(cs)
        if n<3:continue
        grams=np.array([np.mean([t["G"] for y,t in bycity[c]],0) for c in cs])
        hh=np.array([np.mean([t["h"] for y,t in bycity[c]],0) for c in cs])
        G=grams.mean(0);h=hh.mean(0);beta=fit(G,h)
        draws=rng.integers(n,size=(N_BOOT,n));bb=np.array([fit(grams[j].mean(0),hh[j].mean(0)) for j in draws])
        L0=np.pad(spline(GRID)-spline([REF]),((0,0),(0,len(beta)-4)))
        min_support=5 if "clear_fraction" in name else (2 if "event" in name or name.startswith("selected_restricted_disappearance") else 1)
        citysup=np.array([np.any([t["support"]>=min_support for y,t in bycity[c]],axis=0) for c in cs]).sum(0)
        wintersup=np.sum([t["support"]>=min_support for c in cs for y,t in bycity[c]],axis=0)
        for k,(b,L) in enumerate(zip(GRID,L0)):
            est=contrast_estimable(G,L);okay=est and citysup[k]>=6 and wintersup[k]>=12
            ci=np.quantile(bb@L,[.025,.975]) if okay else [np.nan,np.nan]
            rows.append(dict(outcome=name,stage=stage,density=b,reference=REF,cities=n,citywinters=sum(len(v) for v in bycity.values()),support_cities=int(citysup[k]),support_citywinters=int(wintersup[k]),supported=okay,estimate=float(L@beta) if okay else np.nan,lower95=ci[0],upper95=ci[1],rank=int(np.linalg.matrix_rank(G)),parameters=len(beta)))
            if np.isclose(b,.6) and okay:
                for k2,c in enumerate(cs):
                    ix=np.arange(n)!=k2
                    sens.append(dict(outcome=name,stage=stage,omitted_city=c,contrast_60_minus_10=float(L@fit(grams[ix].mean(0),hh[ix].mean(0)))))
        lin=np.r_[0,np.arange(4,len(beta))];bl=fit(G[np.ix_(lin,lin)],h[lin]);nonlinear=float(bl@G[np.ix_(lin,lin)]@bl-2*bl@h[lin]-(beta@G@beta-2*beta@h))
        sens.append(dict(outcome=name,stage=stage,omitted_city="none",nonlinear_loss_reduction=nonlinear))
    return pd.DataFrame(rows),pd.DataFrame(sens)

def phenology(a,th,run):
    a=np.asarray(a);T,n=a.shape
    valid=np.isfinite(a).all(0)&((a>=0)&(a<=1)).all(0)
    pos=(a>=th)&np.isfinite(a)
    k=np.zeros(n,int);last=np.full(n,-1,int);stable=last.copy();onset=np.full(n,np.nan);episodes=np.zeros(n,int)
    for t in range(T):
        k=np.where(pos[t],k+1,0);new=k==run
        episodes+=new;onset[np.isnan(onset)&new&valid]=t-run+1
        last=np.where(pos[t],t,last);stable=np.where(k>=run,t,stable)
    has=np.isfinite(onset)&valid
    cfinal=has&((T-1-last)<run);csus=has&((T-1-stable)<run)
    term_short=has&pos[-1]&(k<run)
    final=np.where(has&~cfinal,last+1,np.nan)
    sustained=np.where(has&~csus,stable+1,np.nan)
    t=np.arange(T)[:,None]
    after=(pos&(t>stable[None,:])).sum(0)
    transient=np.where(has,after,np.nan)
    return dict(valid=valid,onset=onset,no_sustained=valid&~has,final_positive=final,last_sustained=sustained,
                right_final=cfinal,right_sustained=csus,terminal_short=term_short,snow_days=np.where(valid,pos.sum(0),np.nan),
                transient_days=transient,episodes=np.where(has,episodes,np.nan))
def selftest():
    a=np.zeros((20,4));a[2:7,0]=.8;a[13,0]=.8;a[17:20,1]=.9;a[5,2]=.8;a[0:4,3]=.8;a[-1,3]=.9
    p=phenology(a,.5,3)
    assert p["final_positive"][0]==14 and p["last_sustained"][0]==7 and p["transient_days"][0]==1
    assert np.isnan(p["final_positive"][1]) and p["right_final"][1] and np.isnan(p["last_sustained"][1])
    assert p["no_sustained"][2] and p["terminal_short"][3] and p["last_sustained"][3]==4
    rng=np.random.default_rng(42); b=np.tile(np.linspace(.05,.75,100),6); g=np.repeat(np.arange(6),100)
    x=rng.normal(size=(len(b),3)); z=-2*b+.5*x[:,0]+rng.normal(0,.01,len(b))
    p=terms(b,z,x,np.ones(len(b)),g); beta=fit(p["G"],p["h"])
    L=np.pad((spline([.6])-spline([.1])).ravel(),(0,x.shape[1]))
    assert np.abs(L@beta+1)<.05 and contrast_estimable(p["G"],L)
    print("PASS phenology episode, censoring, transient-day and fixed-effect contrast checks.",flush=True)
def as_weighted_mean(v,w):
    ok=np.isfinite(v)&np.isfinite(w)&(w>0)
    return float(np.average(v[ok],weights=w[ok])) if ok.any() else np.nan
def share(mask,w):
    return float(w[mask].sum()/w.sum()) if w.sum()>0 else np.nan
def paths(c,y):
    cd=root(y)/"cache"/c/str(y);v3=root(y)/"regional_100m"/c/str(y);v4=V4/"regional_100m"/c/str(y)
    return cd,v3,v4
def inputs(c,y):
    cd,a,b=paths(c,y)
    p=[cd/"DONE.json",cd/"static.npz",a/"DONE.json",b/"DONE.json"]+[d/(k+".tif") for d in (a,b) for k in ("prior","analysis","season")]
    p += [cd/(m+".npz") for m in dates(y).strftime("%Y%m").unique()]
    p += [HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_WorldCover_2020.tif",
          EXTRA/c/f"{c}_FABDEM_30m.tif" if ALL_FABDEM else HOME/"GoogleDriveDownload"/f"Rooftop_Snow_NE_{c}"/f"{c}_Copernicus_DSM_30m.tif"]
    return [[str(x),x.stat().st_size,x.stat().st_mtime_ns] for x in p]

def run_city(c,y):
    import rasterio as rio
    from contextlib import ExitStack
    cd,p3,p4=paths(c,y);dt=dates(y);D=len(dt)
    with np.load(cd/"static.npz",allow_pickle=False) as t:st=t["static"].astype(float);ids=t["ids"];area=t["area"].astype(float)
    if st.shape!=(len(ids),68) or len(area)!=len(ids):raise ValueError("Incomplete static cache")
    b=st[:,1] if DENSITY_EPOCH=="year_appropriate" else st[:,2]
    if not np.isfinite(b).all() or np.any((b<0)|(b>1)) or not np.isfinite(area).all() or np.any(area<=0):raise ValueError("Invalid built fraction/area")
    with ExitStack() as stack:
        ras={}
        for m,p in [("V3",p3),("V4",p4)]:
            for k in ("prior","analysis"):ras[m,k]=stack.enter_context(rio.open(p/(k+".tif")))
        ref=ras["V4","analysis"]
        if ref.crs is None or not ref.crs.is_projected or not np.allclose(ref.res,[100,100]):raise ValueError("Expected 100 m projected grid")
        for (m,k),ds in ras.items():
            if ds.shape!=ref.shape or ds.crs!=ref.crs or ds.transform!=ref.transform or list(ds.descriptions)!=[d.strftime("%Y%m%d")+"_"+k for d in dt]:raise ValueError("Grid/date alignment error")
        X,terrain=static_controls(st,ids,ref,c)
        rr,cc=np.unravel_index(ids,ref.shape)
        block=(rr//int(BLOCK_M/100))*(ref.width//int(BLOCK_M/100)+1)+cc//int(BLOCK_M/100)
        idx,w=sample_indices(b,block,area,c,y);bs=b[idx];g=block[idx];xs=X[idx];n=len(idx)
        a={k:np.empty((D,n),"float32") for k in ras};met=np.empty((D,n,11),"float32");i=0
        for month in dt.strftime("%Y%m").unique():
            with np.load(cd/(month+".npz"),allow_pickle=False) as q:
                z=q["met"]
                if z.shape[1:]!=(len(ids),11):raise ValueError("Cache shape mismatch")
                for m in z:
                    met[i]=m[idx]
                    for (mod,k),ds in ras.items():a[mod,k][i]=read_band(ds,dt[i].strftime("%Y%m%d")+"_"+k,ids[idx])
                    i+=1
        if i!=D:raise ValueError("Incomplete daily cache")
        wx=weather(np.column_stack([np.mean(met[:,:,0],0),np.sum(met[:,:,1],0),np.mean(met[:,:,2],0),np.sum(met[:,:,3],0),
                                    np.mean(met[:,:,4],0),np.mean(met[:,:,5],0),np.mean(met[:,:,6],0)]))
        cov=np.column_stack([xs,wx]);complete=np.isfinite(cov).all(1)
        w0=np.where(complete,w,0)
        out={};summary=[]
        def add(name,z,weights,stage="weather_conditional"):
            xx=cov if stage=="weather_conditional" else xs
            t=terms(bs,z,xx,np.where(complete,weights,0),g)
            if t is not None:out[f"{name}|{stage}"]=merge_terms([t])
        for kind in ("analysis","prior"):
            for th,run in COMBOS:
                tag=f"{kind}_th{th:.1f}_run{run}"
                p={m:phenology(a[m,kind],th,run) for m in ("V3","V4")}
                joint=complete.copy()
                for m in p:
                    for k in ("final_positive","last_sustained"):joint &= np.isfinite(p[m][k])
                wp=np.where(joint,w,0)
                for m in p:
                    z=p[m]
                    summary.append(dict(city=c,winter=y,terrain=terrain,trajectory=kind,threshold=th,run=run,method=m,sample_n=n,
                      valid_fraction=share(z["valid"],w),no_sustained_fraction=share(z["no_sustained"],w),censored_final_fraction=share(z["right_final"],w),
                      censored_sustained_fraction=share(z["right_sustained"],w),terminal_short_fraction=share(z["terminal_short"],w),
                      paired_valid_fraction=share(joint,w),mean_final_paired=as_weighted_mean(z["final_positive"],wp),
                      mean_sustained_paired=as_weighted_mean(z["last_sustained"],wp),
                      mean_definition_difference_paired=as_weighted_mean(z["final_positive"]-z["last_sustained"],wp),
                      mean_transient_days=as_weighted_mean(z["transient_days"],w)))
                    for d in ("final_positive","last_sustained"):
                        add(f"paired_{m}_{d}_{tag}",z[d],wp)
                        if m=="V4":
                            add(f"own_V4_{d}_{tag}",z[d],w)
                            if (th,run)==(.5,3):add(f"own_V4_{d}_{tag}",z[d],w,"terrain_vegetation")
                    if (th,run)==(.5,3):
                        add(f"all_{m}_censored_final_pp_{tag}",np.where(z["valid"],100*z["right_final"],np.nan),w)
                        add(f"all_{m}_censored_sustained_pp_{tag}",np.where(z["valid"],100*z["right_sustained"],np.nan),w)
                        add(f"all_{m}_no_sustained_pp_{tag}",np.where(z["valid"],100*z["no_sustained"],np.nan),w)
                for d in ("final_positive","last_sustained"):
                    add(f"paired_V4_minus_V3_{d}_{tag}",p["V4"][d]-p["V3"][d],wp)
                add(f"paired_V4_final_minus_sustained_{tag}",p["V4"]["final_positive"]-p["V4"]["last_sustained"],wp)
                if (th,run)==(.5,3):
                    add(f"own_V4_transient_days_{tag}",p["V4"]["transient_days"],w)
                    valid_terminal=~p["V4"]["terminal_short"]
                    add(f"own_V4_last_sustained_no_terminal_short_{tag}",p["V4"]["last_sustained"],np.where(valid_terminal,w,0))
        return out,summary

def figures(q,summary):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for a,kind in zip(ax,("analysis","prior")):
        for name,label,color,ls in [(f"paired_V4_final_positive_{kind}_th0.5_run3","V4 final positive","#397D9B","-"),
                                     (f"paired_V4_last_sustained_{kind}_th0.5_run3","V4 last sustained","#16867A","-"),
                                     (f"paired_V3_final_positive_{kind}_th0.5_run3","V3 final positive","#D9A653","--"),
                                     (f"paired_V3_last_sustained_{kind}_th0.5_run3","V3 last sustained","#8B7EA8","--")]:
            z=q[(q.outcome==name)&(q.stage=="weather_conditional")].sort_values("density")
            a.plot(z.density*100,z.estimate,color=color,ls=ls,label=label)
            a.fill_between(z.density.to_numpy()*100,z.lower95.to_numpy(float),z.upper95.to_numpy(float),color=color,alpha=.12)
        a.axhline(0,color=".4",lw=.8);a.set(xlabel="Built surface (%)",ylabel="Timing contrast vs 10% (days)",title=kind.capitalize()+" (common support)")
    ax[0].legend(frameon=False,fontsize=8)
    for ext in ("pdf","png"):fig.savefig(OUT/f"Fig1_paired_density_curves.{ext}",dpi=400,bbox_inches="tight")
    plt.close(fig)
    z=q[(q.stage=="weather_conditional")&np.isclose(q.density,.6)].set_index("outcome")
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout="constrained",sharey=True)
    for ax,kind in zip(axes,("analysis","prior")):
        for i,(th,run) in enumerate(COMBOS):
            for d,off,col,label in [("final_positive",-.14,"#397D9B","Final positive"),("last_sustained",.14,"#16867A","Last sustained")]:
                k=f"own_V4_{d}_{kind}_th{th:.1f}_run{run}"
                if k not in z.index:continue
                r=z.loc[k]
                if not bool(r.supported):continue
                ax.plot([r.lower95,r.upper95],[i+off,i+off],color=col,lw=1.6);ax.scatter(r.estimate,i+off,color=col,s=20,label=label if i==0 else None)
        ax.axvline(0,color=".4",ls=":");ax.set_yticks(range(len(COMBOS)),[f"Threshold {th:.1f}, {r} days" for th,r in COMBOS])
        ax.set(xlabel="60% vs 10% contrast (days)",title=kind.capitalize()+" (V4 own support)")
    axes[0].invert_yaxis();axes[0].legend(frameon=False,fontsize=8)
    for ext in ("pdf","png"):fig.savefig(OUT/f"Fig2_phenology_sensitivity.{ext}",dpi=400,bbox_inches="tight")
    plt.close(fig)
    s=summary[(summary.trajectory=="analysis")&(summary.threshold==.5)&(summary.run==3)]
    p=s.pivot(index=["city","winter"],columns="method",values=["mean_final_paired","mean_sustained_paired","paired_valid_fraction"])
    maps=[(p["mean_final_paired"]["V4"]-p["mean_final_paired"]["V3"],"Final positive, V4−V3 (days)"),
          (p["mean_sustained_paired"]["V4"]-p["mean_sustained_paired"]["V3"],"Last sustained, V4−V3 (days)"),
          (100*p["paired_valid_fraction"]["V4"],"Common support (%)")]
    fig,axes=plt.subplots(1,3,figsize=(12,5.1),layout="constrained",sharey=True)
    for i,(ax,(v,title)) in enumerate(zip(axes,maps)):
        x=v.unstack("winter").reindex(index=CITIES,columns=YEARS);vlim=max(1,float(np.nanmax(np.abs(x.to_numpy())))) if np.isfinite(x.to_numpy()).any() else 1
        im=ax.imshow(x,aspect="auto",cmap="RdBu_r" if i<2 else "viridis",vmin=-vlim if i<2 else 0,vmax=vlim if i<2 else 100)
        ax.set_xticks(range(len(YEARS)),YEARS,rotation=35);ax.set_yticks(range(len(CITIES)),CITIES);ax.set_title(title,fontsize=9);fig.colorbar(im,ax=ax,shrink=.75)
    for ext in ("pdf","png"):fig.savefig(OUT/f"Fig3_city_winter_disagreement.{ext}",dpi=400,bbox_inches="tight")
    plt.close(fig)

def archive():
    p=OUT.parent/(OUT.name+"_Report.zip")
    with zipfile.ZipFile(p,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if f.is_file():z.write(f,f.name)
    print("Saved:",p,flush=True)
def run():
    global ALL_FABDEM
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        (OUT/"status.json").unlink(missing_ok=True)
        selftest()
        import rasterio, scipy
        ALL_FABDEM=all((EXTRA/c/f"{c}_FABDEM_30m.tif").exists() for c in CITIES)
        if REQUIRE_FABDEM and not ALL_FABDEM:raise RuntimeError("FABDEM missing")
        if not (REPAIR/"repair_protocol.json").is_file():raise RuntimeError("2024 repaired cohort required")
        protocol=dict(schema="phenology_robustness_v1",years=YEARS,cities=CITIES,combos=COMBOS,block_m=BLOCK_M,cap=CAP_PER_BLOCK_BIN,seed=SEED,
                      terrain="FABDEM" if ALL_FABDEM else "Copernicus DSM (provisional)",controls=CONTROL_NAMES,weather=WEATHER_NAMES,
                      density_epoch=DENSITY_EPOCH,bootstrap=N_BOOT,knots=KNOTS.tolist(),grid=GRID.tolist(),reference=REF,min_group=MIN_GROUP,
                      repaired_2024=USE_REPAIRED_2024,software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,rasterio=rasterio.__version__,scipy=scipy.__version__),
                      paired="both models and both definitions on common valid complete-case cells within each combination",
                      interpretation="Descriptive associations, clustered by city. Last sustained is a reconstructed episode endpoint, not independently observed permanent seasonal disappearance.")
        protocol=json.loads(json.dumps(protocol));lock=OUT/"protocol.json"
        if lock.exists() and json.loads(lock.read_text())!=protocol:raise RuntimeError("Protocol changed; select fresh OUT")
        lock.write_text(json.dumps(protocol,indent=2),encoding="utf-8")
        missing=[]
        for c in CITIES:
            for y in YEARS:
                try:inputs(c,y)
                except Exception as e:missing.append(dict(city=c,winter=y,error=str(e)))
        if missing:
            save(missing,OUT/"missing_inputs.csv")
            raise FileNotFoundError(f"Missing inputs for {len(missing)} city-winters; see missing_inputs.csv")
        (OUT/"missing_inputs.csv").unlink(missing_ok=True)
        parts={};summary=[];status=[]
        for c in CITIES:
            for y in YEARS:
                print(c,y,flush=True);folder=OUT/"parts"/c/str(y);folder.mkdir(parents=True,exist_ok=True);p=folder/"results.json"
                try:
                    sig=inputs(c,y)
                    if p.exists():
                        rec=json.loads(p.read_text())
                        if rec["signature"]!=sig:raise ValueError("Input changed; choose fresh OUT")
                        res={k:{**t,"G":np.array(t["G"]),"h":np.array(t["h"]),"support":np.array(t["support"])} for k,t in rec["terms"].items()}
                        su=rec["summary"]
                    else:
                        res,su=run_city(c,y)
                        tmp=p.with_suffix(".partial");tmp.write_text(json.dumps(dict(signature=sig,terms=res,summary=su),default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v)));tmp.replace(p)
                    if not res:raise ValueError("No estimable local density contrasts")
                    parts[c,y]=res;summary+=su;status.append(dict(city=c,winter=y,status="complete",outcomes=len(res)))
                except Exception as e:
                    status.append(dict(city=c,winter=y,status="FAILED",error=str(e)));print(traceback.format_exc(),flush=True)
                save(status,OUT/"run_completeness.csv")
        su=pd.DataFrame(summary);save(su,OUT/"city_winter_phenology_support.csv")
        if len(parts)!=96:raise RuntimeError(f"Only {len(parts)}/96 completed; no pooled results issued")
        q,s=aggregate(parts)
        if q.empty:raise RuntimeError("No estimable curves")
        save(q,OUT/"nonlinear_curves.csv");save(s,OUT/"leave_one_city_out.csv");save(q[np.isclose(q.density,.6)],OUT/"contrast_60_minus_10.csv")
        subs=[]
        for scope,sub in [("2017_2023_exclude_repaired_winter",{k:v for k,v in parts.items() if k[1]<=2023}),("2023_2024_retrospective",{k:v for k,v in parts.items() if k[1]>=2023})]:
            qq,_=aggregate(sub)
            if not qq.empty:subs.append(qq.assign(scope=scope))
        if subs:save(pd.concat(subs,ignore_index=True),OUT/"winter_subset_sensitivity.csv")
        figures(q,su)
        (OUT/"status.json").write_text(json.dumps(dict(completed_city_winters=96,terrain=protocol["terrain"],maps_unchanged=True,selected_model="V4",
               definition_warning="Persistent-episode endpoint and final-positive endpoint are different estimands; no claim that either is a station-validated snow-free date."),indent=2),encoding="utf-8")
        (OUT/"pipeline_failure.txt").unlink(missing_ok=True)
    except Exception:
        (OUT/"pipeline_failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        archive();raise
    archive()
if __name__=="__main__":run()
