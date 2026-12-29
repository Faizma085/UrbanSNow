from pathlib import Path
import json, hashlib, zipfile, traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HOME=Path.cwd()
BASE=HOME/"UrbanSnow_Regional_2017_2025"
REPAIR=HOME/"UrbanSnow_Regional_2024_QC"
V4=HOME/"UrbanSnow_Novel_V4_Full"
V5=HOME/"UrbanSnow_V5_Continuation"
CANDIDATE=V5/"station_candidates"/"GHCN_candidate_review.csv"
REVIEWED=HOME/"UrbanSnow_Independent_Reference.csv"
OUT=HOME/"UrbanSnow_Station_Validation_2025"
CITIES=("Harbin","Qiqihar","Daqing","Jiamusi","Mudanjiang","Changchun","Jilin","Siping","Shenyang","Fushun","Anshan","Dalian")
YEARS=tuple(range(2017,2025))
THRESHOLDS=(.4,.5,.6)
GROUND_DEPTH_CM=1.0
BOOT_N=3000
METHODS=("V3","V4","V5","frozen_physics")
TRAJECTORIES=("prior","analysis")
FLAGS=("measured","qc_pass","independence_verified","time_alignment_confirmed")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42})

def dates(y): return pd.date_range(f"{y}-10-01",f"{y+1}-04-30")
def root(y): return REPAIR if y==2024 else BASE
def split(y): return "retrospective_test" if y>=2023 else "validation_2022" if y==2022 else "training_2017_2021"
def csv(df,name):
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(df).to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig")
def savefig(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in (".pdf",".png"): fig.savefig(OUT/(name+ext),dpi=400,bbox_inches="tight")
    plt.close(fig)
def hsh(p):
    t=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):t.update(b)
    return t.hexdigest()

def load_records(path,kind):
    d=pd.read_csv(path,keep_default_na=False,dtype={"reference_id":str,"sflag":str})
    required={"city","reference_id","date","latitude","longitude","reference_type","snow_depth_cm","source","provenance",*FLAGS}
    if not required<=set(d): raise ValueError(f"{path}: missing {required-set(d)}")
    d["date"]=pd.to_datetime(d.date,errors="coerce").dt.normalize()
    d["winter"]=d.date.dt.year-(d.date.dt.month<=4)
    for k in ("latitude","longitude","snow_depth_cm",*FLAGS):d[k]=pd.to_numeric(d[k],errors="coerce")
    valid=(d.city.isin(CITIES)&d.winter.isin(YEARS)&d.date.dt.month.isin([10,11,12,1,2,3,4])
           &d.latitude.between(-90,90)&d.longitude.between(-180,180)&np.isfinite(d.snow_depth_cm)
           &d.snow_depth_cm.ge(0)&d.reference_type.eq("station")&d.qc_pass.eq(1)
           &d.reference_id.str.strip().ne("")&d.source.str.strip().ne("")&d.provenance.str.strip().ne("")
           &~d.duplicated(["reference_id","date"],keep=False)
           &~d.source.str.contains("AMSR|SSMI|SSM/I|microwave|ERA5|reanalysis|satellite|MODIS",case=False,regex=True))
    for k in ("mflag","qflag"):
        if k in d: valid &= d[k].fillna("").astype(str).str.strip().eq("")
    if kind=="reviewed": valid &= d[list(FLAGS)].eq(1).all(axis=1)
    valid &= d.snow_depth_cm.eq(0)|d.snow_depth_cm.ge(GROUND_DEPTH_CM)
    d["eligible_for_scope"]=valid
    d["scope"]=kind
    if "sflag" not in d:d["sflag"]="unknown"
    csv(d[~valid],f"{kind}_rejected")
    d=d[valid].copy()
    d["truth"]=(d.snow_depth_cm>=GROUND_DEPTH_CM).astype(int)
    d["explicit_zero"]=d.snow_depth_cm.eq(0)
    d["split"]=d.winter.map(split)
    d["winter"]=d.winter.astype(int)
    return d

def interval(g):
    g=g.sort_values("date"); pos=g[g.truth==1]; neg=g[g.truth==0]
    out={"last_positive":pd.NaT,"first_negative_after":pd.NaT,"lo":pd.NaT,"hi":pd.NaT,
         "width_days":np.nan,"gap_days":np.nan,"positive_support20":0,"negative_support20":0,
         "end_observed":False,"simple14":False,"strict14":False,"strict_status":"no_positive"}
    if pos.empty:return out
    last=pos.date.max(); out["last_positive"]=last
    after=neg[neg.date>last]
    out["strict_status"]="no_observed_negative_after_last_positive"
    if after.empty:return out
    first=after.date.min(); gap=(first-last).days
    bp=int((pos.date>=last-pd.Timedelta(days=20)).sum())
    ap=int((after.date<=first+pd.Timedelta(days=20)).sum())
    season_end=dates(int(g.winter.iloc[0]))[-1]
    end=bool((g.date>=season_end-pd.Timedelta(days=6)).any())
    strict=bool(gap<=14 and bp>=3 and ap>=3 and end)
    out.update(last_positive=last,first_negative_after=first,lo=last+pd.Timedelta(days=1),hi=first,
               width_days=gap-1,gap_days=gap,positive_support20=bp,negative_support20=ap,
               end_observed=end,simple14=gap<=14,strict14=strict,strict_status="eligible" if strict else "insufficient_support")
    return out

def audit(d,kind):
    city=d.groupby("city").agg(records=("truth","size"),present=("truth","sum"),explicit_zero=("explicit_zero","sum"),winters=("winter","nunique")).reindex(CITIES,fill_value=0).reset_index()
    city["absent"]=city.records-city.present
    csv(city,kind+"_city_coverage")
    cy=d.groupby(["city","winter"]).agg(records=("truth","size"),present=("truth","sum"),explicit_zero=("explicit_zero","sum")).reindex(pd.MultiIndex.from_product([CITIES,YEARS],names=["city","winter"]),fill_value=0).reset_index()
    cy["absent"]=cy.records-cy.present
    cy["season_days"]=cy.winter.map(lambda y:len(dates(y)))
    cy["coverage"]=cy.records/cy.season_days
    csv(cy,kind+"_96_city_winter_coverage")
    if "sflag" in d:
        src=d.groupby("sflag").agg(n=("truth","size"),positive=("truth","sum"),explicit_zero=("explicit_zero","sum")).reset_index()
        csv(src,kind+"_source_flag_counts")
    b=pd.DataFrame([dict(city=c,winter=y,reference_id=s,**interval(g)) for (c,y,s),g in d.groupby(["city","winter","reference_id"])])
    csv(b,kind+"_observed_disappearance_intervals")
    if d.empty: return b
    fig,ax=plt.subplots(1,2,figsize=(10,4.7),layout="constrained",gridspec_kw={"width_ratios":[1.25,1]})
    im=ax[0].imshow(cy.pivot(index="city",columns="winter",values="coverage").reindex(CITIES)*100,cmap="Blues",aspect="auto",vmin=0,vmax=100)
    ax[0].set_yticks(range(len(CITIES)),CITIES);ax[0].set_xticks(range(len(YEARS)),YEARS,rotation=35)
    ax[0].set_title("a  Station-day coverage");fig.colorbar(im,ax=ax[0],label="% of winter days",shrink=.8)
    q=city[city.records>0].sort_values("records")
    ax[1].barh(q.city,q.present,color="#397D9B",label="Snow present")
    ax[1].barh(q.city,q.absent,left=q.present,color="#E2AD56",label="Snow absent")
    ax[1].set_xlabel("Reported station-days");ax[1].set_title("b  Class support");ax[1].legend(frameon=False,loc="lower right")
    savefig(fig,kind+"_Fig1_station_support")
    fig,ax=plt.subplots(figsize=(10,3.8),layout="constrained")
    datesplot=d.date; colors=np.where(d.truth==1,"#397D9B","#E2AD56")
    jj={c:i for i,c in enumerate(CITIES)}
    ax.scatter(datesplot,d.city.map(jj),c=colors,s=9,alpha=.85)
    ax.set_yticks(range(len(CITIES)),CITIES);ax.invert_yaxis()
    ax.set_title("Reported snow presence (blue) and explicit absence (gold); gaps are missing")
    savefig(fig,kind+"_Fig2_temporal_support")
    return b

def model_folder(c,y,m):
    r=root(y) if m=="V3" else V4 if m=="V4" else V5
    return r/"regional_100m"/c/str(y)

def extract_grid_series(c,y,lat,lon):
    import rasterio as rio
    from rasterio.warp import transform
    from rasterio.windows import Window
    dts=dates(y); series={}; ref=None
    for m in METHODS[:3]:
        folder=model_folder(c,y,m)
        for t in TRAJECTORIES:
            f=folder/(t+".tif")
            with rio.open(f) as ds:
                sig=(ds.shape,ds.transform,ds.crs,ds.count)
                if ref is None:
                    if not ds.crs or not ds.crs.is_projected or not np.allclose(ds.res,[100,100]):raise ValueError("Expected projected 100 m raster")
                    xx,yy=transform("EPSG:4326",ds.crs,[lon],[lat])
                    r,col=ds.index(xx[0],yy[0]); ref=sig
                    if not (0<=r<ds.height and 0<=col<ds.width):raise ValueError("Station outside raster")
                if sig!=ref:raise ValueError(f"Grid mismatch: {f}")
                if list(ds.descriptions)!=[x.strftime("%Y%m%d")+"_"+t for x in dts]:raise ValueError(f"Date-band mismatch {f}")
                v=ds.read(window=Window(col,r,1,1),masked=True).astype(float).filled(np.nan).ravel()
                v=v*np.asarray(ds.scales)+np.asarray(ds.offsets)
                if len(v)!=len(dts) or not np.isfinite(v).all() or not ((v>=0)&(v<=1)).all():raise ValueError(f"Invalid or missing station-cell score: {f}")
                series[(m,t)]=v
    return series,r,col,ref[0],dts

def phys_replay(c,y,row,col,shape,dts):
    cp=root(y)/"cache"/c/str(y)
    p=np.asarray(json.loads((BASE/"models"/"regional_full"/"physics.json").read_text())["parameters"],dtype=np.float32)
    if p.shape!=(7,) or not np.isfinite(p).all() or p[5]<=0:raise ValueError("Unexpected frozen physical parameter vector")
    eta,pen,ddf,urban,kappa,scale,gain=p
    with np.load(cp/"static.npz",allow_pickle=False) as a:
        ids=a["ids"].astype(np.int64)
        ind=np.flatnonzero(ids==row*shape[1]+col)
        if len(ind)!=1:raise ValueError("Station not mapped uniquely to land-cell cache")
        j=int(ind[0]);st=a["static"]
        if st.shape!=(len(ids),68):raise ValueError("Unexpected static cache schema")
        built=np.float32(np.clip(st[j,1],0,1))
        if not np.isfinite(built):built=np.float32(0)
    met=[];obs=[]
    for month in dts.strftime("%Y%m").unique():
        n=int((dts.strftime("%Y%m")==month).sum())
        with np.load(cp/(month+".npz"),allow_pickle=False) as a:
            mm=a["met"];oo=a["obs"]
            if mm.shape!=(n,len(ids),11) or oo.shape!=(n,len(ids),4):raise ValueError("Unexpected monthly cache shape")
            met.append(mm[:,j,:3].astype(np.float32));obs.append(oo[:,j,:].astype(np.float32))
    met=np.concatenate(met);o=np.concatenate(obs)
    if not np.isfinite(met).all():raise ValueError("Nonfinite station forcing")
    v1,w1,v2,w2=o.T
    w1=np.where(np.isfinite(v1)&(v1>=0)&(v1<=1)&np.isfinite(w1)&(w1>=.5)&(w1<=1),w1,0)
    w2=np.where(np.isfinite(v2)&(v2>=0)&(v2<=1)&np.isfinite(w2)&(w2>=.5)&(w2<=1),w2,0)
    target=(np.where(w1>0,v1,0)*w1+np.where(w2>0,v2,0)*w2)/np.maximum(w1+w2,1e-8)
    cov=np.maximum(w1,w2);store=np.float32(0);prior=[];analysis=[]
    for (temp,snow,rad),v,w in zip(met,target,cov):
        a=np.float32(max(snow,0)*eta*(1-pen*built))
        m=np.float32(min(store+a,ddf*(1+urban*built)*max(temp,0)+kappa*max(rad,0)/.334))
        left=np.float32(max(store+a-m,0)); pr=np.float32(-np.expm1(-left/scale))
        observed=np.float32(pr+gain*w*(v-pr)); desired=np.float32(-scale*np.log1p(-np.clip(observed,0,.99999)))
        inc=np.clip(desired-left,-3,3) if w>0 else 0
        store=np.float32(max(left+inc,0));an=np.float32(-np.expm1(-store/scale))
        prior.append(pr);analysis.append(an)
    return np.array(prior),np.array(analysis)

def match(d,kind):
    pairs=[];full=[];errors=[]
    for (c,y,s),g in d.groupby(["city","winter","reference_id"]):
        print(f"Matching {kind}: {c} {y} {s}",flush=True)
        try:
            if g.latitude.nunique()!=1 or g.longitude.nunique()!=1:raise ValueError("Inconsistent station coordinates")
            ser,r,col,shape,dts=extract_grid_series(c,y,g.latitude.iloc[0],g.longitude.iloc[0])
            pr,an=phys_replay(c,y,r,col,shape,dts)
            ser[("frozen_physics","prior")]=pr;ser[("frozen_physics","analysis")]=an
            if not all(np.isfinite(v).all() and (v>=0).all() and (v<=1).all() for v in ser.values()):raise ValueError("Invalid frozen score")
            for (method,traj),v in ser.items():
                tmp=pd.DataFrame(dict(city=c,winter=y,reference_id=s,date=dts,method=method,trajectory=traj,score=v))
                full.append(tmp)
                tmp=tmp.merge(g[["date","snow_depth_cm","truth","explicit_zero","split","source","sflag"]],on="date",validate="one_to_one")
                pairs.append(tmp)
        except Exception as e:
            errors.append(dict(city=c,winter=y,reference_id=s,error=str(e)))
            print("  SKIPPED:",e,flush=True)
    p=pd.concat(pairs,ignore_index=True) if pairs else pd.DataFrame()
    f=pd.concat(full,ignore_index=True) if full else pd.DataFrame()
    csv(p,kind+"_matched_station_days");csv(f,kind+"_daily_model_series");csv(pd.DataFrame(errors,columns=["city","winter","reference_id","error"]),kind+"_unmatched")
    return p,f

def metrics(p,kind):
    rows=[]
    for scope,q in [("all",p),("retrospective_test",p[p.winter>=2023]),("2024_only",p[p.winter==2024]),("source_S",p[p.sflag=="S"]),("source_2",p[p.sflag=="2"])]:
        for (m,t),g in q.groupby(["method","trajectory"]):
            for threshold in THRESHOLDS:
                def terms(z):
                    u=z.truth.to_numpy(bool);v=z.score.to_numpy()>=threshold
                    return np.array([(u&v).sum(),(~u&~v).sum(),(~u&v).sum(),(u&~v).sum()])
                tp,tn,fp,fn=terms(g)
                npos=tp+fn;nneg=tn+fp
                se=tp/npos if npos else np.nan;sp=tn/nneg if nneg else np.nan
                blocks=np.stack([terms(z) for _,z in g.groupby("reference_id")])
                nps=int(((blocks[:,0]+blocks[:,3])>0).sum());nns=int(((blocks[:,1]+blocks[:,2])>0).sum())
                lo=hi=np.nan
                if min(nps,nns)>=5:
                    rng=np.random.default_rng(20261220);b=blocks[rng.integers(len(blocks),size=(BOOT_N,len(blocks)))].sum(1)
                    ok=(b[:,0]+b[:,3]>0)&(b[:,1]+b[:,2]>0)
                    if ok.sum()>=.8*BOOT_N:
                        ba=.5*(b[ok,0]/(b[ok,0]+b[ok,3])+b[ok,1]/(b[ok,1]+b[ok,2]))
                        lo,hi=np.quantile(ba,[.025,.975])
                rows.append(dict(scope=scope,method=m,trajectory=t,threshold=threshold,n=len(g),stations=len(blocks),positive_stations=nps,negative_stations=nns,
                                 tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=se,specificity=sp,balanced_accuracy=.5*(se+sp),lower95=lo,upper95=hi,
                                 accuracy=(tp+tn)/len(g),always_snow=npos/len(g)))
    q=pd.DataFrame(rows);csv(q,kind+"_classification_metrics")
    rows=[]
    for (c,s,m,t),g in p.groupby(["city","reference_id","method","trajectory"]):
        z=g.score>=.5;u=g.truth==1
        rows.append(dict(city=c,reference_id=s,method=m,trajectory=t,n=len(g),n_positive=int(u.sum()),n_negative=int((~u).sum()),sensitivity=float(z[u].mean()) if u.any() else np.nan,specificity=float((~z[~u]).mean()) if (~u).any() else np.nan))
    csv(rows,kind+"_station_classification")
    q=q[(q.scope=="retrospective_test")&(q.trajectory=="prior")&np.isclose(q.threshold,.5)]
    if not q.empty:
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        x=np.arange(len(q));ax.bar(x-.18,q.sensitivity,.36,label="Snow-presence sensitivity",color="#397D9B");ax.bar(x+.18,q.specificity,.36,label="Snow-absence specificity",color="#E2AD56")
        ax.set_xticks(x,q.method);ax.set_ylim(0,1.05);ax.set_ylabel("Fraction correctly classified");ax.set_title(f"{kind.capitalize()} station comparison; retrospective winters");ax.legend(frameon=False)
        savefig(fig,kind+"_Fig3_classification")
    return q

def predicted(v,dates0,threshold,run,definition):
    pos=np.asarray(v)>=threshold
    start=np.flatnonzero(pos&~np.r_[False,pos[:-1]])
    end=np.flatnonzero(pos&~np.r_[pos[1:],False])
    good=(end-start+1)>=run
    if not good.any():return pd.NaT,"no_sustained_snow"
    last=int(np.flatnonzero(pos)[-1]) if definition=="final_positive" else int(end[good][-1])
    if last==len(v)-1:return pd.NaT,"right_censored"
    return dates0[last+1],"estimated"

def timing_metrics(f,b,kind):
    rows=[]
    for (c,y,s,m,t),g in f.groupby(["city","winter","reference_id","method","trajectory"]):
        bb=b[(b.city==c)&(b.winter==y)&(b.reference_id==s)]
        if len(bb)!=1:continue
        z=bb.iloc[0];g=g.sort_values("date")
        for th in THRESHOLDS:
            for run in (3,5,7):
                for definition in ("final_positive","final_sustained_run"):
                    pred,status=predicted(g.score,g.date.tolist(),th,run,definition)
                    eligible=bool(z.strict14)
                    err=np.nan;pen=np.nan
                    if eligible:
                        if pd.notna(pred):err=max((z.lo-pred).days,(pred-z.hi).days,0);pen=err
                        else:pen=len(dates(y))
                    rows.append(dict(city=c,winter=y,reference_id=s,method=m,trajectory=t,threshold=th,run=run,definition=definition,
                                     strict_eligible=eligible,simple14=bool(z.simple14),lo=z.lo,hi=z.hi,predicted=pred,status=status,distance_days=err,penalized_days=pen))
    r=pd.DataFrame(rows);csv(r,kind+"_timing_all_station_winters")
    if r.empty:return
    q=r[r.strict_eligible].copy()
    keys=["method","trajectory","threshold","run","definition"]
    summary=q.groupby(keys).agg(eligible=("strict_eligible","size"),matched=("distance_days","count"),conditional_distance_days=("distance_days","mean"),penalized_distance_days=("penalized_days","mean")).reset_index()
    csv(summary,kind+"_timing_summary")
    k=q[(q.threshold==.5)&(q.run==3)&(q.definition=="final_positive")&(q.trajectory=="prior")]
    fig,axes=plt.subplots(max(1,len(k[["city","winter"]].drop_duplicates())),1,figsize=(10,3.2*max(1,len(k[["city","winter"]].drop_duplicates()))),squeeze=False,layout="constrained")
    if k.empty:axes[0,0].text(.5,.5,"No strict observation interval on common model support",ha="center",va="center",transform=axes[0,0].transAxes);axes[0,0].set_axis_off()
    for ax,((c,y),z) in zip(axes.ravel(),k.groupby(["city","winter"])):
        ax.axvspan(z.lo.iloc[0]-pd.Timedelta(hours=12),z.hi.iloc[0]+pd.Timedelta(hours=12),color="#E2AD56",alpha=.32,label="Observed transition interval")
        for m,g in f[(f.city==c)&(f.winter==y)&(f.trajectory=="prior")].groupby("method"):
            ax.plot(g.date,g.score,label=m,lw=1)
        ax.axhline(.5,color="0.5",ls=":");ax.set_title(f"{c}, {y}/{y+1}: candidate interval");ax.set_ylabel("Model snow score");ax.legend(ncol=3,frameon=False,fontsize=8)
    savefig(fig,kind+"_Fig4_strict_intervals")

def run(audit_only=False):
    global OUT
    if OUT.exists() and any(OUT.iterdir()):
        from datetime import datetime
        OUT=OUT.with_name(OUT.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    OUT.mkdir(parents=True,exist_ok=True);summary={}
    if not CANDIDATE.exists():raise FileNotFoundError(f"Missing candidate file: {CANDIDATE}")
    for kind,path in [("candidate",CANDIDATE),("reviewed",REVIEWED)]:
        if not path.exists():continue
        d=load_records(path,kind);b=audit(d,kind)
        summary[kind]=dict(records=len(d),positive=int(d.truth.sum()),negative=int((1-d.truth).sum()),stations=d.reference_id.nunique(),
                           station_winters=len(b),strict_intervals=int(b.strict14.sum()) if len(b) else 0,source_sha256=hsh(path))
        if not audit_only and not d.empty:
            p,f=match(d,kind)
            summary[kind]["matched_unique_station_days"]=len(p[["reference_id","date"]].drop_duplicates()) if not p.empty else 0
            if not p.empty:metrics(p,kind);timing_metrics(f,b,kind)
    summary["interpretation"]="Candidate comparisons are provisional, not approved ground validation. No source/independence/time flags changed. No missing date interpreted as snow-free; sub-1cm positive records excluded as ambiguous. Four-model common support. 100 m containing cell, single point representativeness unresolved. Strict intervals follow the previous V4 bracket rule. Retrospective only, no selection changes."
    summary["audit_only"]=audit_only
    summary["frozen_model_parameters_sha256"]=hsh(BASE/"models"/"regional_full"/"physics.json") if (BASE/"models"/"regional_full"/"physics.json").is_file() else None
    (OUT/"status.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print("Station validation outputs:",OUT)
    (OUT/"REPORT.md").write_text("# UrbanSnow station comparison\n\n"+summary["interpretation"]+"\n\n"+json.dumps(summary,indent=2)+"\n\nSource codes: S = GSOD; 2 = SSOD v2. NOAA GHCN-D readme: https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt\n",encoding="utf-8")
    pkg=OUT.parent/(OUT.name+"_Report.zip")
    with zipfile.ZipFile(pkg,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.glob("*")):
            if p.is_file():z.write(p,p.name)
    print("Report archive:",pkg)

if __name__=="__main__":
    run()
