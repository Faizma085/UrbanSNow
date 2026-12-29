from pathlib import Path
import zipfile,json,hashlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

HOME=Path.cwd()
BASE=HOME/"UrbanSnow_Regional_2017_2025"
REPAIR=HOME/"UrbanSnow_Regional_2024_QC"
V4=HOME/"UrbanSnow_Novel_V4_Full"
V5=HOME/"UrbanSnow_V5_Continuation"
REPORT=HOME/"UrbanSnow_Station_Validation_2025_Report.zip"
CANDIDATE=V5/"station_candidates"/"GHCN_candidate_review.csv"
OUT=HOME/"UrbanSnow_Event_Diagnosis"
MODELS=["V3","V4","V5","frozen_physics"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
def dates(y):return pd.date_range(f"{y}-10-01",f"{y+1}-04-30")
def root(y):return REPAIR if y==2024 else BASE
def write(d,n):
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(d).to_csv(OUT/(n+".csv"),index=False,encoding="utf-8-sig")
def figsave(f,n):
    for ext in (".pdf",".png"):f.savefig(OUT/(n+ext),dpi=400,bbox_inches="tight")
    plt.close(f)
def read_report():
    with zipfile.ZipFile(REPORT) as z:
        p=pd.read_csv(z.open("candidate_matched_station_days.csv"),parse_dates=["date"],dtype={"reference_id":str,"sflag":str})
        f=pd.read_csv(z.open("candidate_daily_model_series.csv"),parse_dates=["date"],dtype={"reference_id":str})
        u=pd.read_csv(z.open("candidate_unmatched.csv"))
    return p,f,u

def event_audit(p,f):
    p=p[p.trajectory=="prior"].copy()
    key=["city","winter","reference_id","date"]
    truth=p[key+["truth","snow_depth_cm","sflag"]].drop_duplicates()
    assert not truth.duplicated(key).any(),"Inconsistent reference data"
    scores=p.pivot(index=key,columns="method",values="score").reset_index()
    d=truth.merge(scores,on=key,validate="one_to_one")
    assert set(MODELS)<=set(d) and d[MODELS].notna().all().all(),"Need common four-model support"
    d["period"]=np.where(d.date.dt.month.isin([3,4]),"March-April","October-February")
    rows=[]
    for m in MODELS:
        for period,g in d[d.truth==1].groupby("period"):
            n=len(g);rows.append(dict(method=m,period=period,observed_positive=n,detected_at_0p5=int(g[m].ge(.5).sum()),
                                  zero_score=int(g[m].le(1e-6).sum()),depth10cm_zero=int((g[m].le(1e-6)&g.snow_depth_cm.ge(10)).sum())))
    counts=pd.DataFrame(rows);write(counts,"positive_detection")
    d["depth_bin"]=pd.cut(d.snow_depth_cm,[-.001,0,2,5,10,20,np.inf],labels=["0","(0,2]","(2,5]","(5,10]","(10,20]",">20"])
    dep=[]
    for m in MODELS:
        for level,g in d.groupby("depth_bin",observed=True):
            dep.append(dict(method=m,depth_bin=str(level),n=len(g),median_score=g[m].median(),mean_score=g[m].mean(),fraction_at_least_0p5=g[m].ge(.5).mean()))
    dep=pd.DataFrame(dep);write(dep,"depth_bin_detection")
    bad=d[(d.truth==1)&(d.V4<=1e-6)].copy();write(bad,"V4_zero_score_snow_present")
    rows=[]
    for (c,y,s),g in d.groupby(["city","winter","reference_id"]):
        g=g.sort_values("date")
        for a,b in zip(g.iloc[:-1].itertuples(),g.iloc[1:].itertuples()):
            gap=(b.date-a.date).days
            if gap<1 or gap>3 or a.truth==b.truth:continue
            kind="zero_to_positive" if b.truth else "positive_to_zero"
            for m in MODELS:
                v0,v1=getattr(a,m),getattr(b,m)
                rows.append(dict(city=c,winter=y,reference_id=s,before=a.date,after=b.date,gap_days=gap,
                    transition=kind,before_depth_cm=a.snow_depth_cm,after_depth_cm=b.snow_depth_cm,
                    before_source=a.sflag,after_source=b.sflag,method=m,score_before=v0,score_after=v1,
                    both_endpoints_correct=(v0>=.5)==bool(a.truth) and (v1>=.5)==bool(b.truth),
                    correct_direction=(v1-v0)*(b.truth-a.truth)>0))
    events=pd.DataFrame(rows);write(events,"short_transition_pairs")
    if len(events):
        stats=events.groupby(["method","transition"],as_index=False).agg(n=("both_endpoints_correct","size"),both_correct=("both_endpoints_correct","sum"),direction_correct=("correct_direction","sum"))
    else:stats=pd.DataFrame()
    write(stats,"short_transition_summary")
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    colors=["#7794B5","#16867A","#E2AD56","#808080"]
    for i,m in enumerate(MODELS):
        x=dep[dep.method==m];ax[0].plot(x.depth_bin,x.mean_score,marker="o",ms=4,color=colors[i],label=m,ls="--" if m=="V5" else "-")
    ax[0].axhline(.5,ls=":",color=".5");ax[0].set(xlabel="Reported snow-depth bin (cm)",ylabel="Mean prior snow score",ylim=(-.02,1.02),title="a  Detection across measured-depth bins");ax[0].legend(frameon=False,fontsize=8)
    for i,m in enumerate(MODELS):
        q=counts[counts.method==m].set_index("period").reindex(["October-February","March-April"])
        ax[1].bar(np.arange(2)+(i-1.5)*.19,100*q.zero_score/q.observed_positive,width=.18,color=colors[i],label=m)
    ax[1].set_xticks([0,1],["Oct–Feb","Mar–Apr"]);ax[1].set(ylabel="Snow-positive records with zero score (%)",title="b  Complete misses")
    figsave(fig,"Fig1_depth_and_zero_score")
    fig,axes=plt.subplots(2,1,figsize=(10,5.7),sharex=True,layout="constrained")
    for ax,c in zip(axes,["Shenyang","Siping"]):
        g=f[(f.city==c)&(f.winter==2024)&(f.trajectory=="prior")]
        for i,m in enumerate(MODELS):
            z=g[g.method==m].sort_values("date");ax.plot(z.date,z.score,color=colors[i],label=m,lw=1.1,ls="--" if m=="V5" else "-")
        s=d[(d.city==c)&(d.winter==2024)];ax.scatter(s.date,s.truth,marker="o",facecolors="none",edgecolors=np.where(s.truth==1,"#222222","#DE9B32"),s=23,zorder=4,label="Reported binary state")
        ax.axhline(.5,ls=":",color=".5");ax.set_ylabel("Snow score / state");ax.set_title(c+" (2024/25 candidate observations)");ax.set_ylim(-.06,1.06)
        ax.set_xlim(pd.Timestamp("2025-01-01"),pd.Timestamp("2025-04-30"))
    axes[0].legend(ncol=3,fontsize=8,frameon=False)
    figsave(fig,"Fig2_station_events")
    return d,bad,events

def spatial_and_forcing(d,bad,events):
    import rasterio as rio
    from rasterio.windows import Window
    from rasterio.warp import transform
    candidate=pd.read_csv(CANDIDATE,dtype={"reference_id":str},parse_dates=["date"])
    candidate["winter"]=candidate.date.dt.year-(candidate.date.dt.month<=4)
    status=[];all_forcing=[];neighbor=[]
    req=set(zip(bad.city,bad.winter,bad.reference_id))
    for (c,y,sid),g in candidate.groupby(["city","winter","reference_id"]):
        y=int(y);cp=root(y)/"cache"/c/str(y);md=root(y)/"regional_100m"/c/str(y)
        print(c,y,sid,flush=True)
        try:
            if g.latitude.nunique()!=1 or g.longitude.nunique()!=1:raise ValueError("Station coordinate mismatch")
            with rio.open(md/"prior.tif") as ds:
                if not ds.crs or not ds.crs.is_projected or not np.allclose(ds.res,[100,100]):raise ValueError("Expected 100 m projected grid")
                if list(ds.descriptions)!=[v.strftime("%Y%m%d")+"_prior" for v in dates(y)]:raise ValueError("Date band registration mismatch")
                xs,ys=transform("EPSG:4326",ds.crs,[g.longitude.iloc[0]],[g.latitude.iloc[0]])
                r,c0=ds.index(xs[0],ys[0]);shape=ds.shape;tr=ds.transform;crs=ds.crs
                if not (0<=r<shape[0] and 0<=c0<shape[1]):raise ValueError("Station outside reconstruction grid")
                v=ds.read(window=Window(c0,r,1,1),masked=True).astype(float).filled(np.nan).ravel()
                v=v*np.asarray(ds.scales)+np.asarray(ds.offsets)
                center_valid=bool(np.isfinite(v).all() and (v>=0).all() and (v<=1).all())
            with np.load(cp/"static.npz",allow_pickle=False) as a:
                ids=a["ids"].astype(np.int64)
                st=a["static"]
                if st.shape!=(len(ids),68):raise ValueError("Static registration mismatch")
                rr,cc=np.divmod(ids,shape[1]);square=np.maximum(abs(rr-r),abs(cc-c0))
                x=tr.c+(cc+.5)*tr.a+(rr+.5)*tr.b
                yy=tr.f+(cc+.5)*tr.d+(rr+.5)*tr.e
                dist=np.hypot(x-xs[0],yy-ys[0])
                for radius in (0,1,2):
                    ix=np.flatnonzero(square<=radius)
                    status.append(dict(city=c,winter=y,reference_id=sid,radius_cells=radius,center_raster_valid=center_valid,
                             n_land_cache_cells=len(ix),nearest_land_center_m=float(dist[ix].min()) if len(ix) else np.nan,
                             center_in_cache=bool((square==0).any())))
                ix=np.flatnonzero((square<=2)&(dist<=300))
                if not len(ix):continue
                j=int(ix[np.argmin(dist[ix])]);built=float(st[j,1])
            if not center_valid or square[j]!=0:
                dt=dates(y)
                ser={}
                for model,folder in [("V3",md),("V4",V4/"regional_100m"/c/str(y)),("V5",V5/"regional_100m"/c/str(y))]:
                    with rio.open(folder/"prior.tif") as ds:
                        if ds.shape!=shape or ds.transform!=tr or ds.crs!=crs or list(ds.descriptions)!=[v.strftime("%Y%m%d")+"_prior" for v in dt]:raise ValueError("Nearest sensitivity grid mismatch")
                        vals=ds.read(window=Window(int(cc[j]),int(rr[j]),1,1),masked=True).astype(float).filled(np.nan).ravel()
                        vals=vals*np.asarray(ds.scales)+np.asarray(ds.offsets)
                        ser[model]=vals
                valid=np.logical_and.reduce([np.isfinite(v)&(v>=0)&(v<=1) for v in ser.values()])
                for model,v in ser.items():
                    z=pd.DataFrame({"date":dt,"score":np.where(valid,v,np.nan)})
                    z=z.merge(g[["date","snow_depth_cm","sflag"]],on="date",validate="one_to_one")
                    z=z.assign(city=c,winter=y,reference_id=sid,method=model,nearest_land_center_m=dist[j],nearest_row=rr[j],nearest_col=cc[j],support="nearest_land_sensitivity_only")
                    neighbor.append(z)
            if (c,y,sid) not in req and y!=2024:continue
            dt=dates(y);mets=[];obss=[]
            for month in dt.strftime("%Y%m").unique():
                n=int((dt.strftime("%Y%m")==month).sum())
                with np.load(cp/(month+".npz"),allow_pickle=False) as a:
                    met=a["met"];obs=a["obs"]
                    if met.shape!=(n,len(ids),11) or obs.shape!=(n,len(ids),4):raise ValueError("Monthly cache mismatch")
                    mets.append(met[:,j,:3].astype(float));obss.append(obs[:,j,:].astype(float))
            ff=pd.DataFrame(np.concatenate(mets),columns=["temperature_C","snowfall_mm","shortwave_raw"])
            ff[["S2_fraction","S2_coverage","Landsat_fraction","Landsat_coverage"]]=np.concatenate(obss)
            ff=ff.assign(date=dt,city=c,winter=y,reference_id=sid,station_cell_center_valid=center_valid and square[j]==0,cell_distance_m=dist[j],built_fraction=built)
            all_forcing.append(ff)
        except Exception as e:
            status.append(dict(city=c,winter=y,reference_id=sid,error=str(e)))
            print("  SKIPPED:",e,flush=True)
    write(status,"spatial_registration_audit")
    write(pd.concat(neighbor,ignore_index=True) if neighbor else pd.DataFrame(),"nearest_land_sensitivity")
    f=pd.concat(all_forcing,ignore_index=True) if all_forcing else pd.DataFrame()
    write(f,"station_forcing_optical_daily")
    if f.empty:return
    center=f[f.station_cell_center_valid].copy()
    key=["city","winter","reference_id","date"]
    center=center.sort_values(key)
    gg=center.groupby(["city","winter","reference_id"])
    center["snowfall_3d_through_date"]=gg.snowfall_mm.transform(lambda x:x.rolling(3,min_periods=3).sum())
    center["positive_degree_days_3d"]=gg.temperature_C.transform(lambda x:x.clip(lower=0).rolling(3,min_periods=3).sum())
    for k in ["S2","Landsat"]:
        center[k+"_valid_fraction"]=center[k+"_fraction"].where(center[k+"_coverage"].between(.5,1)&center[k+"_fraction"].between(0,1))
    z=bad.merge(center,on=key,how="left",validate="one_to_one")
    write(z,"zero_score_cases_with_forcing")
    rows=[]
    if not events.empty:
        for a in events[events.method=="V4"].itertuples():
            q=center[(center.city==a.city)&(center.winter==a.winter)&(center.reference_id==a.reference_id)&(center.date>a.before)&(center.date<=a.after)]
            n=int((a.after-a.before).days)
            rows.append(dict(city=a.city,winter=a.winter,reference_id=a.reference_id,before=a.before,after=a.after,transition=a.transition,
                     before_depth_cm=a.before_depth_cm,after_depth_cm=a.after_depth_cm,score_before=a.score_before,score_after=a.score_after,
                     forcing_days=len(q),window_snowfall_mm=q.snowfall_mm.sum(min_count=n),window_positive_degree_days=q.temperature_C.clip(lower=0).sum(min_count=n),
                     S2_valid_days=q.S2_valid_fraction.count(),S2_max_fraction=q.S2_valid_fraction.max(),
                     Landsat_valid_days=q.Landsat_valid_fraction.count(),Landsat_max_fraction=q.Landsat_valid_fraction.max()))
    write(rows,"transition_forcing_evidence")
    if len(z):
        v=z[z.snowfall_3d_through_date.notna()]
        fig,ax=plt.subplots(figsize=(6,4),layout="constrained")
        if len(v):
            ax.scatter(v.snowfall_3d_through_date,v.snow_depth_cm,c=v.positive_degree_days_3d,cmap="viridis",s=20,alpha=.8)
            im=ax.collections[0];fig.colorbar(im,ax=ax,label="3-day positive degree days (°C day)")
            ax.set(xlabel="Cached snowfall over preceding 3 days (mm)",ylabel="Reported snow depth (cm)",title="V4 zero-score, snow-positive cases")
        else:ax.text(.5,.5,"No valid center-matched forcing",ha="center",va="center",transform=ax.transAxes)
        figsave(fig,"Fig3_missed_snow_forcing")

def run(local_only=False):
    global OUT
    if OUT.exists() and any(OUT.iterdir()):
        from datetime import datetime
        OUT=OUT.with_name(OUT.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    OUT.mkdir(parents=True,exist_ok=True)
    p,f,u=read_report()
    d,bad,e=event_audit(p,f)
    if not local_only:spatial_and_forcing(d,bad,e)
    result={"actual_matched_station_days":len(d),"V4_zero_score_positive":len(bad),"short_transition_pairs":int(len(e)/4),
            "local_only":local_only,"interpretation":"Provisional candidate observations only. Short observed transitions are not verified snowfall or melt events. Original grid-center comparisons preserved. Closest valid land cache cell is separate spatial sensitivity; no selection by fit. No reconstruction changed or trained. Optical observations may have entered the model and are process context, not independent validation."}
    (OUT/"status.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    pkg=OUT.parent/(OUT.name+"_Report.zip")
    with zipfile.ZipFile(pkg,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.glob("*")):
            if p.is_file():z.write(p,p.name)
    print("Saved",pkg)
if __name__=="__main__":run()
