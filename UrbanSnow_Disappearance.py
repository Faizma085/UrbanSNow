from pathlib import Path
import json, zipfile, traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HOME=Path.cwd()
SOURCE=HOME/"UrbanSnow_Novel_V4_Full"/"environmental_gradients"
OUT=HOME/"UrbanSnow_Novel_V4_Full"/"environmental_gradients_support_corrected"
CITIES=("Harbin","Qiqihar","Daqing","Jiamusi","Mudanjiang","Changchun","Jilin","Siping","Shenyang","Fushun","Anshan","Dalian")
YEARS=tuple(range(2017,2025))
KNOTS=np.array([.1,.3,.6])
GRID=np.arange(.05,.701,.05)
REF=.1
N_BOOT=999
SEED=20261220
SEASONAL_TIMING={"disappearance","preupdate_disappearance","V3_harmonized_disappearance","delta_disappearance_V4_minus_V3"}

def required_support(name):
    if "clear_fraction" in name: return 5
    if name in SEASONAL_TIMING: return 1
    if "event" in name or "disappearance" in name: return 2
    return 1

def spline(b):
    b=np.asarray(b,float).reshape(-1);return np.column_stack([b,*[np.maximum(0,b-k) for k in KNOTS]])

def fit(G,h):
    return np.linalg.pinv(G,rcond=1e-10)@h

def contrast_estimable(G,L):
    return np.linalg.norm(L-G@np.linalg.pinv(G,rcond=1e-10)@L)<1e-6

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
        min_support=required_support(name)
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

def load_saved_terms():
    print("Input folder:", SOURCE, flush=True)
    print("Output folder:", OUT, flush=True)
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"Source folder not found: {SOURCE}. Set HOME to the directory containing UrbanSnow_Novel_V4_Full, not to the ZIP report.")
    for name in ("status.json","protocol.json","nonlinear_curves.csv"):
        if not (SOURCE/name).is_file():
            raise FileNotFoundError(f"Missing {SOURCE/name}; the original local completed gradient folder is required, not just the report ZIP.")
    status=json.loads((SOURCE/"status.json").read_text())
    if status.get("completed_city_winters")!=96 or status.get("data_version")!="repaired_2024":
        raise RuntimeError("Expected complete repaired 96-city-winter gradient run.")
    protocol=json.loads((SOURCE/"protocol.json").read_text())
    if protocol.get("method")!="V4_full_density_v1":raise RuntimeError("Unexpected source gradient protocol.")
    all_parts={}; missing=[]; inventory=[]
    for c in CITIES:
        for y in YEARS:
            f=SOURCE/"parts"/c/str(y)/"results.json"
            inventory.append({"city":c,"winter":y,"exists":f.is_file(),"path":str(f)})
            if not f.is_file():missing.append(str(f));continue
            d=json.loads(f.read_text())
            terms={k:{**t,"G":np.array(t["G"],dtype=float),"h":np.array(t["h"],dtype=float),"support":np.array(t["support"],dtype=int)} for k,t in d["terms"].items()}
            for k,t in terms.items():
                if k.split("|")[0] in SEASONAL_TIMING:
                    if int(t["groups"])!=1 or np.any(t["support"]>1):
                        raise RuntimeError(f"Unexpected seasonal support schema: {c}/{y}/{k}")
                    if t["support"].shape != GRID.shape or t["G"].shape != (len(t["h"]),len(t["h"])):
                        raise RuntimeError(f"Invalid cached matrix or support shape: {c}/{y}/{k}")
            all_parts[(c,y)]=terms
    pd.DataFrame(inventory).to_csv(OUT/"input_inventory.csv",index=False)
    if missing:
        raise FileNotFoundError(f"{len(missing)} of 96 local results.json files are missing. First missing: {missing[0]}. See input_inventory.csv. The report ZIP alone cannot regenerate these estimates.")
    print("Loaded 96/96 cached city-winters.",flush=True)
    return all_parts,protocol

def combine(old, new):
    return pd.concat([old.loc[~old["outcome"].isin(SEASONAL_TIMING)],new],ignore_index=True)

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    parts,protocol=load_saved_terms()
    target={key:{k:v for k,v in terms.items() if k.split("|")[0] in SEASONAL_TIMING}
            for key,terms in parts.items()}
    print("Correcting ONLY the four seasonal timing outcomes...",flush=True)
    new,sensitivity=aggregate(target)
    if new.empty:
        raise RuntimeError("No seasonal timing terms were saved. Do not substitute other outcomes.")
    old=pd.read_csv(SOURCE/"nonlinear_curves.csv")
    curves=combine(old,new)
    curves.to_csv(OUT/"nonlinear_curves_corrected.csv",index=False)
    if (SOURCE/"leave_one_city_out.csv").is_file():
        sensitivity=combine(pd.read_csv(SOURCE/"leave_one_city_out.csv"),sensitivity)
    sensitivity.to_csv(OUT/"leave_one_city_out_corrected.csv",index=False)
    contrasts=curves[np.isclose(curves.density,.6)].copy()
    contrasts.to_csv(OUT/"contrast_60_minus_10_corrected.csv",index=False)
    cols=["outcome","stage","density","reference"]
    diag=new.copy();oldtim=old[old.outcome.isin(SEASONAL_TIMING)].copy()
    for frame in (diag,oldtim):
        frame["density"]=frame.density.round(8)
        frame["reference"]=frame.reference.round(8)
    gate=diag.merge(oldtim[cols+["supported","support_cities","support_citywinters","estimate"]],
                  on=cols,how="left",suffixes=("_new","_old"))
    gate.to_csv(OUT/"support_gate_comparison.csv",index=False)
    print("Correcting retrospective winter-subset sensitivities...",flush=True)
    subsets=[]
    for scope, sub in [
      ("2017_2023_exclude_repaired_winter",{k:v for k,v in target.items() if k[1]<=2023}),
      ("2023_2024_retrospective",{k:v for k,v in target.items() if k[1]>=2023})]:
        d,_=aggregate(sub)
        if not d.empty:subsets.append(d.assign(scope=scope))
    if subsets:
        d=pd.concat(subsets,ignore_index=True)
        if (SOURCE/"winter_subset_sensitivity.csv").is_file():
            d=combine(pd.read_csv(SOURCE/"winter_subset_sensitivity.csv"),d)
        d.to_csv(OUT/"winter_subset_sensitivity_corrected.csv",index=False)
    timing=contrasts[contrasts.outcome.isin(SEASONAL_TIMING)]
    timing.to_csv(OUT/"seasonal_disappearance_contrasts.csv",index=False)
    print(timing[["outcome","stage","support_cities","support_citywinters","supported","estimate","lower95","upper95"]].to_string(index=False),flush=True)
    supported=int(new.supported.sum())
    status={"source":str(SOURCE),"city_winters":len(parts),"corrected_supported_seasonal_timing_rows":supported,
            "correction":"seasonal timing requires one supported seasonal record; nonseasonal results preserved unchanged; original local block criteria, six cities and twelve city-winters unchanged",
            "interpretation":"conditional on estimable uncensored model-score timing; descriptive association only; not validated disappearance or universal causal urban effect",
            "no_retraining":True}
    (OUT/"status.json").write_text(json.dumps(status,indent=2))
    (OUT/"source_protocol.json").write_text(json.dumps(protocol,indent=2))
    print("Saving corrected figures...",flush=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,name,label in zip(axes.ravel(),["disappearance","preupdate_disappearance","V3_harmonized_disappearance","delta_disappearance_V4_minus_V3"],["V4 analysis","V4 pre-update","Frozen V3","V4 minus V3"]):
        shown=False
        for stage,color in [("unadjusted_local","#888888"),("terrain_vegetation","#D89444"),("weather_conditional","#246D8B")]:
            a=new[(new.outcome==name)&(new.stage==stage)].sort_values("density")
            if a.empty:continue
            x=a.density.to_numpy(dtype=float)*100
            est=a.estimate.to_numpy(dtype=float)
            lo=a.lower95.to_numpy(dtype=float);hi=a.upper95.to_numpy(dtype=float)
            ax.plot(x,est,color=color,label=stage.replace("_"," "))
            ax.fill_between(x,lo,hi,alpha=.13,color=color)
            shown=shown or bool(a.supported.any())
        ax.axhline(0,color="black",lw=.6);ax.set_title(label);ax.set(xlabel="Built surface (%)",ylabel="Difference from 10% (days)")
        if not shown:ax.text(.5,.5,"Insufficient local support",ha="center",va="center",transform=ax.transAxes)
    if axes[0,0].get_legend_handles_labels()[0]:axes[0,0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    for ext in ("pdf","png"):fig.savefig(OUT/f"Fig_Disappearance_density_corrected.{ext}",dpi=400)
    plt.close(fig)
    failure=OUT/"last_error.txt"
    if failure.exists():failure.unlink()
    with zipfile.ZipFile(OUT/"UrbanSnow_Disappearance_Support_Correction.zip","w",zipfile.ZIP_DEFLATED) as z:
        for f in OUT.iterdir():
            if f.suffix in (".csv",".json",".png",".pdf"):z.write(f,f.name)
    print("COMPLETED:",OUT/"UrbanSnow_Disappearance_Support_Correction.zip",flush=True)
    print("Supported corrected timing rows:",supported,flush=True)

def main():
    try:
        run()
    except Exception:
        err=traceback.format_exc()
        print(err,flush=True)
        try:
            OUT.mkdir(parents=True,exist_ok=True)
            (OUT/"last_error.txt").write_text(err,encoding="utf-8")
            print("Error log:",OUT/"last_error.txt",flush=True)
        except OSError:
            pass
        raise

if __name__=="__main__":
    main()
