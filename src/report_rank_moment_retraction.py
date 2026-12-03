"""Compare three-seed scores and paired same-moment ablations."""
import json
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"results"/"innovation_transport"
DATASETS=("traffic","electricity","solar","exchange","wiki","taxi")
SEEDS=(8011,8012,8013)
ARMS=("dense-spherical","dense-support","dense-width","dense-static","dense-orthogonal",
      "trust-support","trust-width","trust-resolution","gate-support","gate-width","guard-resolution","trust-innovation","trust-joint","normalized-resolution","trust-anchor","trust-cdf","robust-resolution","consensus-resolution","temporal-average-resolution","consensus-localized","trust-feedback","consensus-density","consensus-posterior","consensus-coherent","lead-scaled-localized","consensus-multiscale","consensus-score-projection","historical-init-localized","consensus-adaptive-feedback","consensus-fixed-feedback","consensus-anchor","consensus-aging-feedback","consensus-aging-smooth","consensus-aging-consensus")


def get(arm,stage,dataset):
    paths=[ROOT/f"rank-gap-{arm}-{stage}-{dataset}-{seed}.json" for seed in SEEDS]
    if arm=="frozen":
        paths=[ROOT/f"archive-score-path-mean-recenter-uncertainty-official-{dataset}-{seed}-native.json"
               for seed in SEEDS]
    if any(not path.exists() for path in paths):
        return None
    return [json.loads(path.read_text()) for path in paths]


def paired(left,right,cut,field="score"):
    origins=[row["origin"] for row in left[0]["cuts"][cut]]
    for a,b in zip(left,right,strict=True):
        for row in (a,b):
            assert [r["origin"] for r in row["cuts"][cut]]==origins
    candidate=np.array([[r["score"] for r in x["cuts"][cut]] for x in left])
    baseline=np.array([[r[field] for r in x["cuts"][cut]] for x in right])
    n=len(origins)
    rng=np.random.default_rng(1947)
    blocks=rng.integers(0,n,size=(6000, (n+1)//2,1))
    indices=((blocks+[0,1])%n).reshape(len(blocks),-1)[:,:n]
    candidate_window=candidate.mean(0)[indices].sum(1)
    base_window=baseline.mean(0)[indices].sum(1)
    simulated=100*(1-candidate_window/np.maximum(base_window,1.e-14))
    return {"gain":float(100*(1-candidate.sum()/baseline.sum())),
            "sensitivity":np.quantile(simulated,[.025,.975]).tolist(),
            "positive_seeds":int((candidate.sum(1)<baseline.sum(1)).sum()),
            "origins":n}


def report():
    output={}
    scopes=("official","development","wide")
    for dataset in DATASETS:
        stages={}
        for stage in scopes:
            dest={}
            frozen=get("frozen",stage,dataset)
            for arm in ARMS:
                a=get(arm,stage,dataset)
                if not a:
                    continue
                res={"train_windows":[len(x["train_dates"]) for x in a],
                     "gains":[x.get("gain",1.) for x in a]}
                if stage=="official":
                    scores=[x["released_metric"]["iid1000"] for x in a]
                    reference=[x["released_metric"]["iid1000"] for x in frozen]
                    res["crps_sum"]=fmean(scores)
                    res["crps_sum_sd"]=stdev(scores)
                    res["frozen"]=fmean(reference)
                    res["official_winning_seeds"]=sum(x<y for x,y in zip(scores,reference,strict=True))
                if "same_mean_variance" in next(iter(a[0]["cuts"].values()))[0]:
                    res["same_moment"]={cut:paired(a,a,cut,"same_mean_variance") for cut in a[0]["cuts"]}
                if arm!="dense-width":
                    counterpart="dense-width" if arm.startswith("dense") else arm.split("-")[0]+"-width"
                    b=get(counterpart,stage,dataset)
                    if b:
                        assert all(x["calibration"]==y["calibration"] for x,y in zip(a,b,strict=True))
                        res["matched_width"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm in ("trust-resolution","trust-cdf","robust-resolution"):
                    b=get("trust-anchor",stage,dataset)
                    if b:
                        assert all(x["train_dates"]==y["train_dates"] for x,y in zip(a,b,strict=True))
                        res["matched_anchored_retrain"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm in ("guard-resolution","trust-innovation","trust-joint"):
                    b=get("trust-resolution",stage,dataset)
                    if b:
                        key="longer_training_without_guard" if arm=="guard-resolution" else "polynomial_shape_basis"
                        res[key]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm in ("consensus-density","consensus-posterior","consensus-coherent","lead-scaled-localized","consensus-multiscale","consensus-score-projection","historical-init-localized","consensus-adaptive-feedback","consensus-fixed-feedback","consensus-anchor","consensus-aging-feedback","consensus-aging-smooth","consensus-aging-consensus"):
                    b=get("consensus-localized",stage,dataset)
                    if b:
                        assert all(x["train_dates"]==y["train_dates"] for x,y in zip(a,b,strict=True))
                        res["matched_localized"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm=="historical-init-localized":
                    b=get("consensus-localized",stage,dataset)
                    if b:
                        res["historical_shape_initialization"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm=="consensus-aging-consensus":
                    b=get("consensus-aging-smooth",stage,dataset)
                    if b:
                        assert all(x["train_dates"]==y["train_dates"] for x,y in zip(a,b,strict=True))
                        res["matched_unconstrained_recent_feedback"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm in ("consensus-localized","lead-scaled-localized","consensus-adaptive-feedback",
                           "consensus-fixed-feedback","consensus-aging-feedback","consensus-aging-smooth",
                           "consensus-aging-consensus"):
                    b=get("consensus-anchor",stage,dataset)
                    if b:
                        assert all(x["train_dates"]==y["train_dates"] for x,y in zip(a,b,strict=True))
                        res["matched_consensus_refit"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm in ("consensus-localized","consensus-density"):
                    b=get("consensus-resolution",stage,dataset)
                    if b:
                        assert all(x["train_dates"]==y["train_dates"] for x,y in zip(a,b,strict=True))
                        res["matched_polynomial_consensus"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm=="consensus-resolution":
                    b=get("temporal-average-resolution",stage,dataset)
                    if b:
                        assert all(x["train_dates"]==y["train_dates"] for x,y in zip(a,b,strict=True))
                        res["matched_temporal_average"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm=="dense-support":
                    b=get("dense-static",stage,dataset)
                    if b:
                        assert all(x["calibration"]==y["calibration"] for x,y in zip(a,b,strict=True))
                        res["matched_static"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                if arm=="dense-support":
                    b=get("dense-orthogonal",stage,dataset)
                    if b:
                        assert all(x["calibration"]==y["calibration"] for x,y in zip(a,b,strict=True))
                        res["previous_shape_same_training"]={cut:paired(a,b,cut) for cut in a[0]["cuts"]}
                dest[arm]=res
            stages[stage]=dest
        output[dataset]=stages
    (ROOT/"rank-moment-retraction-evidence.json").write_text(json.dumps(output,indent=2)+"\n")
    for dataset,stages in output.items():
        for arm,row in stages["official"].items():
            pair=row.get("same_moment",{}).get("test",{})
            print(dataset,arm,round(row["crps_sum"],8),row["gains"],
                  round(pair.get("gain",0),4),[round(x,4) for x in pair.get("sensitivity",[])],flush=True)


if __name__=="__main__":
    report()
