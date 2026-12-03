"""Produce reproducible score tables from the locked evaluation matrix."""
import argparse
import hashlib
import json
import math
import random
import statistics as st

from run_common_support_paper import ARMS, ORDER, ROOT, SEEDS, Trial, read, trial_list, verify_sources
from run_single_seed_screen import CRPS

DIR = ROOT / "common-support-paper-scores"
CONTROL = ("query_only","isotropic","local_only")


def gains(x,y):
    return 100.*(1.-x/y)


def interval(full,control):
    """Resample contiguous origins once for all seeds, and resample paired seeds."""
    n=len(full[0])
    if not n:
        return []
    assert all(len(a)==n for a in full+control)
    width=max(2,round(n**(1./3.)))
    rng=random.Random(9721)
    m=len(full)
    samples=[]
    for _ in range(5000):
        indices=[(i+j)%n for i in rng.choices(range(n),k=math.ceil(n/width))
                 for j in range(width)][:n]
        seeds=rng.choices(range(m),k=m)
        scores=[gains(sum(full[s][i] for i in indices),sum(control[s][i] for i in indices))
                for s in seeds]
        samples.append(st.mean(scores))
    samples.sort()
    return [samples[124],samples[4874]]


def audit_pair(d,period,arm):
    a,b=[],[]
    for seed in SEEDS:
        full=read(Trial(d,"full",seed,period))
        base=read(Trial(d,arm,seed,period))
        if not full or not base:
            continue
        assert full["params"]==base["params"] and full["test_origins"]==base["test_origins"]
        assert full["budgets"]==base["budgets"]==24
        a.append(full); b.append(base)
    if not a:
        return None
    x=[r["per_origin_exact"] for r in a]
    y=[r["per_origin_exact"] for r in b]
    pairs=[gains(f["exact"],c["exact"]) for f,c in zip(a,b,strict=True)]
    return dict(n=len(pairs),per_seed_exact_gain=pairs,mean_exact_gain=st.mean(pairs),
                interval=interval(x,y),control_official_mean=st.mean(r["official"] for r in b))


def joint(d,period):
    report={}
    for arm in (("full","query_only") if period else ARMS):
        values=[]
        for seed in SEEDS:
            f=DIR/f"{period}-{d}-{arm}-{seed}.json"
            if f.exists():
                score=json.loads(f.read_text())
                means=[st.mean(v) for v in zip(*score["values"])]
                values.append(dict(zip(score["metrics"],means,strict=True)))
        if values:
            report[arm]=dict(n=len(values),mean={m:st.mean(r[m] for r in values) for m in values[0]})
    return report


def summarize(require_complete):
    verify_sources()
    trials=list(trial_list())
    trained=sum(read(t) is not None for t in trials)
    evaluated=len(list(DIR.glob("*.json")))
    if require_complete:
        assert trained==evaluated==len(trials),(trained,evaluated,len(trials))
    result={}
    for d in ORDER:
        scores=[r["official"] for seed in SEEDS
                if (r:=read(Trial(d,"full",seed,0))) is not None]
        official={c:v for c in CONTROL if (v:=audit_pair(d,0,c)) is not None}
        earlier=audit_pair(d,1,"query_only")
        initial=read(Trial(d,"full",8011,0))
        early_initial=read(Trial(d,"full",8011,1))
        horizon=30 if d in ("wiki","exchange") else 24
        if initial and early_initial:
            assert max(early_initial["test_origins"])+horizon<=min(initial["test_origins"])
        result[d]=dict(paper=CRPS[d],official_full=scores,
                       official_mean=st.mean(scores),official_sd=st.stdev(scores),
                       official_controls=official,earlier_query_only=earlier,
                       official_joint=joint(d,0),earlier_joint=joint(d,1))
    summary=dict(n_fits=trained,n_scores=evaluated,datasets=result)
    (ROOT/"common-support-paper-results.json").write_text(json.dumps(summary,indent=2)+"\n")
    if not require_complete:
        print(trained,evaluated,"of",len(trials))
        return
    render(summary)
    fingerprints={}
    for trial in trials:
        for artifact in (trial.path.with_suffix(".pt"),trial.path.with_suffix(".json")):
            fingerprints[str(artifact.relative_to(ROOT))]=hashlib.sha256(artifact.read_bytes()).hexdigest()
    (ROOT/"common-support-paper-checkpoints.sha256.json").write_text(json.dumps(fingerprints,indent=2)+"\n")


def render(summary):
    report=summary["datasets"]
    ordered=("traffic","electricity","solar","exchange","wiki","taxi")
    lines=["# Frozen common-support trajectory generator","",
           "The model uses the latest horizon-sized observation window and 16 output paths. "
           "All configurations use 24 epochs, chronological validation and a fixed test origin for the archive clock. "
           "Seeds 8011, 8012 and 8013 are paired between arms.",
           "", "## Official benchmark and matched controls","",
           "Official CRPS-Sum and exact aggregate CRPS are reported separately. Positive control gains indicate "
           "a lower exact aggregate CRPS for the complete model.","",
           "| Dataset | Full CRPS-Sum mean ± SD | Published column best | Receiver-only gain | Isotropic gain | Local-only gain |",
           "|---|---:|---:|---:|---:|---:|"]
    for d in ordered:
        r=report[d]
        q,i,n=(r["official_controls"][arm]["mean_exact_gain"] for arm in CONTROL)
        lines.append(f"| {d} | {r['official_mean']:.6f} ± {r['official_sd']:.6f} | {r['paper']:.4f} | {q:+.2f}% | {i:+.2f}% | {n:+.2f}% |")
    lines.extend(["","The receiver-only and isotropic controls preserve the bilateral operator's trace. "
                 "The local-only control uses the same learned path field without historical disturbance transfer. "
                 "The numerical reference is [TimePre v3 Table 2](https://arxiv.org/html/2511.18539v3#S4.T2). "
                 "Official windows were consulted while selecting candidates, so the official results describe the chosen configuration.",
                 "","## Earlier test panel and joint metrics","",
                 "| Dataset | Earlier exact CRPS gain | Official energy gain | Earlier energy gain |",
                 "|---|---:|---:|---:|"])
    for d in ordered:
        r=report[d]
        e=r["earlier_query_only"]["mean_exact_gain"]
        def es(panel):
            return gains(panel["full"]["mean"]["energy"],panel["query_only"]["mean"]["energy"])
        lines.append(f"| {d} | {e:+.2f}% | {es(r['official_joint']):+.2f}% | {es(r['earlier_joint']):+.2f}% |")
    lines.extend(["","Each column compares the complete model with the trace-matched receiver-only control. "
                   "Earlier labels lie before the official test panel and the earlier checkpoints are refit from scratch. "
                   "Temporal results vary by dataset and should be reported alongside the main benchmark.",
                 "","## Additional diagnostics","",
                 "The machine-readable summary includes marginal CRPS, energy, spatial and temporal variograms, central empirical coverage, "
                 "aggregate tail-event Brier scores and pairwise co-exceedance Brier scores. The event thresholds are computed on each training split. "
                 "Intervals use paired seed resampling and the same circular blocks of origins across seeds. Few independent origins on some "
                 "datasets limit interval precision.","",
                 "The known-law simulation isolates shared dynamics, absent overlap and a reversal of the future-only motion. "
                 "It assesses the transfer rule on constructed disturbances. The rotated-filter experiment perturbs direction at inference "
                 "while keeping each filter spectrum fixed. The retrained controls remain the primary mechanism comparisons.",""])
    lines.extend(["## Joint and tail diagnostics on the official panel","",
                  "Values are relative reductions against the receiver-only control. "
                  "Tail-event scores with very small denominators can have large relative changes. "
                  "The JSON report preserves the absolute scores.",
                  "", "| Dataset | Marginal CRPS | Energy | Temporal variogram | Spatial variogram | Brier at 95th percentile | Pairwise co-exceedance Brier |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    keys=("marginal_crps","energy","temporal_variogram","spatial_variogram","brier_95","joint_brier_90")
    for d in ordered:
        a=report[d]["official_joint"]["full"]["mean"]
        b=report[d]["official_joint"]["query_only"]["mean"]
        row=["n/a" if b[k]<=0. else f"{gains(a[k],b[k]):+.2f}%" for k in keys]
        lines.append("| "+d+" | "+" | ".join(row)+" |")
    lines.extend(["","## Exact aggregate uncertainty","",
                  "| Dataset | Official gain against receiver-only and block interval | Earlier gain and block interval |",
                  "|---|---:|---:|"])
    for d in ordered:
        official=report[d]["official_controls"]["query_only"]
        earlier=report[d]["earlier_query_only"]
        def style(item):
            lo,hi=item["interval"]
            return f"{item['mean_exact_gain']:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]"
        lines.append(f"| {d} | {style(official)} | {style(earlier)} |")
    lines.append("")
    (ROOT/"common-support-paper-report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--complete",action="store_true")
    summarize(parser.parse_args().complete)

