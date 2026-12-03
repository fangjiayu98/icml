"""Evaluate the locked joint forecasts, coverage and tail events without refitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import time

from run_common_support_paper import ARMS, ORDER, SEEDS, Trial, read, verify_sources
from run_single_seed_screen import ENV, PYTHON, RELEASE, ROOT

DEST = ROOT / "common-support-paper-scores"


def score_group(dataset,seed,period):
    import torch
    from common_support_law import CommonSupportLaw
    from common_support_validation import SupportControl
    from independent_innovation_law import benchmark, spec, streamed, CHART, patch
    from proper_joint_audit import metrics

    torch.set_num_threads(1)
    with patch.object(benchmark,"timepre_protocol",side_effect=spec), \
         patch("extended_transport_protocol.load_data",side_effect=streamed):
        ctx = benchmark.create_history(dataset,"cpu",period,CHART,"timepre")
    assert ctx.contiguous_observed==ctx.horizon
    cutoff=min(ctx.test_origins)
    if len(ctx.archive):
        assert int(ctx.archive.max())+ctx.horizon<=cutoff
    origin=torch.tensor([cutoff])
    rng=torch.Generator().manual_seed(76215)
    links=torch.randint(len(ctx.scale),(2,min(1024,max(2,4*len(ctx.scale)))),generator=rng)
    with torch.inference_mode():
        fitting=ctx.data[:,:ctx.end].double()
        summed=fitting.sum(0)
        thresholds=torch.quantile(summed,torch.tensor([.90,.95],dtype=torch.double))
        extreme=torch.quantile(fitting,0.90,dim=-1)
        labels=("marginal_crps","energy","temporal_variogram","spatial_variogram",
                "coverage_50","coverage_80","coverage_90","brier_90","brier_95","joint_brier_90")
        for arm in arms(period):
            trial=Trial(dataset,arm,seed,period)
            info=read(trial)
            assert info and info["test_origins"]==ctx.test_origins
            model_type=CommonSupportLaw if arm=="full" else SupportControl
            model=model_type(len(ctx.scale),ctx.horizon,CHART,arm).eval()
            model.load_state_dict(torch.load(trial.path.with_suffix(".pt"),map_location="cpu",weights_only=True))
            entries=[]
            for i,b in enumerate(ctx.blocks):
                x=(b[None,:,:ctx.context]-ctx.center[:,None])/ctx.scale[:,None]
                samples,probability=model(x,origin,ctx)
                if i==0:
                    older=x.clone()
                    older[...,:-ctx.horizon]=321.
                    changed,changed_p=model(older,origin,ctx)
                    torch.testing.assert_close(changed,samples,atol=0.,rtol=0.)
                    torch.testing.assert_close(changed_p,probability,atol=0.,rtol=0.)
                path,p=samples[0].double(),probability[0].double()
                assert path.shape[1]==16 and torch.isfinite(path).all()
                torch.testing.assert_close(p.sum(),torch.tensor(1.,dtype=torch.double))
                truth=b[:,ctx.context:].double()
                basic=metrics(path,p,truth,ctx,links)
                quantiles=torch.quantile(path,torch.tensor([.25,.75,.10,.90,.05,.95],dtype=torch.double),dim=1)
                coverage=((truth[None]>=quantiles[::2]) & (truth[None]<=quantiles[1::2])).double().mean((1,2))
                aggregate=path.sum(0)
                pre=(p[None,:,None]*(aggregate[None]>thresholds[:,None,None])).sum(1)
                event=(truth.sum(0)>thresholds[:,None]).double()
                brier=(pre-event).square().mean(-1)
                exceed=path>extreme[:,None,None]
                target_exceed=truth>extreme[:,None]
                i0,i1=links
                joint=(p[None,:,None]*(exceed[i0]&exceed[i1])).sum(1)
                joint_truth=(target_exceed[i0]&target_exceed[i1]).double()
                entries.append(basic+coverage.tolist()+brier.tolist()+[float((joint-joint_truth).square().mean())])
            report=dict(metrics=labels,origins=ctx.test_origins,values=entries)
            target=DEST/f"{period}-{dataset}-{arm}-{seed}.json"
            draft=target.with_suffix(".tmp")
            draft.write_text(json.dumps(report,indent=2)+"\n")
            draft.replace(target)
            print(period,dataset,seed,arm,"scored",flush=True)


def arms(period):
    return ("full","query_only") if period else ARMS


def ready(group):
    dataset,seed,period=group
    return all(read(Trial(dataset,arm,seed,period)) for arm in arms(period))


def done(group):
    dataset,seed,period=group
    return all((DEST/f"{period}-{dataset}-{arm}-{seed}.json").is_file() for arm in arms(period))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--group",nargs=3)
    args=parser.parse_args()
    verify_sources()
    DEST.mkdir(exist_ok=True)
    if args.group:
        dataset,seed,period=args.group
        score_group(dataset,int(seed),int(period))
        return
    groups=[(d,s,t) for t in (0,1) for d in ORDER for s in SEEDS]
    deadline=time.monotonic()+4*3600
    with ThreadPoolExecutor(max_workers=4) as pool:
        while not all(map(done,groups)):
            queued=[g for g in groups if not done(g) and ready(g)]
            for job in pool.map(lambda g:subprocess.run([PYTHON,__file__,"--group",g[0],str(g[1]),str(g[2])],
                                                        cwd=RELEASE,env=ENV,check=True),queued):
                pass
            if time.monotonic()>deadline:
                raise RuntimeError("Waiting for trained checkpoints timed out.")
            time.sleep(15.)
    print("All assessment groups complete.",flush=True)


if __name__=="__main__":
    main()

