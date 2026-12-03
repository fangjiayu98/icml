"""Audit documented training, validation, test, and archive cutoffs."""
import argparse
import json

import torch

from independent_innovation_law import benchmark,spec,streamed,CHART,patch
from run_common_support_paper import ROOT,Trial,read


def record(dataset,period):
    with patch.object(benchmark,"timepre_protocol",side_effect=spec), \
         patch("extended_transport_protocol.load_data",side_effect=streamed):
        ctx=benchmark.create_history(dataset,"cpu",period,CHART,"timepre")
    h,c=ctx.horizon,ctx.context
    assert int(ctx.observation_mask.sum())==ctx.contiguous_observed==h
    assert ctx.observation_mask[-h:].all() and not ctx.observation_mask[:-h].any()
    valid=ctx.validation_starts
    if valid is None:
        valid=torch.arange(ctx.end-c,ctx.data.shape[-1]-c-h+1,h)
    train=ctx.starts+c
    valid=valid+c
    test=torch.as_tensor(ctx.test_origins)
    assert int(train.max())+h<=int(ctx.end)<=int(valid.min())
    assert int(valid.max())+h<=int(test.min())
    assert int(ctx.archive.max())+h<=int(ctx.end)
    fit=ctx.data[:,:ctx.end]
    torch.testing.assert_close(ctx.center,fit.mean(-1),atol=1.e-5,rtol=1.e-5)
    init=read(Trial(dataset,"full",8011,period))
    assert init["test_origins"]==ctx.test_origins
    fit_end=int(ctx.end)
    return dict(horizon=h,context_tensor=c,visible=h,fit_end=fit_end,
                train_origins=[int(train.min()),int(train.max())],
                validation_origins=valid.tolist(),test_origins=ctx.test_origins,
                archive_first=int(ctx.archive.min()),archive_last=int(ctx.archive.max()),
                fit_scale_min=float(ctx.scale.min()),max_validation_label_exclusive=int(valid.max())+h)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset")
    a=parser.parse_args()
    torch.set_num_threads(1)
    panels={period:record(a.dataset,period) for period in (0,1)}
    assert max(panels[1]["test_origins"])+panels[1]["horizon"]<=min(panels[0]["test_origins"])
    where=ROOT/"common-support-pipeline-audit"
    where.mkdir(exist_ok=True)
    (where/f"{a.dataset}.json").write_text(json.dumps(panels,indent=2)+"\n")
    print(a.dataset,"separated past, archive, validation and test",flush=True)

