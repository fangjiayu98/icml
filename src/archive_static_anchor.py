"""Build a fixed observed-history template from the fitting archive."""

import torch


def bind_static_anchor(model,context):
    positions=torch.linspace(0,len(context.archive)-1,32,device=context.archive.device).long().unique()
    times=context.reference_times[[0,1,7]]
    training_origins=context.archive[positions]
    assert int(training_origins[-1])+context.horizon<=context.end
    past=context.normalized.T[training_origins[:,None,None]+times]
    template=past.mean(0).permute(2,0,1)
    if context.observation_mask is not None:
        template=template*context.observation_mask[times+context.context]
    model.register_buffer("archive_static_anchor",template,persistent=False)
