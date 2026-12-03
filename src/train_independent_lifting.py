"""From-scratch matched comparison of the independent lifting generator."""
from independent_innovation_law import (argparse,json,HERE,benchmark,spec,streamed,CHART,
                                       pair_scores,evaluate,patch,torch,np)
from independent_lifting_law import DelayInnovationLaw

def fit(dataset,seed,arm,epochs,model_type=DelayInnovationLaw,output_name="independent-lifting-law",earlier=0, freeze_test_origin=False):
    def create(channels,horizon,chart):
        return model_type(channels,horizon,chart,arm)
    with patch.object(benchmark,'create_model',create),patch.object(benchmark,'timepre_protocol',side_effect=spec), \
            patch('extended_transport_protocol.load_data',side_effect=streamed):
        model,ctx,selected,validation=benchmark.train(
            dataset,seed,earlier,CHART,epochs,microbatch=2,observation='timepre',
            device='cuda',transport_rule='archive-translate',ablation='calendar')
    model.eval()
    inference_model=model
    if freeze_test_origin:
        fixed_origin=int(min(ctx.test_origins))
        assert not len(ctx.archive) or int(ctx.archive.max())+ctx.horizon<=fixed_origin
        class FixedTestOrigin(torch.nn.Module):
            def forward(self,x,t,context):
                return model(x,torch.full_like(t,fixed_origin),context)
        inference_model=FixedTestOrigin().eval()
    meter=[]
    with torch.inference_mode():
        for origin,block in zip(ctx.test_origins,ctx.blocks,strict=True):
            x=(block[None,:,:ctx.context]-ctx.center[:,None])/ctx.scale[:,None]
            distribution,p=inference_model(x,torch.as_tensor([origin],device=ctx.device),ctx)
            assert distribution.shape[2]==16 and torch.isfinite(distribution).all()
            meter.append(pair_scores(distribution,block[:,ctx.context:],p.double(),ctx.scale,ctx.level))
        report=evaluate(inference_model,ctx,seed,np.arange(1,20)/20.,1000)
    norm=float(ctx.blocks[:,:,ctx.context:].sum(1,dtype=torch.double).abs().mean()/ctx.level)
    result={'fixed_test_origin':freeze_test_origin,'selected_epoch':selected,'validation':validation,'budgets':epochs,
            'params':sum(x.numel() for x in model.parameters()),
            'exact':float(np.mean([r[0] for r in meter])/norm),
            'marginal':float(np.mean([r[1] for r in meter])),
            'test_origins':ctx.test_origins,'per_origin_exact':[r[0] for r in meter],
            'official':report['iid1000']}
    output=HERE/output_name
    output.mkdir(exist_ok=True)
    where=output/f'{dataset}-{arm}-{seed}'
    where.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},where.with_suffix('.pt'))
    print(dataset,seed,arm,result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('arm',choices=('lifting_flow','lifting_single_delay','lifting_memoryless'))
    p.add_argument('seed',type=int)
    p.add_argument('--epochs',type=int,default=12)
    args=p.parse_args()
    torch.set_num_threads(1)
    fit(args.dataset,args.seed,args.arm,args.epochs)

