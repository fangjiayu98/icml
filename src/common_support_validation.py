"""Equal-budget controls for the frozen, qualified full generator."""
import argparse
import torch

from common_support_law import CommonSupportLaw,common_support,reduced_filter,symmetric_sqrt
from train_independent_lifting import fit


class SupportControl(CommonSupportLaw):
    def __init__(self,channels,horizon,chart,arm):
        super().__init__(channels,horizon,chart,arm)
        self.control=arm

    def transport_filter(self,receiver,donors):
        q,actual=common_support(receiver,donors)
        magnitude=actual.diagonal(dim1=-2,dim2=-1).sum(-1)
        width=actual.size(-1)
        if self.control=='isotropic':
            identity=torch.eye(width,device=actual.device,dtype=actual.dtype)
            return q,(magnitude/width)[...,None,None]*identity
        _,query_filter=reduced_filter(receiver)
        matrix=symmetric_sqrt(query_filter)
        trace=matrix.diagonal(dim1=-2,dim2=-1).sum(-1)
        return q,matrix[:,None]*(magnitude/trace[:,None].clamp_min(1.e-8))[...,None,None]

    def combine_latent(self,reference,donor,p,query,old,origins,context):
        if self.control=='local_only':
            return reference
        return super().combine_latent(reference,donor,p,query,old,origins,context)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=('wiki','taxi','traffic','electricity','solar','exchange'))
    parser.add_argument('arm',choices=('isotropic','query_only','local_only'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    fit(args.dataset,8011,args.arm,24,model_type=SupportControl,freeze_test_origin=True,
        output_name='common-support-validation')

