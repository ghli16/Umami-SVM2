"""Run the unchanged final cross_validation five-fold pipeline; export loadable weights."""
import argparse
from pathlib import Path
from threadpoolctl import threadpool_limits
import torch
from bootstrap import ROOT, final_model, load_data
from export_weights import export

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/training');p.add_argument('--device',default='auto');p.add_argument('--check-only',action='store_true');p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    torch.set_num_threads(a.threads)
    with threadpool_limits(limits=a.threads):
        if a.check_only:
            s,y,b,e=load_data();assert b.shape==(1546,6120) and e.shape==(1546,1280);print('PASS: data and encoders load; no training started.')
        else:
            if a.output_dir.exists():p.error('Output exists; choose a new --output-dir to preserve previous results')
            final_model.run(a.output_dir,a.device,ROOT/'dataset/prepared_features')
            export(a.output_dir,a.output_dir/'models')
