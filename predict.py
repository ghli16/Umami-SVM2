"""Predict CSV (Sequence column) or FASTA sequences using one or all five folds."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from bootstrap import ROOT, load_data
from model import UmamiSVM2, sequence_features, esm_embeddings

def read_sequences(path):
    if path.suffix.lower() in ('.fa','.fasta','.faa'):
        names=[];seq=[]
        for line in path.read_text().splitlines():
            line=line.strip()
            if not line:continue
            if line.startswith('>'):names.append(line[1:]);seq.append('')
            elif not seq:raise ValueError('FASTA must start with >header')
            else:seq[-1]+=line
        return pd.DataFrame({'ID':names,'Sequence':seq})
    return pd.read_csv(path)

def run(a):
    data=read_sequences(a.input)
    if 'Sequence' not in data:raise ValueError('Input CSV requires a Sequence column')
    sequences=data.Sequence.astype(str).str.strip().str.upper().tolist()
    vocabulary=json.loads((ROOT/'dataset/kmer_vocabulary.json').read_text())
    base=sequence_features(sequences,vocabulary)
    if a.esm_features:
        esm=np.load(a.esm_features,allow_pickle=False)
    elif a.esm_checkpoint:
        esm=esm_embeddings(sequences,a.esm_checkpoint,a.device)
    else:
        # Explicitly use sequence-matched embeddings, never positional matching.
        training=pd.read_csv(ROOT/'dataset/processed.tsv',sep='\t')
        lookup={s:i for i,s in enumerate(training.Sequence)}
        missing=[s for s in sequences if s not in lookup]
        if missing:raise ValueError('New sequences require --esm-checkpoint or --esm-features; large ESM2 weights are not bundled')
        cache=np.load(ROOT/'dataset/prepared_features/esm2_mean.npy')
        esm=cache[[lookup[s] for s in sequences]]
    known = set(pd.read_csv(ROOT / "dataset/processed.tsv", sep="\t").Sequence)
    if any(s in known for s in sequences):
        cached_sequences, _, cached_base, _ = load_data()
        indices = {s: i for i, s in enumerate(cached_sequences)}
        for i, sequence in enumerate(sequences):
            if sequence in indices:
                base[i] = cached_base[indices[sequence]]
    folds=range(1,6) if a.fold=='all' else [int(a.fold)]
    probs=[]
    for fold in folds:
        result=UmamiSVM2(a.model_dir,fold,a.device).predict_features(base,esm)
        probs.append(result.final_probability.to_numpy());data[f'fold{fold}_output']=probs[-1]
    data['final_probability']=np.mean(probs,axis=0)
    data['prediction']=(data.final_probability>=.5).astype(int)
    data['predicted_class']=np.where(data.prediction==1,'umami','non-umami')
    a.output.parent.mkdir(parents=True,exist_ok=True);data.to_csv(a.output,index=False)
    print(f'Saved {len(data)} predictions to {a.output}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,default=ROOT/'outputs/predictions.csv');p.add_argument('--model-dir',type=Path,default=ROOT/'umami_svm2.pt');p.add_argument('--fold',choices=['all','1','2','3','4','5'],default='all');p.add_argument('--esm-checkpoint',type=Path);p.add_argument('--esm-features',type=Path);p.add_argument('--device',default='cpu');a=p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):run(a)
