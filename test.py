"""Reload all fold weights and evaluate each sample only in its held-out fold."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from bootstrap import ROOT, original, load_data
from model import UmamiSVM2, sequence_features

def run(model_dir, reference, output):
    seq,y,base,esm=load_data()
    ref=pd.read_csv(reference/'oof_diagnostics.csv').sort_values('sample_index')
    vocabulary=json.loads((ROOT/'dataset/kmer_vocabulary.json').read_text())
    rebuilt=sequence_features(seq.tolist(),vocabulary)
    columns = np.r_[30:2891, 2892:6120]
    np.testing.assert_allclose(rebuilt[:,columns],base[:,columns],atol=1e-6,rtol=0)
    parts=[];metrics=[];errors=[]
    for fold,(tr,te) in enumerate(original.build_outer_folds(y),1):
        model=UmamiSVM2(model_dir,fold)
        np.testing.assert_array_equal(model.branch['train_indices'],tr)
        np.testing.assert_array_equal(model.branch['test_indices'],te)
        pred=model.predict_features(base[te],esm[te]);pred.insert(0,'sample_index',te);pred['sequence']=seq[te];pred['label']=y[te];pred['fold']=fold
        error=float(np.max(np.abs(pred.final_probability.to_numpy()-ref.iloc[te].final_probability.to_numpy())))
        assert error<1e-3,(fold,error)
        np.testing.assert_array_equal(pred.prediction,ref.iloc[te].prediction)
        parts.append(pred);metrics.append(dict(fold=fold,**original.compute_binary_metrics(y[te],pred.final_probability.to_numpy())));errors.append(error)
    output.mkdir(parents=True,exist_ok=True)
    pd.concat(parts).sort_values('sample_index').to_csv(output/'oof_predictions.csv',index=False)
    frame=pd.DataFrame(metrics);frame.to_csv(output/'fold_metrics.csv',index=False)
    print(frame[['ACC','AUC','F1','MCC','TPR','TNR']].agg(['mean','std']).T)
    (output/'validation.json').write_text(json.dumps(dict(rows=len(y),folds=5,max_output_errors=errors,all_labels_match=True,sequence_features_match_except_bertzct=True),indent=2))
    print('PASS: loaded weights reproduce all held-out labels; all recomputed features except BertzCT match the cache.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,default=ROOT/'umami_svm2.pt');p.add_argument('--reference',type=Path,default=ROOT/'reference_results');p.add_argument('--output',type=Path,default=ROOT/'outputs/verification');a=p.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):run(a.model_dir,a.reference,a.output)
