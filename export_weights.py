"""Reconstruct missing fold SVMs, verify original OOF scores, and serialize them."""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from bootstrap import ROOT, original, variant, load_data

def export(source, destination):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    sequences, labels, base, esm = load_data()
    ref = pd.read_csv(source / 'oof_diagnostics.csv').sort_values('sample_index')
    assert np.array_equal(ref.sample_index, np.arange(len(labels)))
    assert np.array_equal(ref.sequence, sequences) and np.array_equal(ref.label, labels)
    report = []
    for fold, (tr, te) in enumerate(original.build_outer_folds(labels), 1):
        print(f'Exporting fold {fold}: refit only missing branch estimators', flush=True)
        assert np.all(ref.iloc[te].fold == fold)
        seed = 42 + fold
        pca = variant.fit_variant_pca(base, tr, 'drop_physicochemical', seed, 512)
        x = variant.transform_variant_base(base, tr, 'drop_physicochemical', pca)
        scaler = StandardScaler()
        svm = SVC(C=2.0, kernel='rbf', gamma='scale', random_state=seed).fit(scaler.fit_transform(x), labels[tr])
        cols = original.select_feature_columns(esm[tr], labels[tr], 1024)
        escaler = StandardScaler()
        esvm = SVC(C=5.0, kernel='rbf', gamma='scale', random_state=seed).fit(escaler.fit_transform(esm[tr][:,cols]), labels[tr])
        xt = variant.transform_variant_base(base, te, 'drop_physicochemical', pca)
        zb = svm.decision_function(scaler.transform(xt)).astype(np.float32)
        ze = esvm.decision_function(escaler.transform(esm[te][:,cols])).astype(np.float32)
        errors = {name:float(np.max(np.abs(value-ref.iloc[te][name].to_numpy()))) for name,value in [('base_logit',zb),('esm_logit',ze)]}
        # Existing server reruns also differ slightly from archived logits.
        # Require tight score agreement; test.py separately checks every label.
        if max(errors.values()) > 1e-3:
            raise RuntimeError(f'Fold {fold} branch mismatch: {errors}')
        joblib.dump(dict(base_pca=pca,base_scaler=scaler,base_svm=svm,esm_columns=cols,
                         esm_scaler=escaler,esm_svm=esvm,train_indices=tr,test_indices=te,seed=seed),
                    destination/f'fold{fold}_branches.joblib',compress=3)
        for suffix in ['original_conflict_net.pt','negative_veto.joblib']:
            src = source/'models'/f'fold{fold}_{suffix}'
            dst = destination/f'fold{fold}_{suffix}'
            if src.resolve()!=dst.resolve(): shutil.copy2(src,dst)
        report.append(dict(fold=fold,max_abs_logit_error=errors))
    (destination/'export_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'reference_results');p.add_argument('--output',type=Path,default=ROOT/'models');a=p.parse_args()
    with threadpool_limits(limits=4):export(a.source,a.output)
