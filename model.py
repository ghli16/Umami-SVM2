"""Load the five trained Umami-SVM2 folds; preserve original fusion/review arithmetic."""
from pathlib import Path
from io import BytesIO
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
import joblib
from bootstrap import ROOT, original, baseline, encoders, variant

@lru_cache(maxsize=1)
def load_ensemble(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


class UmamiSVM2:
    def __init__(self, model_dir=None, fold=1, device='cpu'):
        folder = Path(model_dir) if model_dir else ROOT / 'models'
        self.device = torch.device(device)
        self.fusion = original.CrossViewConflictNet().to(self.device)
        if model_dir is None or folder.is_file():
            ensemble_path = ROOT / "umami_svm2.pt" if model_dir is None else folder
            checkpoint = load_ensemble(ensemble_path)["folds"][fold]
            self.branch = joblib.load(BytesIO(checkpoint["branches"].numpy().tobytes()))
            self.review = joblib.load(BytesIO(checkpoint["review"].numpy().tobytes()))
            fusion_state = checkpoint["fusion"]
        else:
            self.branch = joblib.load(folder / f"fold{fold}_branches.joblib")
            self.review = joblib.load(folder / f"fold{fold}_negative_veto.joblib")
            fusion_state = torch.load(
                folder / f"fold{fold}_original_conflict_net.pt",
                map_location="cpu",
                weights_only=True,
            )
        self.fusion.load_state_dict(fusion_state)
        self.fusion.eval()

    def predict_features(self, raw_base, esm):
        raw_base = np.asarray(raw_base)
        esm = np.asarray(esm)
        if raw_base.shape != (len(esm), 6120) or esm.shape != (len(raw_base), 1280):
            raise ValueError('Expected aligned raw base [N,6120] and ESM2 [N,1280] arrays')
        if not np.isfinite(raw_base).all() or not np.isfinite(esm).all():
            raise ValueError('Features must be finite')
        idx = np.arange(len(raw_base))
        b = self.branch
        x = variant.transform_variant_base(raw_base, idx, 'drop_physicochemical', b['base_pca'])
        zb = b['base_svm'].decision_function(b['base_scaler'].transform(x)).astype(np.float32)
        ze = b['esm_svm'].decision_function(b['esm_scaler'].transform(esm[:, b['esm_columns']])).astype(np.float32)
        # Match original evaluation batch size; all inference is in eval mode.
        parts = []
        with torch.inference_mode():
            for start in range(0, len(zb), 128):
                parts.append(self.fusion(torch.as_tensor(zb[start:start+128], device=self.device), torch.as_tensor(ze[start:start+128], device=self.device)).cpu().numpy())
        fused = np.concatenate(parts)
        review = self.review
        q = np.zeros(len(idx))
        if not review.get('fallback', False):
            features = variant.make_assemble_veto_features('drop_physicochemical')(
                idx, zb, ze, fused, raw_base, esm, review['context'])
            from scipy.special import expit
            q = expit(review['model'].decision_function(review['feature_scaler'].transform(features)))
        final, candidates, blocked = baseline.apply_veto(zb, fused, q)
        return pd.DataFrame(dict(base_logit=zb, esm_logit=ze, fusion_output=fused,
                                 review_output=q, review_candidate=candidates,
                                 review_blocked=blocked, final_probability=final,
                                 prediction=(final >= .5).astype(int)))

def sequence_features(sequences, vocabulary):
    from src.rdkit_descriptors import compute_rdkit_descriptor_matrix
    from src.kmer_features import compute_kmer_count_matrix
    sequences = [str(s).strip().upper() for s in sequences]
    if not sequences or any(not 1 <= len(s) <= 15 or set(s) - encoders.STANDARD_AMINO_ACIDS for s in sequences):
        raise ValueError('Supply nonempty standard-amino-acid sequences of length 1-15')
    # The original intermediate 30-column block is unused by the final model.
    return np.column_stack([np.zeros((len(sequences), 30)),
        encoders.build_four_encoder_matrix(sequences),
        compute_rdkit_descriptor_matrix(sequences),
        compute_kmer_count_matrix(sequences, vocabulary=vocabulary)])

def esm_embeddings(sequences, checkpoint, device='cpu', batch_size=16):
    import esm
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'ESM2 checkpoint not found: {checkpoint}')
    net, alphabet = esm.pretrained.load_model_and_alphabet_local(str(checkpoint))
    net = net.eval().to(device)
    converter = alphabet.get_batch_converter()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start+batch_size]
            _, _, tokens = converter([(str(i), s) for i, s in enumerate(batch)])
            rep = net(tokens.to(device), repr_layers=[33], return_contacts=False)['representations'][33]
            rows.extend(rep[i, 1:len(s)+1].mean(0).cpu().numpy() for i, s in enumerate(batch))
    return np.asarray(rows, dtype=np.float32)
