"""Resolve bundled legacy modules and data without depending on the working directory."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'core'))
import fusion_training as original
import review_pipeline as baseline
import sequence_encoders as encoders
import base_feature_variants as variant
import cross_validation as final_model

original.ROOT = ROOT
encoders.SOURCE_DATASET_PATH = ROOT / 'vendor/proEsmUmami/dataset.py'

def load_data():
    return encoders.make_replacement_loader(
        baseline.load_inputs, encoders.load_four_encoder_source()
    )(ROOT / 'dataset/prepared_features')

# Original training expects data/processed.tsv. Redirect only its path resolver.
def input_paths(feature_dir=None):
    folder = Path(feature_dir) if feature_dir is not None else ROOT / 'dataset/prepared_features'
    return ROOT / 'dataset/processed.tsv', folder / 'no_esm_features.npy', folder / 'esm2_mean.npy'

original.resolve_input_paths = input_paths
