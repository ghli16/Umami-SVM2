## Umami-SVM2

Code and data for Umami-SVM2, a dual-branch model for umami peptide prediction using support vector machines, residual fusion, and logistic regression review.

### Datasets

- `dataset/processed.tsv` contains the 1,546 peptides from ummpep2024 used in this study. Labels 1 and 0 indicate umami and non-umami peptides, respectively.
- `dataset/prepared_features/` contains the cached input features. The code generates stratified five-fold splits from the supplied dataset order using random seed 42.

### Model

`umami_svm2.pt` contains five trained fold models in a single checkpoint. For prediction, the script averages the five models' scores. For cross-validation evaluation, each peptide is scored by the model from its corresponding held-out fold.

The checkpoint is included in the archive. If you obtained the code separately, place the checkpoint in the project root.

### Usage

#### Environment Requirements

The code was tested with Python 3.10.22, PyTorch 2.8.0, and scikit-learn 1.7.2. Install the required packages with:

```bash
python -m pip install -r requirements.txt
```

#### Training

```bash
python main.py --device auto --output-dir outputs/new_cv
```

#### Testing

```bash
python test.py
```

The test script loads the checkpoint and saves the held-out predictions and metrics to `outputs/verification/`.

#### Prediction

```bash
python predict.py --input examples/peptides.csv --output outputs/predictions.csv
```

Input can be a CSV file with a `Sequence` column or a FASTA file. Peptides must contain 1–15 standard amino acid residues. The example uses cached ESM2 embeddings. For new sequences, supply row-aligned embeddings of shape `[N, 1280]` with `--esm-features`, or install `requirements-esm.txt` and provide an external ESM2 t33-650M checkpoint with `--esm-checkpoint`. Embeddings are obtained by mean pooling layer 33 over residue tokens. The ESM2 pretrained checkpoint is distributed separately.

For a trusted official legacy ESM2 checkpoint, PyTorch 2.8 with fair-esm may require `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. For new sequences, the installed RDKit computes BertzCT, which differs from the values in the historical cache.

#### Contact

Please feel free to contact us if you need any help.
