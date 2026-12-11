from __future__ import annotations

from pathlib import Path

import pandas as pd


AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def load_and_filter_dataset(path: str | Path, max_length: int = 15) -> pd.DataFrame:
    """Read the original TSV and reproduce the exact length-filtered row mapping."""
    data = pd.read_csv(path, sep="\t")
    required = {"Sequence", "Label", "Length"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    rows: list[dict] = []
    for original_id, row in enumerate(data.itertuples(index=False), start=1):
        sequence = str(row.Sequence).strip().upper()
        label = int(row.Label)
        length = int(row.Length)
        invalid = sorted(set(sequence) - AMINO_ACIDS)
        if not sequence or invalid:
            raise ValueError(f"Invalid amino-acid sequence at OriginalID={original_id}: {sequence!r}")
        if len(sequence) != length:
            raise ValueError(
                f"Length mismatch at OriginalID={original_id}: declared={length}, actual={len(sequence)}"
            )
        if label not in (0, 1):
            raise ValueError(f"Invalid label at OriginalID={original_id}: {label}")
        if length > max_length:
            continue
        row_id = len(rows)
        rows.append(
            {
                "Sequence": sequence,
                "Label": label,
                "Length": length,
                "ID": row_id,
                "Sequence_idx": row_id,
                "OriginalID": original_id,
            }
        )
    return pd.DataFrame(rows)
