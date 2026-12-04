"""
Slim the full TCGA train/test CSVs (written by processing.py) down to the
metadata columns + the 978 landmark genes, keeping the same schema and file
names so the DDIM loader (load_tcga) works unchanged.

Why: the full CSVs are several GB each (~20.5k gene columns). The DDIM
training path only uses the 978 landmark genes, but load_tcga reads the whole
file with pandas first, which can crash a small-RAM machine such as Colab.

Usage (run from the repo root):
    python newdata/make_landmark_subset.py
    python newdata/make_landmark_subset.py --src newdata/data_RNAseq_RTCGA \
        --out newdata/data_RNAseq_RTCGA_L978 \
        --landmarks data/tcga_union_978landmark_genes.csv

The full CSVs are read in chunks, so peak memory stays small.
The output files are uncompressed and named exactly:
    train_df_covariates.csv
    test_df_covariates.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

META_COLS = [
    "full_barcode", "reduced_barcode", "tissue_type", "cancer_type",
    "cohort", "cancer", "barcode", "gender", "age",
]
SPLITS = ["train", "test"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="newdata/data_RNAseq_RTCGA",
                   help="folder holding the full train/test CSVs")
    p.add_argument("--out", default="newdata/data_RNAseq_RTCGA_L978",
                   help="folder to write the landmark-only CSVs to")
    p.add_argument("--landmarks", default="data/tcga_union_978landmark_genes.csv",
                   help="CSV with a 'genes_ids' column of Entrez IDs")
    p.add_argument("--chunksize", type=int, default=500,
                   help="rows per chunk when reading the full CSV")
    return p.parse_args()


def load_landmarks(path):
    lm = pd.read_csv(path, dtype=str)["genes_ids"].tolist()
    if len(set(lm)) != len(lm):
        sys.exit(f"Landmark list has duplicate IDs: {path}")
    return lm


def slim_one(src_file, out_file, landmarks, chunksize):
    # Read only the header first, to validate columns cheaply.
    header = pd.read_csv(src_file, nrows=0).columns.tolist()
    missing_meta = [c for c in META_COLS if c not in header]
    missing_genes = [g for g in landmarks if g not in header]
    if missing_meta:
        sys.exit(f"{src_file.name}: missing metadata columns {missing_meta}")
    if missing_genes:
        sys.exit(f"{src_file.name}: {len(missing_genes)} landmark genes missing, "
                 f"e.g. {missing_genes[:10]}")

    keep = META_COLS + landmarks
    dtypes = {g: "float32" for g in landmarks}

    n_rows = 0
    first = True
    for chunk in pd.read_csv(src_file, usecols=keep, dtype=dtypes, chunksize=chunksize):
        chunk = chunk[keep]                       # fixed column order
        chunk.to_csv(out_file, mode="w" if first else "a", header=first,
                     index=False, float_format="%.6g")
        first = False
        n_rows += len(chunk)
    return n_rows


def verify(out_file, landmarks, expected_rows):
    df = pd.read_csv(out_file)
    assert len(df) == expected_rows, f"{out_file.name}: row count changed"
    gene_cols = [c for c in df.columns if c.isdigit()]
    assert gene_cols == landmarks, f"{out_file.name}: gene columns/order differ from landmark list"
    assert df[gene_cols].notna().all().all(), f"{out_file.name}: NaNs in gene columns"
    assert set(df["cancer"].unique()) <= {0, 1}
    assert set(df["gender"].unique()) <= {0.0, 1.0}
    return df


def main():
    args = parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    landmarks = load_landmarks(args.landmarks)
    print(f"{len(landmarks)} landmark genes loaded")

    for split in SPLITS:
        src_file = src / f"{split}_df_covariates.csv"
        out_file = out / f"{split}_df_covariates.csv"
        if not src_file.exists():
            sys.exit(f"Not found: {src_file}")

        print(f"[{split}] slimming {src_file} ...")
        n = slim_one(src_file, out_file, landmarks, args.chunksize)
        df = verify(out_file, landmarks, n)
        size_mb = out_file.stat().st_size / 1e6
        print(f"[{split}] {n} rows, {df.shape[1]} columns, {size_mb:.0f} MB -> {out_file}")
        print(df["tissue_type"].value_counts().sort_index().to_string())

    print("\nDone. Copy the two files into newdata/data_RNAseq_RTCGA/ "
          "(or wherever load_tcga reads from) on the training machine.")


if __name__ == "__main__":
    main()
