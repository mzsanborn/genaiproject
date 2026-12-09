#!/usr/bin/env python3
"""
Switch the TCGA tissue-conditioned models to one-hot cancer cohort (33 classes).

Usage (from the repo root):  python apply_cancer_conditioning.py [path/to/src/generation/ddim]

Each edit is a literal find-and-replace. If the expected text isn't found exactly once,
the script stops WITHOUT writing that file and tells you which edit failed.
Line endings (LF or CRLF) are preserved.
"""
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "src/generation/ddim")

UTILS_EDITS = [
    ("from src.generation.ddim.covariates import encode_covariates\n",
     "from src.generation.ddim.covariates import encode_covariates, CANCER_COHORTS\n"),

    ("def process_tcga_data(test:bool=False, landmark:bool=False, split:str=None):\n",
     "def process_tcga_data(test:bool=False, landmark:bool=False, split:str=None, label:str=\"tissue\"):\n"),

    ("        split (str): 'train', 'val' or 'test'\n    Returns:\n        tuple of processed genes (tensor), processed numerical covariates (tensor), categorical covariates (tensor)\n    \"\"\"\n    df_tcga = load_tcga(test, split=split)\n    df_tcga = clean_data(df_tcga, keep_cols = ['age','gender','cancer', 'tissue_type'])\n",
     "        split (str): 'train', 'val' or 'test'\n"
     "        label (str): which one-hot label to return as categorical covariates:\n"
     "                     'tissue' (24 tissues, original) or 'cancer' (33 TCGA cohorts, as in covariates.py)\n"
     "    Returns:\n        tuple of processed genes (tensor), processed numerical covariates (tensor), categorical covariates (tensor)\n    \"\"\"\n"
     "    assert label in (\"tissue\", \"cancer\"), label\n"
     "    df_tcga = load_tcga(test, split=split)\n"
     "    keep = ['age','gender','cancer', 'tissue_type'] + (['cohort'] if label == \"cancer\" else [])\n"
     "    df_tcga = clean_data(df_tcga, keep_cols = keep)\n"),

    ("    # One-hot tissue types\n"
     "    Tissue_Encoder = OneHotEncoder(handle_unknown='ignore') # Init encoder\n"
     "    Tissue_Encoder.fit(np.unique(TCGA_TISSUES).reshape(-1,1))\n"
     "\n"
     "    categorical_covs = df_tcga['tissue_type'].to_numpy()\n",
     "    # One-hot label: tissue type (24 classes) or cancer cohort (33 classes)\n"
     "    if label == \"cancer\":\n"
     "        classes, label_col = CANCER_COHORTS, 'cohort'\n"
     "    else:\n"
     "        classes, label_col = np.unique(TCGA_TISSUES), 'tissue_type'\n"
     "    Label_Encoder = OneHotEncoder(handle_unknown='error') # Init encoder\n"
     "    Label_Encoder.fit(np.array(classes).reshape(-1,1))\n"
     "\n"
     "    categorical_covs = df_tcga[label_col].to_numpy()\n"),

    ("    categorical_covs = Tissue_Encoder.transform(X = categorical_covs)\n    print(categorical_covs.shape)\n    categorical_covs = categorical_covs.astype(int)\n\n    true = df_tcga.drop(columns = ['age','gender','cancer','tissue_type'])\n",
     "    categorical_covs = Label_Encoder.transform(X = categorical_covs)\n    print(categorical_covs.shape)\n    categorical_covs = categorical_covs.astype(int)\n\n    true = df_tcga.drop(columns = [c for c in ['age','gender','cancer','tissue_type','cohort'] if c in df_tcga.columns])\n"),

    ("    if conditioning == \"tissue\":\n"
     "        X_train, _, y_train = process_tcga_data(landmark=True, split=\"train\")\n"
     "        X_test, _, y_test = process_tcga_data(landmark=True, split=eval_split)\n",
     "    if conditioning in (\"tissue\", \"cancer\"):\n"
     "        X_train, _, y_train = process_tcga_data(landmark=True, split=\"train\", label=conditioning)\n"
     "        X_test, _, y_test = process_tcga_data(landmark=True, split=eval_split, label=conditioning)\n"),

    ("        conditioning (str): 'tissue' (baseline: one-hot tissue labels) or",
     "        conditioning (str): 'tissue' (baseline: one-hot tissue labels), 'cancer' (one-hot TCGA cohort, 33 classes) or"),
]

# YAML: regex edits on single lines, keeping indentation
YAML_EDITS = [
    (r'^(\s*conditioning:) "tissue".*$', r'\1 "cancer" # one-hot TCGA cohort (33 classes; was "tissue", 24 classes)'),
    (r'^(\s*num_classes:) 24.*$', r'\1 33 # number of conditioning classes (TCGA cohorts; was 24 tissues)'),
]


def read(path):
    raw = path.read_bytes().decode("utf-8")
    crlf = "\r\n" in raw
    return raw.replace("\r\n", "\n"), crlf


def write(path, text, crlf):
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


ok = True

# --- utils.py
p = root / "datasets" / "utils.py"
text, crlf = read(p)
failed = False
for i, (old, new) in enumerate(UTILS_EDITS, 1):
    n = text.count(old)
    if n != 1:
        print(f"[FAIL] datasets/utils.py edit {i}: expected text found {n} times (need exactly 1)")
        failed = True
    else:
        text = text.replace(old, new)
if failed:
    ok = False
else:
    write(p, text, crlf)
    print("[ok]   datasets/utils.py")

# --- yaml configs
for name in ("tcga_landmark_ddim_baseline.yml", "tcga_landmark_ddim_tissue_cfg.yml"):
    p = root / "configs" / name
    text, crlf = read(p)
    failed = False
    for pat, rep in YAML_EDITS:
        text, n = re.subn(pat, rep, text, flags=re.M)
        if n != 1:
            print(f"[FAIL] configs/{name}: pattern {pat!r} matched {n} lines (need exactly 1)")
            failed = True
    if failed:
        ok = False
    else:
        write(p, text, crlf)
        print(f"[ok]   configs/{name}")

sys.exit(0 if ok else 1)
