import numpy as np, pandas as pd
from scipy import stats
t = pd.concat([pd.read_csv(f"newdata/data_RNAseq_RTCGA_L978/{s}_df_covariates.csv") for s in ["train","val","test"]])
t = t[(t.cohort == "BRCA") & t.race.isin(["black","white"])]
genes = [c for c in t.columns if c.isdigit()]
X = np.log2(np.clip(t[genes].astype(float).values, 0, None) + 1); b = (t.race == "black").values
def d(a, c): return (a.mean(0) - c.mean(0)) / np.sqrt((a.var(0, ddof=1) + c.var(0, ddof=1)) / 2)
rng = np.random.default_rng(0); B, W = np.where(b)[0], np.where(~b)[0]
print("TCGA BRCA black/white:", len(B), len(W))
for nb, nw in [(30, 31), (96, 304)]:
    rs = []
    for _ in range(200):
        sb, sw = rng.choice(B, nb, replace=False), rng.choice(W, nw, replace=False)
        rb, rw = np.setdiff1d(B, sb), np.setdiff1d(W, sw)
        rs.append(stats.spearmanr(d(X[sb], X[sw]), d(X[rb], X[rw])).statistic)
    print(f"subsample {nb} vs {nw} against the rest of TCGA: Spearman {np.mean(rs):.2f} (5-95%: {np.percentile(rs,5):.2f}-{np.percentile(rs,95):.2f})")
