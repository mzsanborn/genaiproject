"""
Fix 1 test (2026-12-01): limit the predicted clean profile during DDIM sampling, no retraining.
Usage: python results/lacan_architecture/sampling_limits_test.py <repo> cfg_A1 cfg_A2
Expects checkpoints at genaiproject_runs/diagnostics/<run>/logs/tcga/{ckpt.pth,config.yml}
(copied from the Drive backups). Writes results/lacan_architecture/sampling_limits.csv.
"""
import os, sys, yaml, numpy as np, torch
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
from src.generation.ddim.runners.diffusion import get_beta_schedule, build_model
from src.generation.ddim.models.ema import EMAHelper
from src.generation.ddim.models.diffusion_cfg import CFGWrapper
from src.generation.ddim.functions.denoising import generalized_steps
from src.generation.ddim.datasets.utils import get_tcga_datasets
from src.metrics.frechet import calculate_fid
from src.metrics.precision_recall import compute_prdc
from src.metrics.correlation_score import gamma_coeff_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

N, dev = 2048, "cuda"
rows = []
runs = sys.argv[2:]
tr, va = get_tcga_datasets("standard", conditioning="covariates", eval_split="val")
_, te = get_tcga_datasets("standard", conditioning="covariates", eval_split="test")
Xtr, ytr = tr.tensors; Xho = np.vstack([va.tensors[0].numpy(), te.tensors[0].numpy()])
real = Xtr.numpy()
sc = StandardScaler().fit(real); pca = PCA(50, random_state=0).fit(sc.transform(real)); P = lambda X: pca.transform(sc.transform(X))
Pho = P(Xho)
rs = np.random.default_rng(0).choice(len(real), N, replace=False)
print(f"reference: real-vs-real Frechet (train vs new patients) {calculate_fid(P(real), Pho):.2f}; "
      f"real spread {real.std():.3f}; per-sample std of real profiles: median {np.median(real.std(1)):.3f}, "
      f"95th pct {np.quantile(real.std(1), 0.95):.3f}")

variants = [("none", {}), ("clip 4", {"x0_clip": 4.0}), ("clip 3", {"x0_clip": 3.0}),
            ("cap 1.2", {"x0_std_cap": 1.2}), ("cap 1.0", {"x0_std_cap": 1.0}),
            ("cap 1.2 + clip 4", {"x0_std_cap": 1.2, "x0_clip": 4.0})]
for run in runs:
    d = f"c:/Users/Emma/Courses/10723/genaiproject_runs/diagnostics/{run}/logs/tcga"
    cfg = yaml.unsafe_load(open(f"{d}/config.yml"))
    st = torch.load(f"{d}/ckpt.pth", map_location=dev, weights_only=False)
    m = build_model(cfg).to(dev); m.load_state_dict(st[0])
    e = EMAHelper(cfg.model.ema_rate); e.register(m); e.load_state_dict(st[-1]); e.ema(m); m.eval()
    net = CFGWrapper(m, {})
    b = torch.from_numpy(get_beta_schedule(cfg.diffusion.beta_schedule, beta_start=cfg.diffusion.beta_start,
                                           beta_end=cfg.diffusion.beta_end, num_diffusion_timesteps=1000)).float().to(dev)
    y = ytr[:N].to(dev)
    print(f"\n=== {run} (width {cfg.model.d_layers}), {N} samples, 100 DDIM steps")
    print(f"{'variant':<18}{'eta':>4}{'spread':>8}{'Frechet vs new':>16}{'corr':>7}{'prec':>7}{'recall':>8}{'dens':>7}{'cov':>7}")
    for name, kw in variants:
        for eta in (0.0, 1.0):
            torch.manual_seed(0)
            xs, _ = generalized_steps(torch.randn(N, 978, device=dev), range(0, 1000, 10), net, b, y=y, eta=eta, **kw)
            g = xs[-1].float().cpu().numpy()
            if not np.isfinite(g).all():
                print(f"{name:<18}{eta:>4.0f}  non-finite samples"); continue
            fd = calculate_fid(P(g), Pho)
            corr = gamma_coeff_score(real[:N], g)
            p, r, dn, cv = compute_prdc(real[rs], g, 10)
            print(f"{name:<18}{eta:>4.0f}{g.std():>8.3f}{fd:>16.2f}{corr:>7.3f}{p:>7.3f}{r:>8.3f}{dn:>7.3f}{cv:>7.3f}")
            rows.append(dict(run=run, variant=name, eta=eta, spread=float(g.std()), frechet_pca50_vs_new=fd,
                             correlation_score=corr, precision=p, recall=r, density=dn, coverage=cv))

import pandas as pd
pd.DataFrame(rows).to_csv("results/lacan_architecture/sampling_limits.csv", index=False)
print("saved results/lacan_architecture/sampling_limits.csv")
