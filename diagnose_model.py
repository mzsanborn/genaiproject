"""
Why are a model's samples too spread out? Diagnostics for one trained checkpoint (run on Colab GPU).

  A. Error by noise level. For timesteps t from 0 (almost clean) to 999 (pure noise), on real
     training and validation patients (EMA weights, eval mode, given conditioning):
       eps_mse  per-gene MSE of the predicted noise (the training objective)
       x0_mse   per-gene MSE of the clean profile implied by that prediction,
                x0_hat = (x_t - sqrt(1-abar_t) * eps_hat) / sqrt(abar_t)
                (real data has per-gene variance 1 under standard scaling, so x0_mse ~ 1
                means "no better than predicting the mean")
     A large train/val gap at some t = memorisation there; a large x0_mse at small t = the final
     denoising steps (which set the samples' fine structure and spread) are inaccurate.

  B. Sampler sweep. Generate N samples (conditioned on the first N training patients) with
     DDIM steps in {50, 100, 250, 1000} and eta in {0 (deterministic), 1 (DDPM-like noise)}.
     Reports spread (std; real data = 1.0 under standard scaling), mean error of per-gene means,
     and share of values with |x| > 5. If more steps or eta=1 fix the spread, the sampler
     settings are the problem, not the model.

  C. Spread along one 100-step DDIM trajectory: std of x_t and of the predicted clean profile
     x0_hat at each step, to see where the spread blows up.

Usage on Colab:
  python diagnose_model.py --model cfg_A1 --from_backup genaiproject_backups_standard
  python diagnose_model.py --run /content/runs/cfg_A1
Prints tables; saves diagnostics.csv in the run folder (and uploads it next to the backup).
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch
import yaml
from torch.cuda.amp import autocast

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from src.generation.ddim.runners.diffusion import get_beta_schedule, build_model, is_cfg  # noqa: E402
from src.generation.ddim.models.ema import EMAHelper  # noqa: E402
from src.generation.ddim.functions.denoising import generalized_steps  # noqa: E402
from src.generation.ddim.datasets.utils import get_tcga_datasets  # noqa: E402

T_POINTS = [0, 5, 10, 25, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 999]


def fetch(model, backup_root, dest):
    from src.generation.ddim.remote_backup import make_backend
    be = make_backend("drive", f"{backup_root}/{model}")
    for rel in ["logs/tcga/config.yml", "logs/tcga/ckpt.pth"]:
        if not be.download(rel, os.path.join(dest, rel)):
            raise FileNotFoundError(f"{rel} not found in My Drive/{backup_root}/{model}")
    print(f"downloaded config + checkpoint from My Drive/{backup_root}/{model}")
    return be


@torch.no_grad()
def error_by_t(model, X, y, abar, device, draws=4, bs=1024, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for t in T_POINTS:
        eps_se = x0_se = 0.0; n = 0
        a = abar[t]
        for _ in range(draws):
            e = torch.randn(X.shape, generator=g)
            for i in range(0, len(X), bs):
                x0, yy, ee = X[i:i + bs].to(device), y[i:i + bs].to(device), e[i:i + bs].to(device)
                xt = x0 * a.sqrt() + ee * (1 - a).sqrt()
                tt = torch.full((len(x0),), float(t), device=device)
                with autocast():
                    eh = model(xt, tt, yy).float()
                x0h = (xt - (1 - a).sqrt() * eh) / a.sqrt()
                eps_se += (ee - eh).square().mean(1).sum().item()
                x0_se += (x0 - x0h).square().mean(1).sum().item()
                n += len(x0)
        out[t] = (eps_se / n, x0_se / n)
    return out


@torch.no_grad()
def sample(model, betas, y, n_steps, eta, device, seed=0, keep_traj=False):
    torch.manual_seed(seed)
    x = torch.randn(len(y), 978, device=device)
    seq = range(0, len(betas), len(betas) // n_steps)
    xs, x0s = generalized_steps(x, seq, model, betas, y=y.to(device), eta=eta)
    final = xs[-1].float().cpu().numpy()
    if keep_traj:
        return final, [v.float().cpu().numpy() for v in xs], [v.float().cpu().numpy() for v in x0s], list(reversed(list(seq)))
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run"); ap.add_argument("--model"); ap.add_argument("--from_backup")
    ap.add_argument("--n", type=int, default=1024, help="samples per sampler setting")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    backend = None
    if args.from_backup:
        assert args.model, "--model is required with --from_backup"
        args.run = args.run or f"/content/diagnostics/{args.model}"
        backend = fetch(args.model, args.from_backup, args.run)
    assert args.run
    name = args.model or os.path.basename(os.path.normpath(args.run))
    dev = args.device

    cfg = yaml.unsafe_load(open(os.path.join(args.run, "logs", "tcga", "config.yml")))
    cond = getattr(cfg.data, "conditioning", "tissue")
    states = torch.load(os.path.join(args.run, "logs", "tcga", "ckpt.pth"), map_location=dev, weights_only=False)
    model = build_model(cfg).to(dev); model.load_state_dict(states[0])
    if cfg.model.ema:
        ema = EMAHelper(cfg.model.ema_rate); ema.register(model); ema.load_state_dict(states[-1]); ema.ema(model)
    model.eval()
    if is_cfg(cfg):  # plain conditional sampling (no guidance) for the diagnostics
        from src.generation.ddim.models.diffusion_cfg import CFGWrapper
        model = CFGWrapper(model, {})
    betas = torch.from_numpy(get_beta_schedule(cfg.diffusion.beta_schedule, beta_start=cfg.diffusion.beta_start,
                                               beta_end=cfg.diffusion.beta_end,
                                               num_diffusion_timesteps=cfg.diffusion.num_diffusion_timesteps)).float().to(dev)
    abar = (1 - betas).cumprod(0).cpu()
    tr, va = get_tcga_datasets(cfg.data.scaler_type, conditioning=cond, eval_split="val")
    Xtr, ytr = tr.tensors; Xva, yva = va.tensors
    sub = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:len(Xva)]
    real = Xtr.numpy()
    print(f"\n=== {name}: step {states[3]}, {cond}-conditioned, {cfg.data.scaler_type} scaling, "
          f"width {cfg.model.d_layers}, dropout {cfg.model.dropout} | real data std {real.std():.3f}")
    rows = []
    add = lambda part, **kv: rows.append({"model": name, "part": part, **kv})

    # A
    t0 = time.time()
    e_tr = error_by_t(model.model if hasattr(model, "model") else model, Xtr[sub], ytr[sub], abar, dev)
    e_va = error_by_t(model.model if hasattr(model, "model") else model, Xva, yva, abar, dev)
    print(f"\nA. error by noise level (per gene; x0_mse ~1 = no better than the mean)  [{time.time() - t0:.0f}s]")
    print(f"{'t':>5}{'sqrt(abar)':>11}{'eps_mse train':>15}{'eps_mse val':>13}{'x0_mse train':>14}{'x0_mse val':>12}")
    for t in T_POINTS:
        (et, xt_), (ev, xv) = e_tr[t], e_va[t]
        print(f"{t:>5}{abar[t].sqrt().item():>11.4f}{et:>15.4f}{ev:>13.4f}{xt_:>14.4f}{xv:>12.4f}")
        add("A_error_by_t", t=t, eps_mse_train=et, eps_mse_val=ev, x0_mse_train=xt_, x0_mse_val=xv)

    # B
    y = ytr[:args.n]; ref = real[:args.n]
    print(f"\nB. sampler sweep ({args.n} samples; real std {ref.std():.3f})")
    print(f"{'steps':>6}{'eta':>5}{'std':>8}{'per-gene std (median)':>23}{'mean err of gene means':>24}{'|x|>5':>8}{'time':>7}")
    for n_steps in [50, 100, 250, 1000]:
        for eta in [0.0, 1.0]:
            t0 = time.time()
            f = sample(model, betas, y, n_steps, eta, dev)
            r = dict(steps=n_steps, eta=eta, std=float(f.std()), gene_std_median=float(np.median(f.std(0))),
                     mean_err=float(np.abs(f.mean(0) - ref.mean(0)).mean()), frac_abs_gt5=float((np.abs(f) > 5).mean()))
            print(f"{n_steps:>6}{eta:>5.1f}{r['std']:>8.3f}{r['gene_std_median']:>23.3f}{r['mean_err']:>24.3f}"
                  f"{r['frac_abs_gt5']:>8.2%}{time.time() - t0:>6.0f}s")
            add("B_sampler", **r)

    # C
    _, xs, x0s, ts = sample(model, betas, y, 100, 0.0, dev, keep_traj=True)
    print("\nC. spread along a 100-step DDIM trajectory (x_t = current state, x0_hat = predicted clean profile)")
    print(f"{'step':>5}{'t':>6}{'std x_t':>10}{'std x0_hat':>12}")
    for k in list(range(0, 100, 10)) + [95, 97, 98, 99]:
        print(f"{k:>5}{ts[k]:>6}{xs[k + 1].std():>10.3f}{x0s[k].std():>12.3f}")
        add("C_trajectory", step=k, t=ts[k], std_xt=float(xs[k + 1].std()), std_x0hat=float(x0s[k].std()))

    out = os.path.join(args.run, "diagnostics.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nsaved {out}")
    if backend is not None:
        backend.upload(out, "diagnostics.csv")
        print(f"uploaded to My Drive/{args.from_backup}/{args.model}/diagnostics.csv")


if __name__ == "__main__":
    main()
