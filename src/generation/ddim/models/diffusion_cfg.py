"""
Covariate-conditioned DDIM denoiser for classifier-free guidance.

Same residual-MLP backbone as ModelDDIM (ResLinear blocks, Lacan et al.), but the
conditioning vector c is built from one learned encoder per covariate:

    c = concat( E_cancer(cancer), E_sex(sex), E_race(race), E_age(age) )

  * cancer / sex / race: nn.Embedding with one extra row for the CFG null token.
  * age: continuous; normalised age -> small MLP. A learned vector stands in
    when age is null (NaN).

c is concatenated into every ResLinear block exactly where the baseline
concatenates its tissue one-hot.
"""
import torch
import torch.nn as nn

from src.generation.ddim.models.diffusion_ddim import (ResLinear, Normalize, nonlinearity,
                                                       get_timestep_embedding, setup_options,
                                                       film_blocks, raw_to_eps)
from src.generation.ddim.covariates import N_CANCER, N_SEX, N_RACE, N_SUBTYPE, COLS


class CovariateEncoder(nn.Module):
    def __init__(self, dim_cancer=16, dim_sex=4, dim_race=8, dim_age=8, dim_subtype=0):
        super().__init__()
        self.use_subtype = dim_subtype > 0
        if self.use_subtype:  # optional 5th covariate (tumour subtype), +1 row = null token
            self.subtype = nn.Embedding(N_SUBTYPE + 1, dim_subtype)
        # +1 row = null token
        self.cancer = nn.Embedding(N_CANCER + 1, dim_cancer)
        self.sex = nn.Embedding(N_SEX + 1, dim_sex)
        self.race = nn.Embedding(N_RACE + 1, dim_race)
        self.age = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, dim_age))
        self.age_null = nn.Parameter(torch.zeros(dim_age))
        self.out_dim = dim_cancer + dim_sex + dim_race + dim_age + max(dim_subtype, 0)

    def forward(self, y):
        y = y.float()
        cancer = self.cancer(y[:, COLS["cancer"]].long())
        sex = self.sex(y[:, COLS["sex"]].long())
        race = self.race(y[:, COLS["race"]].long())

        age_raw = y[:, COLS["age"]:COLS["age"] + 1]
        age_null = torch.isnan(age_raw)
        age = self.age(torch.nan_to_num(age_raw, nan=0.0))
        age = torch.where(age_null, self.age_null.to(age.dtype).expand_as(age), age)

        parts = [cancer, sex, race, age]
        if self.use_subtype:
            parts.append(self.subtype(y[:, COLS["subtype"]].long()))
        return torch.cat(parts, dim=1)


class ModelDDIMCFG(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        m = config.model
        cov = getattr(config, "cfg", None)

        dropout = m.dropout
        self.dim_t = m.dim_t
        self.temb_ch = self.dim_t * 4
        self.is_time_embed = m.is_time_embed
        self.resolution = config.data.image_size
        self.d_layers = m.d_layers
        self.timestep_max = config.diffusion.num_diffusion_timesteps

        self.cov_encoder = CovariateEncoder(
            dim_cancer=getattr(cov, "dim_cancer", 16),
            dim_sex=getattr(cov, "dim_sex", 4),
            dim_race=getattr(cov, "dim_race", 8),
            dim_age=getattr(cov, "dim_age", 8),
            dim_subtype=getattr(cov, "dim_subtype", 16) if getattr(cov, "use_subtype", False) else 0,
        )
        cond_dim = self.cov_encoder.out_dim

        if self.is_time_embed:
            self.temb_dense = nn.ModuleList([
                nn.Linear(self.temb_ch, self.temb_ch),
                nn.Linear(self.temb_ch, self.dim_t),
            ])

        setup_options(self, config)
        if self.time_embed == "film":
            self.mid = film_blocks(self.d_layers, self.resolution, self.temb_dim, cond_dim, dropout)
        else:
            self.mid = nn.ModuleList([
                ResLinear(
                    in_channels=self.d_layers[i - 1] if i else self.resolution,
                    out_channels=self.d_layers[i],
                    temb_channels=self.temb_ch,
                    dropout=dropout,
                    num_classes=cond_dim,
                    float_precision=m.precision,
                )
                for i in range(len(self.d_layers))
            ])
        self.norm_out = Normalize(self.d_layers[-1])
        self.lin_out = nn.Linear(self.d_layers[-1], self.resolution)

    def forward(self, x, t, y, return_raw=False):
        if self.time_embed == "film":
            temb = nonlinearity(self.time_mlp(t))
        elif self.is_time_embed:
            temb = get_timestep_embedding(t, self.temb_ch)
            temb = self.temb_dense[0](temb)
            temb = nonlinearity(temb)
            temb = self.temb_dense[1](temb)
        else:
            temb = torch.unsqueeze(t / self.timestep_max, dim=1)

        c = nonlinearity(self.cov_encoder(y))

        h = x
        for block in self.mid:
            h = block(h, temb, c)

        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.lin_out(h)
        return h if return_raw else raw_to_eps(self, h, x, t)


class CFGWrapper(nn.Module):
    """
    Wraps a trained ModelDDIMCFG so it can be dropped into the existing samplers
    (generalized_steps / ddpm_steps call model(x, t, y)). All forward passes of one
    step are batched into a single call.

    Guidance weights (config cfg.guidance, or --guidance / GUIDANCE at launch):

      None / {}        plain conditional sampling: eps(x, y). No guidance.

      {"all": w}       JOINT (standard) CFG on all four covariates together:
                           eps = eps(x, null) + w * (eps(x, y) - eps(x, null))
                       w = 1 is plain conditional sampling, w = 0 unconditional,
                       w > 1 exaggerates the full condition.

      {cov: w, ...}    PER-COVARIATE guidance on the listed covariates; the others
                       stay as given in y (plain conditioning). With y_base = y with
                       the listed covariates nulled and "y_base + k" = only k restored:
                           eps = eps(y_base) + sum_k w_k * (eps(y_base + k) - eps(y_base))
                       One listed covariate is standard CFG on that covariate, e.g.
                       {"race": 2.0}: eps(no race) + 2 * (eps(with race) - eps(no race)),
                       keeping cancer/sex/age. With SEVERAL listed covariates the terms
                       are summed as if their effects were independent, so even all
                       weights = 1 is NOT plain conditional sampling. Use {"all": w}
                       for joint guidance.
    """
    def __init__(self, model, weights: dict):
        super().__init__()
        from src.generation.ddim.covariates import null_out
        self.model = model
        self.weights = {k: float(v) for k, v in (weights or {}).items()}
        for k in self.weights:
            assert k == "all" or k in COLS, f"unknown covariate {k} (use cancer/sex/race/age or 'all')"
        assert "all" not in self.weights or len(self.weights) == 1,             "'all' (joint guidance) cannot be combined with per-covariate weights"
        self._null_out = null_out

    def forward(self, x, t, y):
        if not self.weights:
            return self.model(x, t, y)
        if "all" in self.weights:  # joint CFG
            w = self.weights["all"]
            y_null = self._null_out(y, list(COLS))
            eps = self.model(x.repeat(2, 1), t.repeat(2), torch.cat([y_null, y], dim=0))
            eps_u, eps_c = eps.view(2, x.shape[0], -1)
            return eps_u + w * (eps_c - eps_u)
        names = list(self.weights)
        y_base = self._null_out(y, names)
        ys = [y_base]
        for k in names:
            yk = y_base.clone()
            yk[:, COLS[k]] = y[:, COLS[k]]
            ys.append(yk)
        n_pass = len(ys)
        eps = self.model(x.repeat(n_pass, 1), t.repeat(n_pass), torch.cat(ys, dim=0))
        eps = eps.view(n_pass, x.shape[0], -1)
        out = eps[0]
        for i, k in enumerate(names, start=1):
            out = out + self.weights[k] * (eps[i] - eps[0])
        return out
