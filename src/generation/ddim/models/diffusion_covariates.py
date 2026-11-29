"""
Covariate-conditioned DDIM denoiser (standard conditional, no CFG).

Same residual-MLP backbone as ModelDDIM (ResLinear blocks, Lacan et al.), with
the conditioning vector c built from one learned encoder per covariate:

    c = concat( E_cancer(cancer), E_sex(sex), E_race(race), E_age(age) )
"""
import torch
import torch.nn as nn

from src.generation.ddim.models.diffusion_ddim import (
    ResLinear,
    Normalize,
    nonlinearity,
    get_timestep_embedding,
)
from src.generation.ddim.covariates import N_CANCER, N_SEX, N_RACE, COLS


class CovariateEncoder(nn.Module):
    def __init__(self, dim_cancer=16, dim_sex=4, dim_race=8, dim_age=8):
        super().__init__()
        self.cancer = nn.Embedding(N_CANCER, dim_cancer)
        self.sex = nn.Embedding(N_SEX, dim_sex)
        self.race = nn.Embedding(N_RACE, dim_race)
        self.age = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, dim_age))
        self.out_dim = dim_cancer + dim_sex + dim_race + dim_age

    def forward(self, y):
        y = y.float()
        cancer = self.cancer(y[:, COLS["cancer"]].long())
        sex = self.sex(y[:, COLS["sex"]].long())
        race = self.race(y[:, COLS["race"]].long())
        age = self.age(y[:, COLS["age"]:COLS["age"] + 1])

        return torch.cat([cancer, sex, race, age], dim=1)


class ModelDDIMCovariates(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        m = config.model
        cov = getattr(config, "covariates", None)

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
        )
        cond_dim = self.cov_encoder.out_dim

        if self.is_time_embed:
            self.temb_dense = nn.ModuleList([
                nn.Linear(self.temb_ch, self.temb_ch),
                nn.Linear(self.temb_ch, self.dim_t),
            ])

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

    def forward(self, x, t, y):
        if self.is_time_embed:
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
        return self.lin_out(h)