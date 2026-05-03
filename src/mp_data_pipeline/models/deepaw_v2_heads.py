"""Output heads for DeePAW v1.1 model.

Implements three specialized output heads:
  - GATFormationEnergyHead  (Eq. 10): multi-layer attention pool → formation energy
  - SpinMLPDensityHead      (Eq. 11): independent MLPs for ρ↑_smooth / ρ↓_smooth
  - SpinKANDensityHead      (Eq. 12): KAN correction Δρ↑ / Δρ↓

References:
  Design doc: C:\\2code\\Model design.docx (DeePAW v1.1)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# KAN building block
# ---------------------------------------------------------------------------

class KANLinear(nn.Module):
    """Efficient KAN linear layer using B-spline activations.

    Each edge φ_ij(x_j) is a learnable B-spline of order `spline_order`
    defined on a uniform grid with `grid_size` intervals.

    y_i = Σ_j [base_scale * silu(x_j) * w_base_ij
               + spline_scale * φ_ij(x_j)]

    Reference: Liu et al., "KAN: Kolmogorov-Arnold Networks", 2024.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        base_activation=nn.SiLU,
        grid_range: tuple = (-2.0, 2.0),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.base_activation = base_activation()

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0]
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        self.spline_scaler = nn.Parameter(
            torch.ones(out_features, in_features)
        )

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, 0, 0.1 / math.sqrt(in_features))

    # ------------------------------------------------------------------
    def b_splines(self, x: Tensor) -> Tensor:
        """Compute B-spline basis values for input x.

        Args:
            x: (..., in_features)
        Returns:
            (..., in_features, grid_size + spline_order)
        """
        shape = x.shape
        x_flat = x.reshape(-1, self.in_features)   # (batch, in)
        g = self.grid                               # (n_nodes,)
        x_exp = x_flat.unsqueeze(-1)               # (batch, in, 1)

        # Order-0 indicator basis
        bases = ((x_exp >= g[:-1]) & (x_exp < g[1:])).to(x.dtype)  # (batch, in, n-1)

        # De Boor recursion
        for k in range(1, self.spline_order + 1):
            denom_l = (g[k:-1] - g[:-(k + 1)]).clamp(min=1e-8)
            denom_r = (g[k + 1:] - g[1:-k]).clamp(min=1e-8)
            left = (x_exp - g[:-(k + 1)]) / denom_l * bases[..., :-1]
            right = (g[k + 1:] - x_exp) / denom_r * bases[..., 1:]
            bases = left + right

        return bases.reshape(*shape, -1)  # (..., in, grid_size + spline_order)

    # ------------------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        # x: (..., in_features)
        shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)

        base_out = F.linear(
            self.base_activation(x_flat), self.base_weight
        )  # (batch, out)

        spline_bases = self.b_splines(x_flat)  # (batch, in, grid+order)
        scaled_w = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline_out = torch.einsum("oig,big->bo", scaled_w, spline_bases)

        return (base_out + spline_out).reshape(*shape, self.out_features)


# ---------------------------------------------------------------------------
# GAT Formation Energy Head
# ---------------------------------------------------------------------------

class GATFormationEnergyHead(nn.Module):
    """Multi-layer attention pooling over all atom block features → formation energy.

    Implements Eq. 10: uses all N_L layers {h^(1),...,h^(N_L)} from the atomic
    MPNN.  Each layer is projected and pooled with learned attention weights,
    then a final MLP maps the concatenated representation to a scalar.

    Args:
        atom_dim:   Dimension of each layer's atom features (e.g. 3200)
        n_layers:   Number of atom block layers in the atomic MPNN
        hidden_dim: Internal attention dimension
        n_heads:    Number of attention heads for pooling
    """

    def __init__(
        self,
        atom_dim: int = 3200,
        n_layers: int = 6,
        hidden_dim: int = 128,
        n_heads: int = 4,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim

        # Per-layer projection: atom_dim → hidden_dim
        self.layer_proj = nn.ModuleList(
            [nn.Linear(atom_dim, hidden_dim) for _ in range(n_layers)]
        )

        # Attention score: atom features → scalar weight
        self.attn_score = nn.ModuleList(
            [nn.Linear(hidden_dim, n_heads) for _ in range(n_layers)]
        )

        # Final MLP: (n_layers * n_heads * hidden_dim / n_heads) → 1
        mlp_in = n_layers * hidden_dim  # one pooled vec per layer
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        layer_features: list,   # [h^1,...,h^N_L] each (N_a, atom_dim)
        batch_idx: Tensor,      # (N_a,) which graph each atom belongs to
        n_graphs: int,
    ) -> Tensor:
        """
        Returns:
            (n_graphs,) predicted formation energies
        """
        pooled_layers = []
        for l_idx, (proj, attn) in enumerate(zip(self.layer_proj, self.attn_score)):
            h = proj(layer_features[l_idx])       # (N_a, hidden)
            scores = attn(h)                       # (N_a, n_heads)
            scores = scores.softmax(dim=0)         # softmax over atoms (global)

            # Weighted sum per graph
            # scores: (N_a, n_heads), h: (N_a, hidden)
            pooled = torch.zeros(n_graphs, self.hidden_dim,
                                 device=h.device, dtype=h.dtype)
            for g in range(n_graphs):
                mask = batch_idx == g
                s = scores[mask].mean(dim=-1, keepdim=True)  # (N_g, 1)
                pooled[g] = (s * h[mask]).sum(dim=0)

            pooled_layers.append(pooled)

        combined = torch.cat(pooled_layers, dim=-1)  # (n_graphs, n_layers * hidden)
        return self.mlp(combined).squeeze(-1)         # (n_graphs,)


# ---------------------------------------------------------------------------
# MLP Smooth Density Head
# ---------------------------------------------------------------------------

class SpinMLPDensityHead(nn.Module):
    """Independent MLP heads for smooth ρ↑ and ρ↓ predictions.

    Implements Eq. 11:
      ρ↑_MLP(r_k) = softplus( Θ_up(h↑_k) )   (non-negative constraint)
      ρ↓_MLP(r_k) = softplus( Θ_dn(h↓_k) )

    Args:
        hidden_dim: Probe MPNN feature dimension
        n_hidden:   Number of intermediate MLP layers
    """

    def __init__(self, hidden_dim: int = 128, n_hidden: int = 2):
        super().__init__()

        def _mlp(d: int, n: int) -> nn.Sequential:
            layers = []
            for _ in range(n):
                layers += [nn.Linear(d, d), nn.SiLU()]
            layers.append(nn.Linear(d, 1))
            return nn.Sequential(*layers)

        self.mlp_up = _mlp(hidden_dim, n_hidden)
        self.mlp_dn = _mlp(hidden_dim, n_hidden)

    def forward(self, h_up: Tensor, h_dn: Tensor):
        """
        Args:
            h_up: (N_ρ, hidden_dim)
            h_dn: (N_ρ, hidden_dim)
        Returns:
            rho_up: (N_ρ,)
            rho_dn: (N_ρ,)
        """
        rho_up = F.softplus(self.mlp_up(h_up).squeeze(-1))
        rho_dn = F.softplus(self.mlp_dn(h_dn).squeeze(-1))
        return rho_up, rho_dn


# ---------------------------------------------------------------------------
# KAN Residual Density Head
# ---------------------------------------------------------------------------

class SpinKANDensityHead(nn.Module):
    """KAN-based residual density correction head.

    Implements Eq. 12:
      Δρ↑(r_k) = KAN_up(h↑_k)
      Δρ↓(r_k) = KAN_dn(h↓_k)

    The final density is ρ = ρ_MLP + Δρ_KAN, where the KAN corrects
    systematic errors in the smooth MLP prediction.

    Args:
        hidden_dim: Probe feature dimension
        kan_hidden: KAN intermediate dimension
        grid_size:  Number of B-spline grid intervals
        spline_order: B-spline order (3 = cubic)
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        kan_hidden: int = 64,
        grid_size: int = 5,
        spline_order: int = 3,
    ):
        super().__init__()

        def _kan_stack(d_in, d_mid, g, k):
            return nn.Sequential(
                KANLinear(d_in, d_mid, grid_size=g, spline_order=k),
                KANLinear(d_mid, 1, grid_size=g, spline_order=k),
            )

        self.kan_up = _kan_stack(hidden_dim, kan_hidden, grid_size, spline_order)
        self.kan_dn = _kan_stack(hidden_dim, kan_hidden, grid_size, spline_order)

    def forward(self, h_up: Tensor, h_dn: Tensor):
        """
        Returns:
            drho_up: (N_ρ,) residual correction for spin-up density
            drho_dn: (N_ρ,) residual correction for spin-down density
        """
        drho_up = self.kan_up(h_up).squeeze(-1)
        drho_dn = self.kan_dn(h_dn).squeeze(-1)
        return drho_up, drho_dn
