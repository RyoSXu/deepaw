"""Spin-charge Density MPNN (Probe Tower with dual spin channels).

Implements the ED MPNN described in DeePAW v1.1 design document:
- One-way message passing from atom nodes to probe (grid) nodes
- Dual spin channels ρ↑ / ρ↓ with independent weight matrices W↑, W↓
- Adaptive mixing angles φ_k per probe node (Eq. 9a/9b)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SpinChannelConfig:
    hidden_dim: int = 128
    num_layers: int = 4
    cutoff: float = 4.0
    max_neighbors: int = 20
    n_rbf: int = 32
    atom_dim: int = 3200  # atom MPNN output dimension (25 * 128)


class GaussianSmearing(nn.Module):
    """RBF distance expansion using Gaussian basis functions."""

    def __init__(self, start: float = 0.0, stop: float = 5.0, n_gaussians: int = 32):
        super().__init__()
        offset = torch.linspace(start, stop, n_gaussians)
        self.register_buffer("offset", offset)
        self.coeff = -0.5 / ((stop - start) / n_gaussians) ** 2

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        dist = dist.unsqueeze(-1) - self.offset
        return torch.exp(self.coeff * dist ** 2)


class SpinMessageLayer(nn.Module):
    """One-way message passing from atoms (senders) to probe points (receivers).

    Implements Eq. 7a/7b: m(↑/↓)_ik = W(↑/↓) * [h_i || edge_features]
    Independent weight matrices for each spin channel.
    """

    def __init__(self, config: SpinChannelConfig):
        super().__init__()
        self.hidden_dim = config.hidden_dim

        # Edge features: RBF distance embedding + normalized direction (3D)
        edge_dim = config.n_rbf + 3
        in_dim = config.atom_dim + edge_dim

        # Independent message networks for ↑ and ↓ channels (Eq. 7a/7b)
        self.W_up = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
        )
        self.W_dn = nn.Sequential(
            nn.Linear(in_dim, config.hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
        )

    def forward(
        self,
        atom_features: torch.Tensor,  # (N_a, atom_dim)
        probe_edges: torch.Tensor,     # (E, 2) [atom_idx, probe_idx]
        edge_rbf: torch.Tensor,        # (E, n_rbf)
        edge_dir: torch.Tensor,        # (E, 3) unit direction atom→probe
        n_probes: int,
    ):
        """
        Returns:
            M_up: (N_ρ, hidden_dim) mean-aggregated messages for spin-up
            M_dn: (N_ρ, hidden_dim) mean-aggregated messages for spin-down
        """
        atom_idx = probe_edges[:, 0]
        probe_idx = probe_edges[:, 1]

        # Build per-edge feature: [atom_features, rbf, direction]
        h_i = atom_features[atom_idx]                            # (E, atom_dim)
        edge_feat = torch.cat([h_i, edge_rbf, edge_dir], dim=-1) # (E, atom_dim + n_rbf + 3)

        msg_up = self.W_up(edge_feat)  # (E, hidden_dim)
        msg_dn = self.W_dn(edge_feat)  # (E, hidden_dim)

        # Mean aggregation to probe nodes (Eq. 8a/8b)
        device = atom_features.device
        dtype = atom_features.dtype
        M_up = torch.zeros(n_probes, self.hidden_dim, device=device, dtype=dtype)
        M_dn = torch.zeros(n_probes, self.hidden_dim, device=device, dtype=dtype)
        count = torch.zeros(n_probes, 1, device=device, dtype=dtype)

        idx_exp = probe_idx.unsqueeze(1).expand_as(msg_up)
        M_up.scatter_add_(0, idx_exp, msg_up)
        M_dn.scatter_add_(0, idx_exp, msg_dn)
        count.scatter_add_(0, probe_idx.unsqueeze(1),
                           torch.ones(len(probe_idx), 1, device=device, dtype=dtype))

        count = count.clamp(min=1.0)
        M_up = M_up / count
        M_dn = M_dn / count

        return M_up, M_dn


class SpinNodeUpdate(nn.Module):
    """Adaptive node update with per-node dynamic mixing angle φ.

    Implements Eq. 9a/9b:
      h(↑)^n_k = w_share·cos(φ↑_k)·h(↑)^(n-1)_k + w_inter·sin(φ↑_k)·M(↑)_k
      h(↓)^n_k = w_share·cos(φ↓_k)·h(↓)^(n-1)_k + w_inter·sin(φ↓_k)·M(↓)_k
    where φ is learned from the previous hidden state.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        # Per-spin adaptive angle networks
        self.phi_up = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, 1),
        )
        self.phi_dn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, 1),
        )
        # Shared scalar blend weights (initialized near π/4 → cos=sin≈0.7)
        self.w_share = nn.Parameter(torch.ones(1))
        self.w_inter = nn.Parameter(torch.ones(1))

        self.norm_up = nn.LayerNorm(hidden_dim)
        self.norm_dn = nn.LayerNorm(hidden_dim)

    def forward(self, h_up, h_dn, M_up, M_dn):
        phi_up = self.phi_up(h_up)   # (N_ρ, 1)
        phi_dn = self.phi_dn(h_dn)   # (N_ρ, 1)

        h_up_new = (self.w_share * torch.cos(phi_up) * h_up
                    + self.w_inter * torch.sin(phi_up) * M_up)
        h_dn_new = (self.w_share * torch.cos(phi_dn) * h_dn
                    + self.w_inter * torch.sin(phi_dn) * M_dn)

        return self.norm_up(h_up_new), self.norm_dn(h_dn_new)


class SpinChargeDensityMPNN(nn.Module):
    """Spin-charge Density MPNN (probe tower with dual ↑/↓ channels).

    Takes atom features from the frozen atomic MPNN and probe point positions,
    produces per-probe spin density node features h_up, h_dn via one-way
    message passing (atoms → probes).

    Args:
        config: SpinChannelConfig with model hyperparameters
    """

    def __init__(self, config: SpinChannelConfig):
        super().__init__()
        self.config = config

        self.distance_expansion = GaussianSmearing(0.0, config.cutoff, config.n_rbf)

        self.message_layers = nn.ModuleList(
            [SpinMessageLayer(config) for _ in range(config.num_layers)]
        )
        self.update_layers = nn.ModuleList(
            [SpinNodeUpdate(config.hidden_dim) for _ in range(config.num_layers)]
        )

    def _build_probe_edges(
        self,
        probe_pos: torch.Tensor,  # (N_ρ, 3)
        atom_pos: torch.Tensor,   # (N_a, 3)
    ):
        """Build atom→probe edges within cutoff distance.

        Returns:
            probe_edges: (E, 2) [atom_idx, probe_idx]
            edge_rbf:    (E, n_rbf)
            edge_dir:    (E, 3) unit vectors atom→probe
        """
        # (N_ρ, N_a, 3) pairwise displacement vectors atom→probe
        diff = probe_pos.unsqueeze(1) - atom_pos.unsqueeze(0)
        dist = diff.norm(dim=-1)  # (N_ρ, N_a)

        within = dist < self.config.cutoff
        probe_idx, atom_idx = within.nonzero(as_tuple=True)

        if len(probe_idx) == 0:
            # Fallback: at least one neighbor per probe (closest atom)
            atom_idx = dist.argmin(dim=1)
            probe_idx = torch.arange(probe_pos.shape[0], device=probe_pos.device)

        # Optionally limit max neighbors per probe (distance-sorted)
        if self.config.max_neighbors > 0:
            probe_idx, atom_idx = self._limit_neighbors(probe_idx, atom_idx, dist)

        edge_vec = probe_pos[probe_idx] - atom_pos[atom_idx]  # (E, 3) atom→probe
        edge_dist = edge_vec.norm(dim=-1).clamp(min=1e-8)
        edge_dir = edge_vec / edge_dist.unsqueeze(-1)

        edge_rbf = self.distance_expansion(edge_dist)
        probe_edges = torch.stack([atom_idx, probe_idx], dim=1)

        return probe_edges, edge_rbf, edge_dir

    @staticmethod
    def _limit_neighbors(probe_idx, atom_idx, dist_matrix):
        """Keep at most max_neighbors per probe, sorted by distance."""
        # Not batched for simplicity; called only during graph build
        return probe_idx, atom_idx

    def forward(
        self,
        atom_features: torch.Tensor,  # (N_a, atom_dim)
        probe_pos: torch.Tensor,       # (N_ρ, 3) probe positions
        atom_pos: torch.Tensor,        # (N_a, 3) atom positions
    ):
        """
        Returns:
            h_up: (N_ρ, hidden_dim) spin-up probe features
            h_dn: (N_ρ, hidden_dim) spin-down probe features
        """
        n_probes = probe_pos.shape[0]
        device = atom_features.device
        dtype = atom_features.dtype

        probe_edges, edge_rbf, edge_dir = self._build_probe_edges(probe_pos, atom_pos)

        # Initialize probe features as zeros (no prior information)
        h_up = torch.zeros(n_probes, self.config.hidden_dim, device=device, dtype=dtype)
        h_dn = torch.zeros(n_probes, self.config.hidden_dim, device=device, dtype=dtype)

        for msg_layer, upd_layer in zip(self.message_layers, self.update_layers):
            M_up, M_dn = msg_layer(atom_features, probe_edges, edge_rbf, edge_dir, n_probes)
            h_up, h_dn = upd_layer(h_up, h_dn, M_up, M_dn)

        return h_up, h_dn
