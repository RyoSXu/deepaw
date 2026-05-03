"""DeePAW v1.1 full model: dual MPNN with spin-separated charge density.

Architecture:
  1. Atomic MPNN (frozen pretrained eSCN) → per-layer atom features {h^n_i}
  2. Spin-charge Density MPNN → probe features h↑_k, h↓_k
  3. Three output heads:
       GATFormationEnergyHead  → formation energy (scalar)
       SpinMLPDensityHead      → ρ↑_smooth, ρ↓_smooth (per probe)
       SpinKANDensityHead      → Δρ↑, Δρ↓ residuals  (per probe)

Final density: ρ↑(r) = ρ↑_MLP + Δρ↑_KAN  (≥ 0 enforced by softplus on MLP)
               ρ↓(r) = ρ↓_MLP + Δρ↓_KAN

Physical constraints supported:
  - Non-negativity: ρ↑ ≥ 0, ρ↓ ≥ 0  (softplus on MLP head)
  - Charge conservation: penalty for |Σρ(r_k) - N_e|
  - Spin: S_e = Σ[ρ↑ - ρ↓]  (not constrained, but trackable)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .spin_density_mpnn import SpinChargeDensityMPNN, SpinChannelConfig
from .deepaw_v2_heads import (
    GATFormationEnergyHead,
    SpinMLPDensityHead,
    SpinKANDensityHead,
)


class DeePAWv2Model(nn.Module):
    """Full DeePAW v1.1 dual-MPNN model.

    Args:
        atomic_extractor: Pretrained DeePAWAtomFeatureExtractor (atom tower).
                          Should have `extract_all_layer_features()` method.
                          Will be frozen by default.
        spin_mpnn:        SpinChargeDensityMPNN (probe tower, trainable).
        gat_head:         GATFormationEnergyHead.
        mlp_head:         SpinMLPDensityHead.
        kan_head:         SpinKANDensityHead.
        freeze_atomic:    Whether to freeze atomic_extractor parameters (default True).
        conservation_lambda: Weight for charge-conservation penalty loss (0 = disabled).
    """

    def __init__(
        self,
        atomic_extractor,
        spin_mpnn: SpinChargeDensityMPNN,
        gat_head: GATFormationEnergyHead,
        mlp_head: SpinMLPDensityHead,
        kan_head: SpinKANDensityHead,
        freeze_atomic: bool = True,
        conservation_lambda: float = 0.01,
    ):
        super().__init__()

        self.atomic_extractor = atomic_extractor
        self.spin_mpnn = spin_mpnn
        self.gat_head = gat_head
        self.mlp_head = mlp_head
        self.kan_head = kan_head
        self.conservation_lambda = conservation_lambda

        if freeze_atomic:
            for p in self.atomic_extractor.parameters():
                p.requires_grad = False

    # ------------------------------------------------------------------
    def forward(self, batch):
        """
        Args:
            batch: SpinDensityBatch (see density_dataset.py)

        Returns dict with keys:
            'formation_energy' (n_graphs,)
            'rho_up'           (total_probes,)
            'rho_dn'           (total_probes,)
            'conservation_loss' scalar (0 if conservation_lambda == 0)
        """
        device = batch.pos.device
        n_graphs = batch.n_graphs

        # ----------------------------------------------------------
        # 1. Atomic MPNN → multi-layer atom features
        # ----------------------------------------------------------
        # Process each graph independently (atomic extractor is per-graph)
        all_layer_feats = self._extract_all_layers_batched(batch)
        # all_layer_feats: list of (total_atoms, atom_dim) per layer

        # ----------------------------------------------------------
        # 2. Spin density MPNN → probe features per graph
        # ----------------------------------------------------------
        h_up_list, h_dn_list = [], []
        for g_idx in range(n_graphs):
            atom_mask = batch.batch == g_idx
            probe_mask = batch.density_batch == g_idx

            atom_feats_last = all_layer_feats[-1][atom_mask]
            atom_pos = batch.pos[atom_mask]
            probe_pos = batch.density_pos[probe_mask]

            h_up, h_dn = self.spin_mpnn(atom_feats_last, probe_pos, atom_pos)
            h_up_list.append(h_up)
            h_dn_list.append(h_dn)

        h_up = torch.cat(h_up_list, dim=0)   # (total_probes, hidden)
        h_dn = torch.cat(h_dn_list, dim=0)

        # ----------------------------------------------------------
        # 3. Output heads
        # ----------------------------------------------------------
        formation_energy = self.gat_head(all_layer_feats, batch.batch, n_graphs)

        rho_up_smooth, rho_dn_smooth = self.mlp_head(h_up, h_dn)
        drho_up, drho_dn = self.kan_head(h_up, h_dn)

        rho_up = rho_up_smooth + drho_up
        rho_dn = rho_dn_smooth + drho_dn

        # Clamp to ensure non-negativity (MLP uses softplus; KAN may go negative)
        rho_up = rho_up.clamp(min=0.0)
        rho_dn = rho_dn.clamp(min=0.0)

        # ----------------------------------------------------------
        # 4. Charge conservation penalty
        # ----------------------------------------------------------
        conservation_loss = torch.tensor(0.0, device=device)
        if self.conservation_lambda > 0 and hasattr(batch, "n_electrons"):
            for g_idx in range(n_graphs):
                probe_mask = batch.density_batch == g_idx
                n_e = batch.n_electrons[g_idx]
                rho_sum = (rho_up[probe_mask] + rho_dn[probe_mask]).sum()
                conservation_loss = conservation_loss + (rho_sum - n_e).abs()
            conservation_loss = self.conservation_lambda * conservation_loss / n_graphs

        return {
            "formation_energy": formation_energy,
            "rho_up": rho_up,
            "rho_dn": rho_dn,
            "conservation_loss": conservation_loss,
        }

    # ------------------------------------------------------------------
    def _extract_all_layers_batched(self, batch) -> list:
        """Run atomic MPNN for each graph and stack results."""
        n_graphs = batch.n_graphs
        n_layers = len(self.atomic_extractor.atom_blocks)

        # Collect per-layer features for all graphs
        per_layer = [[] for _ in range(n_layers)]

        for g_idx in range(n_graphs):
            atom_mask = batch.batch == g_idx
            g_z = batch.z[atom_mask]
            g_pos = batch.pos[atom_mask]

            # Get contiguous atom index range for this graph
            atom_indices = atom_mask.nonzero(as_tuple=True)[0]
            start = int(atom_indices[0].item())
            end = int(atom_indices[-1].item()) + 1

            # Extract edges belonging to this graph and re-index to [0, n_atoms)
            e_mask = (batch.edge_index[0] >= start) & (batch.edge_index[0] < end)
            g_edges = batch.edge_index[:, e_mask] - start

            layer_feats = self.atomic_extractor.extract_all_layer_features(
                g_z, g_pos, g_edges
            )
            for l_idx, feat in enumerate(layer_feats):
                per_layer[l_idx].append(feat)

        # Concatenate graphs within each layer
        return [torch.cat(per_layer[l], dim=0) for l in range(n_layers)]

    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        atomic_extractor,
        atom_dim: int = 3200,
        n_atom_layers: int = 6,
        spin_config: Optional[SpinChannelConfig] = None,
        gat_hidden: int = 128,
        gat_n_heads: int = 4,
        mlp_hidden: int = 2,
        kan_hidden: int = 64,
        freeze_atomic: bool = True,
        conservation_lambda: float = 0.01,
    ) -> "DeePAWv2Model":
        """Convenience constructor that wires up all components.

        Args:
            atomic_extractor: Pretrained DeePAWAtomFeatureExtractor
            atom_dim:         Atom feature dimension (3200 for eSCN l=4)
            n_atom_layers:    Number of atom blocks in extractor
            spin_config:      SpinChannelConfig (uses defaults if None)
            gat_hidden:       GAT head hidden dimension
            gat_n_heads:      GAT attention heads
            mlp_hidden:       Number of hidden layers in MLP density head
            kan_hidden:       KAN intermediate dimension
            freeze_atomic:    Freeze atomic MPNN weights
            conservation_lambda: Charge conservation penalty weight
        """
        if spin_config is None:
            spin_config = SpinChannelConfig(atom_dim=atom_dim)

        spin_mpnn = SpinChargeDensityMPNN(spin_config)
        gat_head = GATFormationEnergyHead(
            atom_dim=atom_dim,
            n_layers=n_atom_layers,
            hidden_dim=gat_hidden,
            n_heads=gat_n_heads,
        )
        mlp_head = SpinMLPDensityHead(
            hidden_dim=spin_config.hidden_dim,
            n_hidden=mlp_hidden,
        )
        kan_head = SpinKANDensityHead(
            hidden_dim=spin_config.hidden_dim,
            kan_hidden=kan_hidden,
        )

        return cls(
            atomic_extractor=atomic_extractor,
            spin_mpnn=spin_mpnn,
            gat_head=gat_head,
            mlp_head=mlp_head,
            kan_head=kan_head,
            freeze_atomic=freeze_atomic,
            conservation_lambda=conservation_lambda,
        )
