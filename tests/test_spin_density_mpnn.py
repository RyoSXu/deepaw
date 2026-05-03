"""Unit tests for DeePAW v1.1 Spin-charge Density MPNN.

All tests use dummy/synthetic data — no real DeePAW checkpoint required.
Run with:
    python -m pytest tests/test_spin_density_mpnn.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mp_data_pipeline.models.spin_density_mpnn import (
    GaussianSmearing,
    SpinChannelConfig,
    SpinChargeDensityMPNN,
    SpinMessageLayer,
    SpinNodeUpdate,
)
from mp_data_pipeline.models.deepaw_v2_heads import (
    GATFormationEnergyHead,
    KANLinear,
    SpinKANDensityHead,
    SpinMLPDensityHead,
)
from mp_data_pipeline.ml.density_dataset import (
    SpinDensityBatch,
    SpinDensityDataset,
    collate_spin_density_batch,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_ATOMS = 6
N_PROBES = 20
ATOM_DIM = 64    # reduced from 3200 for test speed
HIDDEN = 32
N_LAYERS = 2


@pytest.fixture
def small_config():
    return SpinChannelConfig(
        hidden_dim=HIDDEN,
        num_layers=N_LAYERS,
        cutoff=4.0,
        n_rbf=16,
        atom_dim=ATOM_DIM,
    )


@pytest.fixture
def dummy_atom_features():
    return torch.randn(N_ATOMS, ATOM_DIM)


@pytest.fixture
def dummy_probe_pos():
    return torch.rand(N_PROBES, 3) * 4.0


@pytest.fixture
def dummy_atom_pos():
    return torch.rand(N_ATOMS, 3) * 4.0


@pytest.fixture
def dummy_batches():
    return SpinDensityDataset.make_dummy(
        n_samples=3, n_atoms=N_ATOMS, n_grid_pts=N_PROBES, seed=0
    )


# ---------------------------------------------------------------------------
# GaussianSmearing
# ---------------------------------------------------------------------------

class TestGaussianSmearing:
    def test_output_shape(self):
        smear = GaussianSmearing(0.0, 5.0, 16)
        dist = torch.rand(30)
        out = smear(dist)
        assert out.shape == (30, 16)

    def test_values_in_range(self):
        smear = GaussianSmearing(0.0, 5.0, 16)
        dist = torch.rand(100) * 5.0
        out = smear(dist)
        # Gaussian values must be in (0, 1]
        assert (out >= 0).all()
        assert (out <= 1.0 + 1e-6).all()


# ---------------------------------------------------------------------------
# SpinMessageLayer
# ---------------------------------------------------------------------------

class TestSpinMessageLayer:
    def test_output_shape(self, small_config, dummy_atom_features, dummy_probe_pos, dummy_atom_pos):
        layer = SpinMessageLayer(small_config)

        # Build simple probe edges (all atoms to all probes within 4Å)
        diff = dummy_probe_pos.unsqueeze(1) - dummy_atom_pos.unsqueeze(0)
        dist = diff.norm(dim=-1)
        probe_idx, atom_idx = (dist < 4.0).nonzero(as_tuple=True)
        probe_edges = torch.stack([atom_idx, probe_idx], dim=1)

        smear = GaussianSmearing(0.0, 4.0, 16)
        edge_vec = dummy_probe_pos[probe_idx] - dummy_atom_pos[atom_idx]
        edge_dist = edge_vec.norm(dim=-1).clamp(min=1e-8)
        edge_dir = edge_vec / edge_dist.unsqueeze(-1)
        edge_rbf = smear(edge_dist)

        M_up, M_dn = layer(dummy_atom_features, probe_edges, edge_rbf, edge_dir, N_PROBES)

        assert M_up.shape == (N_PROBES, HIDDEN)
        assert M_dn.shape == (N_PROBES, HIDDEN)

    def test_up_dn_differ(self, small_config, dummy_atom_features, dummy_probe_pos, dummy_atom_pos):
        """Up and down channels should produce different outputs (independent weights)."""
        layer = SpinMessageLayer(small_config)

        diff = dummy_probe_pos.unsqueeze(1) - dummy_atom_pos.unsqueeze(0)
        dist = diff.norm(dim=-1)
        probe_idx, atom_idx = (dist < 4.0).nonzero(as_tuple=True)
        probe_edges = torch.stack([atom_idx, probe_idx], dim=1)

        smear = GaussianSmearing(0.0, 4.0, 16)
        edge_vec = dummy_probe_pos[probe_idx] - dummy_atom_pos[atom_idx]
        edge_dist = edge_vec.norm(dim=-1).clamp(min=1e-8)
        edge_dir = edge_vec / edge_dist.unsqueeze(-1)
        edge_rbf = smear(edge_dist)

        M_up, M_dn = layer(dummy_atom_features, probe_edges, edge_rbf, edge_dir, N_PROBES)
        assert not torch.allclose(M_up, M_dn, atol=1e-4), \
            "W_up and W_dn should be independent — outputs should differ"


# ---------------------------------------------------------------------------
# SpinNodeUpdate
# ---------------------------------------------------------------------------

class TestSpinNodeUpdate:
    def test_output_shape(self):
        upd = SpinNodeUpdate(HIDDEN)
        h_up = torch.randn(N_PROBES, HIDDEN)
        h_dn = torch.randn(N_PROBES, HIDDEN)
        M_up = torch.randn(N_PROBES, HIDDEN)
        M_dn = torch.randn(N_PROBES, HIDDEN)
        out_up, out_dn = upd(h_up, h_dn, M_up, M_dn)
        assert out_up.shape == (N_PROBES, HIDDEN)
        assert out_dn.shape == (N_PROBES, HIDDEN)

    def test_gradient_flow(self):
        upd = SpinNodeUpdate(HIDDEN)
        h_up = torch.randn(N_PROBES, HIDDEN, requires_grad=True)
        h_dn = torch.randn(N_PROBES, HIDDEN, requires_grad=True)
        M_up = torch.randn(N_PROBES, HIDDEN)
        M_dn = torch.randn(N_PROBES, HIDDEN)
        out_up, out_dn = upd(h_up, h_dn, M_up, M_dn)
        loss = out_up.sum() + out_dn.sum()
        loss.backward()
        assert h_up.grad is not None and not h_up.grad.isnan().any()
        assert h_dn.grad is not None and not h_dn.grad.isnan().any()


# ---------------------------------------------------------------------------
# SpinChargeDensityMPNN
# ---------------------------------------------------------------------------

class TestSpinChargeDensityMPNN:
    def test_output_shape(self, small_config, dummy_atom_features, dummy_probe_pos, dummy_atom_pos):
        mpnn = SpinChargeDensityMPNN(small_config)
        h_up, h_dn = mpnn(dummy_atom_features, dummy_probe_pos, dummy_atom_pos)
        assert h_up.shape == (N_PROBES, HIDDEN)
        assert h_dn.shape == (N_PROBES, HIDDEN)

    def test_no_nan_in_output(self, small_config, dummy_atom_features, dummy_probe_pos, dummy_atom_pos):
        mpnn = SpinChargeDensityMPNN(small_config)
        h_up, h_dn = mpnn(dummy_atom_features, dummy_probe_pos, dummy_atom_pos)
        assert not h_up.isnan().any(), "NaN in h_up"
        assert not h_dn.isnan().any(), "NaN in h_dn"

    def test_gradient_flows_through_mpnn(self, small_config, dummy_probe_pos, dummy_atom_pos):
        mpnn = SpinChargeDensityMPNN(small_config)
        atom_features = torch.randn(N_ATOMS, ATOM_DIM, requires_grad=True)
        h_up, h_dn = mpnn(atom_features, dummy_probe_pos, dummy_atom_pos)
        loss = h_up.sum() + h_dn.sum()
        loss.backward()
        assert atom_features.grad is not None
        assert not atom_features.grad.isnan().any()


# ---------------------------------------------------------------------------
# KANLinear
# ---------------------------------------------------------------------------

class TestKANLinear:
    def test_output_shape(self):
        kan = KANLinear(16, 8, grid_size=5, spline_order=3)
        x = torch.randn(10, 16)
        out = kan(x)
        assert out.shape == (10, 8)

    def test_gradient(self):
        kan = KANLinear(16, 8, grid_size=5, spline_order=3)
        x = torch.randn(10, 16, requires_grad=True)
        out = kan(x)
        out.sum().backward()
        assert x.grad is not None and not x.grad.isnan().any()


# ---------------------------------------------------------------------------
# SpinMLPDensityHead
# ---------------------------------------------------------------------------

class TestSpinMLPDensityHead:
    def test_non_negative_output(self):
        head = SpinMLPDensityHead(hidden_dim=HIDDEN)
        h_up = torch.randn(N_PROBES, HIDDEN)
        h_dn = torch.randn(N_PROBES, HIDDEN)
        rho_up, rho_dn = head(h_up, h_dn)
        assert (rho_up >= 0).all(), "ρ↑ must be non-negative (softplus)"
        assert (rho_dn >= 0).all(), "ρ↓ must be non-negative (softplus)"

    def test_output_shape(self):
        head = SpinMLPDensityHead(hidden_dim=HIDDEN)
        h_up = torch.randn(N_PROBES, HIDDEN)
        h_dn = torch.randn(N_PROBES, HIDDEN)
        rho_up, rho_dn = head(h_up, h_dn)
        assert rho_up.shape == (N_PROBES,)
        assert rho_dn.shape == (N_PROBES,)


# ---------------------------------------------------------------------------
# SpinKANDensityHead
# ---------------------------------------------------------------------------

class TestSpinKANDensityHead:
    def test_output_shape(self):
        head = SpinKANDensityHead(hidden_dim=HIDDEN, kan_hidden=16)
        h_up = torch.randn(N_PROBES, HIDDEN)
        h_dn = torch.randn(N_PROBES, HIDDEN)
        drho_up, drho_dn = head(h_up, h_dn)
        assert drho_up.shape == (N_PROBES,)
        assert drho_dn.shape == (N_PROBES,)


# ---------------------------------------------------------------------------
# GATFormationEnergyHead
# ---------------------------------------------------------------------------

class TestGATFormationEnergyHead:
    def test_output_shape(self):
        n_graphs = 3
        n_layers = 2
        head = GATFormationEnergyHead(
            atom_dim=ATOM_DIM, n_layers=n_layers, hidden_dim=HIDDEN, n_heads=2
        )
        layer_feats = [torch.randn(N_ATOMS * n_graphs, ATOM_DIM) for _ in range(n_layers)]
        batch_idx = torch.repeat_interleave(
            torch.arange(n_graphs), torch.tensor([N_ATOMS] * n_graphs)
        )
        out = head(layer_feats, batch_idx, n_graphs)
        assert out.shape == (n_graphs,)


# ---------------------------------------------------------------------------
# SpinDensityDataset dummy data
# ---------------------------------------------------------------------------

class TestSpinDensityDataset:
    def test_make_dummy_returns_correct_count(self, dummy_batches):
        assert len(dummy_batches) == 3

    def test_dummy_fields_present(self, dummy_batches):
        b = dummy_batches[0]
        assert b.z.shape == (N_ATOMS,)
        assert b.pos.shape == (N_ATOMS, 3)
        assert b.density_pos.shape == (N_PROBES, 3)
        assert b.rho_up_target.shape == (N_PROBES,)
        assert b.rho_dn_target.shape == (N_PROBES,)

    def test_dummy_density_non_negative(self, dummy_batches):
        for b in dummy_batches:
            assert (b.rho_up_target >= 0).all()
            assert (b.rho_dn_target >= 0).all()

    def test_collate(self, dummy_batches):
        batch = collate_spin_density_batch(dummy_batches)
        assert batch.z.shape[0] == N_ATOMS * 3
        assert batch.density_pos.shape[0] == N_PROBES * 3
        assert batch.n_graphs == 3


# ---------------------------------------------------------------------------
# Full forward pass with stub atomic extractor
# ---------------------------------------------------------------------------

class StubAtomicExtractor(nn.Module):
    def __init__(self, atom_dim=ATOM_DIM, n_layers=N_LAYERS):
        super().__init__()
        self.atom_dim = atom_dim
        self.atom_blocks = nn.ModuleList([nn.Identity() for _ in range(n_layers)])

    def extract_all_layer_features(self, z, pos, edge_index):
        n = z.shape[0]
        return [torch.randn(n, self.atom_dim) for _ in range(len(self.atom_blocks))]

    def parameters(self, recurse=True):
        return iter([])


class TestFullForwardPass:
    def test_forward_no_crash(self):
        from mp_data_pipeline.models.deepaw_v2_model import DeePAWv2Model

        config = SpinChannelConfig(
            hidden_dim=HIDDEN, num_layers=N_LAYERS,
            atom_dim=ATOM_DIM, n_rbf=16,
        )
        extractor = StubAtomicExtractor(atom_dim=ATOM_DIM, n_layers=N_LAYERS)
        model = DeePAWv2Model.build(
            atomic_extractor=extractor,
            atom_dim=ATOM_DIM,
            n_atom_layers=N_LAYERS,
            spin_config=config,
            gat_hidden=HIDDEN,
            gat_n_heads=2,
            kan_hidden=16,
        )

        samples = SpinDensityDataset.make_dummy(
            n_samples=2, n_atoms=N_ATOMS, n_grid_pts=N_PROBES, seed=1
        )
        batch = collate_spin_density_batch(samples)

        outputs = model(batch)

        assert "formation_energy" in outputs
        assert "rho_up" in outputs
        assert "rho_dn" in outputs
        assert outputs["formation_energy"].shape == (2,)
        assert outputs["rho_up"].shape == (N_PROBES * 2,)

    def test_physical_constraints(self):
        """ρ↑ ≥ 0 and ρ↓ ≥ 0 after clamping."""
        from mp_data_pipeline.models.deepaw_v2_model import DeePAWv2Model

        config = SpinChannelConfig(
            hidden_dim=HIDDEN, num_layers=N_LAYERS,
            atom_dim=ATOM_DIM, n_rbf=16,
        )
        extractor = StubAtomicExtractor(atom_dim=ATOM_DIM, n_layers=N_LAYERS)
        model = DeePAWv2Model.build(
            atomic_extractor=extractor,
            atom_dim=ATOM_DIM,
            n_atom_layers=N_LAYERS,
            spin_config=config,
            kan_hidden=16,
        )

        samples = SpinDensityDataset.make_dummy(n_samples=1, n_atoms=N_ATOMS, n_grid_pts=N_PROBES)
        batch = collate_spin_density_batch(samples)

        outputs = model(batch)
        assert (outputs["rho_up"] >= 0).all(), "ρ↑ must be non-negative"
        assert (outputs["rho_dn"] >= 0).all(), "ρ↓ must be non-negative"

    def test_backward_no_nan(self):
        """Loss backward should produce no NaN gradients."""
        from mp_data_pipeline.models.deepaw_v2_model import DeePAWv2Model

        config = SpinChannelConfig(
            hidden_dim=HIDDEN, num_layers=N_LAYERS,
            atom_dim=ATOM_DIM, n_rbf=16,
        )
        extractor = StubAtomicExtractor(atom_dim=ATOM_DIM, n_layers=N_LAYERS)
        model = DeePAWv2Model.build(
            atomic_extractor=extractor,
            atom_dim=ATOM_DIM,
            n_atom_layers=N_LAYERS,
            spin_config=config,
            kan_hidden=16,
        )

        samples = SpinDensityDataset.make_dummy(n_samples=2, n_atoms=N_ATOMS, n_grid_pts=N_PROBES)
        batch = collate_spin_density_batch(samples)

        outputs = model(batch)
        loss = (
            torch.nn.functional.l1_loss(outputs["rho_up"], batch.rho_up_target)
            + torch.nn.functional.l1_loss(outputs["rho_dn"], batch.rho_dn_target)
        )
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not param.grad.isnan().any(), f"NaN gradient in {name}"
