"""Spin density dataset and data structures for DeePAW v1.1.

Defines SpinDensityBatch (the unified input/target container) and
SpinDensityDataset (loader from VASP CHGCAR files or dummy data).

Expected data layout when real data is available:
    materials_data/
    ├── mp-149/
    │   ├── CHGCAR           # VASP CHGCAR: total + spin density
    │   └── metadata.json    # mp_id, formation_energy_per_atom, ...
    ...

CHGCAR spin density split:
    ρ↑ = (total + spin_density) / 2
    ρ↓ = (total - spin_density) / 2
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Batch data container
# ---------------------------------------------------------------------------

@dataclass
class SpinDensityBatch:
    """Unified batch container for DeePAW v1.1 training.

    Atom graph fields (from existing MP pipeline):
        z:         (total_atoms,) int64  atomic numbers
        pos:       (total_atoms, 3) float32  atom positions in Å
        edge_index:(2, total_edges) int64  atom-atom graph edges
        batch:     (total_atoms,) int64  which graph each atom belongs to
        cell:      (n_graphs, 3, 3) float32  unit cell matrices

    Spin density grid fields (new in v1.1):
        density_pos:     (total_probes, 3) float32  probe point positions in Å
        density_batch:   (total_probes,) int64  which graph each probe belongs to
        rho_up_target:   (total_probes,) float32 or None  ρ↑ ground truth
        rho_dn_target:   (total_probes,) float32 or None  ρ↓ ground truth

    Scalar target fields:
        formation_energy:(n_graphs,) float32  formation energy per atom (eV)
        n_electrons:     (n_graphs,) float32  total electron count per structure
    """

    # Atom graph
    z: Tensor
    pos: Tensor
    edge_index: Tensor
    batch: Tensor
    cell: Tensor

    # Probe grid
    density_pos: Tensor
    density_batch: Tensor
    rho_up_target: Optional[Tensor]
    rho_dn_target: Optional[Tensor]

    # Scalar targets
    formation_energy: Tensor
    n_electrons: Tensor

    # ------------------------------------------------------------------
    def to(self, device: torch.device | str):
        """Move all tensors to device in-place (returns self for chaining)."""
        for field_name in self.__dataclass_fields__:
            val = getattr(self, field_name)
            if isinstance(val, Tensor):
                object.__setattr__(self, field_name, val.to(device))
        return self

    # ------------------------------------------------------------------
    @property
    def n_graphs(self) -> int:
        return int(self.batch.max().item()) + 1


# ---------------------------------------------------------------------------
# Collate utility
# ---------------------------------------------------------------------------

def collate_spin_density_batch(samples: List[SpinDensityBatch]) -> SpinDensityBatch:
    """Merge a list of SpinDensityBatch samples into a single batched batch."""
    atom_offset = 0
    probe_offset = 0
    fields = {
        "z": [], "pos": [], "edge_index": [], "batch": [],
        "cell": [], "density_pos": [], "density_batch": [],
        "rho_up_target": [], "rho_dn_target": [],
        "formation_energy": [], "n_electrons": [],
    }
    has_density = samples[0].rho_up_target is not None

    for g_idx, s in enumerate(samples):
        n_atoms = s.z.shape[0]
        n_probes = s.density_pos.shape[0]

        fields["z"].append(s.z)
        fields["pos"].append(s.pos)
        fields["edge_index"].append(s.edge_index + atom_offset)
        fields["batch"].append(torch.full((n_atoms,), g_idx, dtype=torch.long))
        fields["cell"].append(s.cell.unsqueeze(0))
        fields["density_pos"].append(s.density_pos)
        fields["density_batch"].append(torch.full((n_probes,), g_idx, dtype=torch.long))
        fields["formation_energy"].append(s.formation_energy.reshape(1))
        fields["n_electrons"].append(s.n_electrons.reshape(1))

        if has_density:
            fields["rho_up_target"].append(s.rho_up_target)
            fields["rho_dn_target"].append(s.rho_dn_target)

        atom_offset += n_atoms
        probe_offset += n_probes

    return SpinDensityBatch(
        z=torch.cat(fields["z"]),
        pos=torch.cat(fields["pos"]),
        edge_index=torch.cat(fields["edge_index"], dim=1),
        batch=torch.cat(fields["batch"]),
        cell=torch.cat(fields["cell"]),
        density_pos=torch.cat(fields["density_pos"]),
        density_batch=torch.cat(fields["density_batch"]),
        rho_up_target=torch.cat(fields["rho_up_target"]) if has_density else None,
        rho_dn_target=torch.cat(fields["rho_dn_target"]) if has_density else None,
        formation_energy=torch.cat(fields["formation_energy"]),
        n_electrons=torch.cat(fields["n_electrons"]),
    )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SpinDensityDataset(Dataset):
    """Dataset loading spin-charge densities from VASP CHGCAR files.

    When real data is not available, use `SpinDensityDataset.make_dummy()`
    to generate synthetic samples for architecture testing.

    Args:
        data_root:    Root directory containing per-material subdirectories
        n_probe_pts:  Number of probe points to sample per structure
        cutoff:       Graph cutoff radius (Å), must match SpinChannelConfig
        max_neighbors:Maximum atom-atom neighbors per atom
    """

    def __init__(
        self,
        data_root: str | Path,
        n_probe_pts: int = 200,
        cutoff: float = 4.0,
        max_neighbors: int = 20,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.n_probe_pts = n_probe_pts
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors

        self.samples = sorted(
            [d for d in self.data_root.iterdir() if d.is_dir()]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SpinDensityBatch:
        sample_dir = self.samples[idx]
        return self._load_sample(sample_dir)

    def _load_sample(self, sample_dir: Path) -> SpinDensityBatch:
        """Load a single sample from CHGCAR + metadata.json.

        Requires pymatgen >= 2024.1 for CHGCAR parsing.
        """
        try:
            from pymatgen.io.vasp import Chgcar
            from pymatgen.core import Structure
        except ImportError as e:
            raise ImportError("pymatgen required for CHGCAR parsing") from e

        meta_path = sample_dir / "metadata.json"
        with open(meta_path) as f:
            meta = json.load(f)

        chgcar_path = sample_dir / "CHGCAR"
        chgcar = Chgcar.from_file(str(chgcar_path))

        structure: Structure = chgcar.structure
        n_atoms = len(structure)

        # Atomic positions and numbers
        pos = torch.tensor(
            structure.cart_coords, dtype=torch.float32
        )
        z = torch.tensor(
            [s.number for s in structure.species], dtype=torch.long
        )
        cell = torch.tensor(
            structure.lattice.matrix, dtype=torch.float32
        )

        # Build atom-atom graph via ASE
        edge_index = self._build_atom_graph(pos, cell)

        # Sample probe points uniformly in the unit cell
        frac_coords = torch.rand(self.n_probe_pts, 3)
        density_pos = torch.tensor(
            structure.lattice.get_cartesian_coords(frac_coords.numpy()),
            dtype=torch.float32,
        )

        # Interpolate spin densities at probe points
        rho_up, rho_dn = self._interpolate_spin_density(chgcar, frac_coords)

        formation_energy = torch.tensor(
            meta.get("formation_energy_per_atom", 0.0), dtype=torch.float32
        )
        n_electrons = torch.tensor(
            sum(s.number for s in structure.species), dtype=torch.float32
        )

        return SpinDensityBatch(
            z=z, pos=pos, edge_index=edge_index,
            batch=torch.zeros(n_atoms, dtype=torch.long),
            cell=cell,
            density_pos=density_pos,
            density_batch=torch.zeros(self.n_probe_pts, dtype=torch.long),
            rho_up_target=rho_up,
            rho_dn_target=rho_dn,
            formation_energy=formation_energy,
            n_electrons=n_electrons,
        )

    def _build_atom_graph(self, pos: Tensor, cell: Tensor) -> Tensor:
        """Build atom-atom graph edges using ASE neighbor list."""
        from ase import Atoms
        from ase.neighborlist import neighbor_list

        atoms = Atoms(
            numbers=torch.ones(pos.shape[0], dtype=torch.long).numpy(),
            positions=pos.numpy(),
            cell=cell.numpy(),
            pbc=True,
        )
        src, dst = neighbor_list("ij", atoms, self.cutoff, self_interaction=False)
        edge_index = torch.tensor(
            np.stack([src, dst]), dtype=torch.long
        )
        return edge_index

    @staticmethod
    def _interpolate_spin_density(chgcar, frac_coords: Tensor):
        """Trilinearly interpolate CHGCAR spin density at fractional coordinates.

        CHGCAR data layout:
          - chgcar.data['total']:   total density  = ρ↑ + ρ↓
          - chgcar.data['diff']:    spin  density  = ρ↑ - ρ↓  (if spin-polarized)
        """
        total = torch.tensor(
            np.array(chgcar.data["total"]), dtype=torch.float32
        )
        volume = abs(float(np.linalg.det(np.array(chgcar.structure.lattice.matrix))))

        if "diff" in chgcar.data:
            diff = torch.tensor(
                np.array(chgcar.data["diff"]), dtype=torch.float32
            )
        else:
            diff = torch.zeros_like(total)

        # Normalize to electrons/Å³
        grid_vol = volume / total.numel()
        total = total * grid_vol
        diff = diff * grid_vol

        nx, ny, nz = total.shape
        # Convert frac coords to grid indices
        ix = (frac_coords[:, 0] * nx).long() % nx
        iy = (frac_coords[:, 1] * ny).long() % ny
        iz = (frac_coords[:, 2] * nz).long() % nz

        total_pts = total[ix, iy, iz]
        diff_pts = diff[ix, iy, iz]

        rho_up = (total_pts + diff_pts) / 2.0
        rho_dn = (total_pts - diff_pts) / 2.0

        # Ensure non-negative (numerical noise)
        rho_up = rho_up.clamp(min=0.0)
        rho_dn = rho_dn.clamp(min=0.0)

        return rho_up, rho_dn

    # ------------------------------------------------------------------
    @classmethod
    def make_dummy(
        cls,
        n_samples: int = 4,
        n_atoms: int = 8,
        n_grid_pts: int = 100,
        cutoff: float = 4.0,
        seed: int = 42,
        with_density: bool = True,
    ) -> List[SpinDensityBatch]:
        """Generate synthetic SpinDensityBatch samples for testing.

        Does NOT create a Dataset instance; returns a plain list of batches.

        Args:
            n_samples:    Number of synthetic structures
            n_atoms:      Atoms per structure
            n_grid_pts:   Probe points per structure
            cutoff:       Graph cutoff for building random edges
            seed:         RNG seed for reproducibility
            with_density: Whether to include rho targets (set False to test
                          inference-only forward without density supervision)

        Returns:
            List[SpinDensityBatch] of length n_samples
        """
        rng = torch.Generator()
        rng.manual_seed(seed)

        samples = []
        for i in range(n_samples):
            # Random crystal: atoms in a ~5Å cubic box
            cell_a = 5.0 + i * 0.5
            cell = torch.eye(3) * cell_a

            pos = torch.rand(n_atoms, 3, generator=rng) * cell_a
            z = torch.randint(1, 50, (n_atoms,), generator=rng)

            # Build simple radius-based edges (ignore PBC for dummy)
            diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # (N,N,3)
            dist = diff.norm(dim=-1)                     # (N,N)
            mask = (dist < cutoff) & (dist > 0)
            src, dst = mask.nonzero(as_tuple=True)
            edge_index = torch.stack([src, dst], dim=0)

            # Probe points randomly distributed in cell
            density_pos = torch.rand(n_grid_pts, 3, generator=rng) * cell_a

            # Dummy spin densities: smooth positive values
            if with_density:
                rho_up = torch.rand(n_grid_pts, generator=rng).abs() * 0.1
                rho_dn = torch.rand(n_grid_pts, generator=rng).abs() * 0.08
            else:
                rho_up = None
                rho_dn = None

            samples.append(SpinDensityBatch(
                z=z, pos=pos, edge_index=edge_index,
                batch=torch.zeros(n_atoms, dtype=torch.long),
                cell=cell,
                density_pos=density_pos,
                density_batch=torch.zeros(n_grid_pts, dtype=torch.long),
                rho_up_target=rho_up,
                rho_dn_target=rho_dn,
                formation_energy=torch.randn(1, generator=rng).squeeze(),
                n_electrons=torch.tensor(float(z.sum().item())),
            ))

        return samples
