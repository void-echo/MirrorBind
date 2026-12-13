"""Reference-signed pyramidal sulfur potential and tetrahedral mask."""

from __future__ import annotations

import numpy as np
import torch
from boltz.data import const
from boltz.model.potentials.potentials import (
    ChiralAtomPotential,
    Potential,
)


def detect_pyramidal_sulfoxides_from_feats(
    feats: dict,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Zero-Training, Feats-Native Pyramidal 3-Coordinate Chiral Sulfoxide Detector.
    Reads ONLY `feats["ref_pos"]`, `feats["ref_element"]`, `feats["rdkit_bounds_index"]`,
    `feats["rdkit_bounds_bond_mask"]`, `feats["atom_pad_mask"]`, `feats["atom_to_token"]`,
    and `feats["mol_type"]`.

    Detects every ligand heavy sulfur atom (Z == 16) with:
      - heavy-atom bond degree == 3 in the covalent bond graph
      - bonded to at least one oxygen (Z == 8) and two other heavy atoms (typically C/N;
        if multiple O neighbors existed it would be a sulfone/sulfonate with degree >= 4 or
        achiral sym-O2, so we require EXACTLY 1 O neighbor + 2 non-O neighbors, OR 3 heavy
        neighbors where the sulfur pyramid is genuinely non-planar)
      - strictly pyramidal in `feats["ref_pos"]`: normalized signed triple volume
        |u_O . (u_1 x u_2)| >= 0.25 and raw |V_ref| >= 1.0 A^3.

    Orders each quad as (S, O, A1, A2) such that:
        V_ref = (r_O - r_S) . ((r_A1 - r_S) x (r_A2 - r_S)) > 0
    (swapping A1 <-> A2 whenever initial V_ref < 0).

    Returns:
      - idx_arr: (4, M) int64 array of global atom indices [S, O, A1, A2]
      - scale_arr: (M,) float32 array of |V_ref| > 0 (A^3)
      - diag_list: diagnostic dicts per detected sulfoxide center
    """
    atom_pad = feats["atom_pad_mask"][0].bool().detach().cpu().numpy()
    atom_to_token = feats["atom_to_token"][0].float().detach().cpu().numpy()
    mol_type_tok = feats["mol_type"][0].float().detach().cpu().numpy()
    atom_mol_type = np.round(atom_to_token @ mol_type_tok).astype(np.int64)
    lig_mask = atom_pad & (atom_mol_type == const.chain_type_ids["NONPOLYMER"])
    lig_atoms = set(int(i) for i in np.where(lig_mask)[0])
    if not lig_atoms:
        return np.zeros((4, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32), []

    ref_pos = feats["ref_pos"][0].float().detach().cpu().numpy().astype(np.float64)
    ref_elem = feats["ref_element"][0].float().detach().cpu().numpy().argmax(axis=-1)
    pb_idx = feats["rdkit_bounds_index"][0].detach().cpu().numpy()
    pb_bmask = feats["rdkit_bounds_bond_mask"][0].bool().detach().cpu().numpy()
    bond_pairs = pb_idx[:, pb_bmask]

    adj: dict[int, set[int]] = {g: set() for g in lig_atoms}
    for k in range(bond_pairs.shape[1]):
        ga, gb = int(bond_pairs[0, k]), int(bond_pairs[1, k])
        if ga in lig_atoms and gb in lig_atoms and ga != gb:
            adj[ga].add(gb)
            adj[gb].add(ga)

    quads = []
    scales = []
    diags = []

    for g_s in sorted(lig_atoms):
        if int(ref_elem[g_s]) != 16:  # Sulfur Z=16
            continue
        nbrs = sorted(adj[g_s])
        if len(nbrs) != 3:
            continue
        o_nbrs = [n for n in nbrs if int(ref_elem[n]) == 8]
        other_nbrs = [n for n in nbrs if int(ref_elem[n]) != 8]
        # Require pyramidal sulfoxide motif: 1 oxygen + 2 non-oxygen heavy neighbors (e.g. R1-S(=O)-R2)
        if len(o_nbrs) != 1 or len(other_nbrs) != 2:
            continue

        g_o = o_nbrs[0]
        g_1, g_2 = other_nbrs[0], other_nbrs[1]

        p_s = ref_pos[g_s]
        v_o = ref_pos[g_o] - p_s
        v_1 = ref_pos[g_1] - p_s
        v_2 = ref_pos[g_2] - p_s

        n_o = float(np.linalg.norm(v_o))
        n_1 = float(np.linalg.norm(v_1))
        n_2 = float(np.linalg.norm(v_2))
        if min(n_o, n_1, n_2) < 0.8:
            continue

        v_raw = float(np.dot(v_o, np.cross(v_1, v_2)))
        v_hat = v_raw / (n_o * n_1 * n_2 + 1e-12)
        if abs(v_hat) < 0.25 or abs(v_raw) < 1.0:
            continue

        # Orient (S, O, A1, A2) strictly from feats["ref_pos"] so V_ref > 0
        swapped = False
        if v_raw < 0.0:
            g_1, g_2 = g_2, g_1
            v_raw = -v_raw
            v_hat = -v_hat
            swapped = True

        quads.append([g_s, g_o, g_1, g_2])
        scales.append(float(v_raw))
        diags.append(
            {
                "global_S": int(g_s),
                "global_O": int(g_o),
                "global_A1_A2": [int(g_1), int(g_2)],
                "A1_A2_Z": [int(ref_elem[g_1]), int(ref_elem[g_2])],
                "swapped_for_pos_V": swapped,
                "V_ref_A3": round(float(v_raw), 4),
                "V_hat_ref": round(float(v_hat), 4),
                "d_SO_A": round(n_o, 3),
            }
        )

    if not quads:
        return np.zeros((4, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32), []

    return np.array(quads, dtype=np.int64).T, np.array(scales, dtype=np.float32), diags


# 2. Sulfoxide-Safe ChiralAtomPotential (Filters Corrupted Default Sulfur Rows)


class SulfoxideSafeChiralAtomPotential(ChiralAtomPotential):
    """
    Wraps Boltz-2's ChiralAtomPotential and strips any default chiral constraint whose
    center atom (`chiral_atom_index[3]`) is a detected pyramidal 3-coordinate sulfoxide S,
    preventing `boltz/data/parse/schema.py:345`'s legacy-CIP sign-inversion bug from
    fighting `PyramidalSulfoxidePotential`. Identical to default on all C/N/P centers.
    """

    def __init__(self, parameters=None):
        super().__init__(parameters=parameters)
        self._cache_key = None
        self._sulfur_set: set[int] = set()
        self.last_filtered_count = 0

    def compute_args(self, feats, parameters):
        rec = feats.get("record", None)
        ckey = rec[0].id if (rec and len(rec) > 0) else id(feats["ref_pos"])
        if self._cache_key != ckey:
            idx_np, _, _ = detect_pyramidal_sulfoxides_from_feats(feats)
            self._sulfur_set = set(int(x) for x in idx_np[0]) if idx_np.shape[1] > 0 else set()
            self._cache_key = ckey

        chiral_atom_index, (k, lower_bounds, upper_bounds), ref_c, ref_m, neg_m = super().compute_args(
            feats, parameters
        )
        if not self._sulfur_set or chiral_atom_index.shape[1] == 0:
            self.last_filtered_count = 0
            return chiral_atom_index, (k, lower_bounds, upper_bounds), ref_c, ref_m, neg_m

        centers = chiral_atom_index[3].detach().cpu().tolist()
        keep_list = [c not in self._sulfur_set for c in centers]
        self.last_filtered_count = sum(1 for keep in keep_list if not keep)
        if self.last_filtered_count == 0:
            return chiral_atom_index, (k, lower_bounds, upper_bounds), ref_c, ref_m, neg_m

        keep_mask = torch.tensor(keep_list, dtype=torch.bool, device=chiral_atom_index.device)
        return (
            chiral_atom_index[:, keep_mask],
            (k[keep_mask], lower_bounds[keep_mask], upper_bounds[keep_mask]),
            ref_c,
            ref_m,
            neg_m,
        )


# 3. Exact Analytical PyramidalSulfoxidePotential (Verified < 1e-12 vs Autograd)


class PyramidalSulfoxidePotential(Potential):
    """
    Zero-Training, Feats-Native Signed Pyramid Volume Potential for Chiral Sulfoxides.

    For each detected pyramidal sulfoxide quad (S, O, A1, A2) oriented so V_ref > 0:
        a = r_O  - r_S
        b = r_A1 - r_S
        c = r_A2 - r_S
        v(r) = [ a . (b x c) ] / |V_ref|     (v_ref == +1.0, inverted == -1.0)

    Exact analytical derivatives (zero divisions by coords, singularity-free even at v = 0):
        dv/dr_O  = (b x c) / |V_ref|
        dv/dr_A1 = (c x a) / |V_ref|
        dv/dr_A2 = (a x b) / |V_ref|
        dv/dr_S  = -(dv/dr_O + dv/dr_A1 + dv/dr_A2)

    Smooth Huber-capped quadratic flat-bottom energy:
        excess = max(0, lower_bound - v)
        E(v)   = 0.5 * k * excess^2
        dE/dv  = -k * min(excess, cap)

    With lower_bound = 0.72 (plastic window) / 0.60 (fine refinement), any equilibrium
    pyramidal sulfoxide (v ~ 0.90-1.05) experiences IDENTICALLY zero energy and zero force
    """

    def __init__(self, parameters=None):
        super().__init__(parameters=parameters)
        self._cache_key = None
        self._cached = None
        self.last_diag_sulfoxides: list[dict] = []

    def compute_args(self, feats, parameters):
        rec = feats.get("record", None)
        ckey = rec[0].id if (rec and len(rec) > 0) else id(feats["ref_pos"])
        device = feats["ref_pos"].device
        if self._cache_key != ckey:
            idx_np, scale_np, diag = detect_pyramidal_sulfoxides_from_feats(feats)
            self.last_diag_sulfoxides = diag
            idx_t = torch.tensor(idx_np, dtype=torch.long, device=device)
            scale_t = torch.tensor(scale_np, dtype=torch.float32, device=device)
            self._cached = (idx_t, scale_t)
            self._cache_key = ckey

        idx_t, scale_t = self._cached
        if idx_t.device != device:
            idx_t, scale_t = idx_t.to(device), scale_t.to(device)
            self._cached = (idx_t, scale_t)

        m = idx_t.shape[1]
        k_t = torch.ones((m,), dtype=torch.float32, device=device)
        lb_t = torch.full((m,), float(parameters["v_min"]), dtype=torch.float32, device=device)
        cap_t = torch.full(
            (m,), float(parameters.get("grad_cap", 1.2)), dtype=torch.float32, device=device
        )
        return idx_t, (k_t, lb_t, scale_t, cap_t), None, None, None

    def compute_variable(self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False):
        r_s = coords.index_select(-2, index[0])
        r_o = coords.index_select(-2, index[1])
        r_1 = coords.index_select(-2, index[2])
        r_2 = coords.index_select(-2, index[3])

        a = r_o - r_s
        b = r_1 - r_s
        c = r_2 - r_s

        bxc = torch.cross(b, c, dim=-1)
        vol = (a * bxc).sum(dim=-1)  # (B, M) raw signed pyramid volume in A^3

        if not compute_gradient:
            return vol

        cxa = torch.cross(c, a, dim=-1)
        axb = torch.cross(a, b, dim=-1)

        g_o = bxc
        g_1 = cxa
        g_2 = axb
        g_s = -(g_o + g_1 + g_2)

        grad = torch.stack((g_s, g_o, g_1, g_2), dim=1)  # (B, 4, M, 3)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        return vol, grad

    def compute_function(
        self,
        value,
        k,
        lower_bound,
        ref_scale,
        grad_cap,
        negation_mask=None,
        compute_derivative=False,
    ):
        lb = lower_bound.expand_as(value)
        kk = k.expand_as(value)
        sc = ref_scale.to(value.dtype).expand_as(value)
        v_norm = value / sc
        excess = torch.clamp(lb - v_norm, min=0.0)
        energy = 0.5 * kk * (excess**2)
        if not compute_derivative:
            return energy
        cap = grad_cap.expand_as(value)
        dEnergy_dV = -1.0 * kk * torch.minimum(excess, cap) / sc
        return energy, dEnergy_dV


def _unit_test_sulfoxide_gradients():
    """Verify exact analytical gradient of PyramidalSulfoxidePotential vs torch.autograd to < 1e-12"""
    PyramidalSulfoxidePotential()
    torch.manual_seed(2026)
    B, N = 3, 12
    coords = torch.randn(B, N, 3, dtype=torch.float64, requires_grad=True)
    idx = torch.tensor(
        [[0, 4, 8, 2], [1, 5, 9, 3], [2, 6, 10, 7], [3, 7, 11, 9]],
        dtype=torch.long,
    )
    scale = torch.tensor([4.35, 4.93, 4.22, 4.50], dtype=torch.float64)
    k = torch.tensor([1.0, 0.8, 1.2, 0.5], dtype=torch.float64)
    lb = torch.tensor([0.75, 0.75, 0.75, 0.75], dtype=torch.float64)
    # Use large cap so quadratic regime is exact everywhere in autograd test
    cap = torch.tensor([1e6, 1e6, 1e6, 1e6], dtype=torch.float64)

    # 1. End-to-end test via Boltz-2 Potential.compute() and Potential.compute_gradient()
    class _TestSulfoxidePot(PyramidalSulfoxidePotential):
        def __init__(self, idx_, sc_, k_, lb_, cap_):
            super().__init__()
            self._t = (idx_, (k_, lb_, sc_, cap_), None, None, None)

        def compute_args(self, feats, parameters):
            return self._t

    tpot = _TestSulfoxidePot(idx, scale, k, lb, cap)
    e_ag = tpot.compute(coords, {}, {})
    grad_ag = torch.autograd.grad(e_ag.sum(), coords)[0]
    with torch.no_grad():
        grad_an = tpot.compute_gradient(coords.detach(), {}, {})

    max_err = float((grad_ag - grad_an).abs().max().item())
    # 2. Also test exact planar singularity (v == 0.0) via Potential.compute/compute_gradient
    c_flat = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.49, 0.0, 0.0], [-0.9, 1.56, 0.0], [-0.9, -1.56, 0.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    tpot_f = _TestSulfoxidePot(
        torch.tensor([[0], [1], [2], [3]], dtype=torch.long),
        torch.tensor([4.35], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([0.75], dtype=torch.float64),
        torch.tensor([1e6], dtype=torch.float64),
    )
    ef_ag = tpot_f.compute(c_flat, {}, {})
    gf_ag = torch.autograd.grad(ef_ag.sum(), c_flat)[0]
    with torch.no_grad():
        gf_an = tpot_f.compute_gradient(c_flat.detach(), {}, {})
    planar_err = float((gf_ag - gf_an).abs().max().item())
    planar_norm = float(gf_an.norm().item())

    print(
        f"[UNIT-TEST] PyramidalSulfoxidePotential random max |grad_autograd - grad_analytic| = {max_err:.3e}"
    )
    print(
        f"[UNIT-TEST] PyramidalSulfoxidePotential planar (v=0) max_err = {planar_err:.3e} | restoring ||grad|| = {planar_norm:.4f}"
    )
    assert max_err < 1e-12, f"Random gradient mismatch: {max_err}"
    assert planar_err < 1e-12 and planar_norm > 0.5, (
        f"Planar gradient failure: err={planar_err}, norm={planar_norm}"
    )
    print("[UNIT-TEST] PASSED (< 1e-12 EXACT MATCH + NON-SINGULAR AT PLANARITY)")


if __name__ == "__main__":
    _unit_test_sulfoxide_gradients()
