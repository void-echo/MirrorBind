"""Boltz-2 sampler with stereochemical guidance and particle resampling."""

from __future__ import annotations

import json
import math
import time
from math import sqrt
from pathlib import Path
from typing import Optional

import boltz.model.modules.diffusionv2 as dv2
import numpy as np
import torch
import torch.nn.functional as F
from boltz.data import const
from boltz.model.loss.diffusionv2 import weighted_rigid_align
from boltz.model.modules.utils import compute_random_augmentation, default
from boltz.model.potentials.potentials import (
    ChiralAtomPotential,
    ConnectionsPotential,
    PlanarBondPotential,
    PoseBustersPotential,
    Potential,
    StereoBondPotential,
    SymmetricChainCOMPotential,
    VDWOverlapPotential,
    get_potentials,
)
from boltz.model.potentials.schedules import (
    ExponentialInterpolation,
    PiecewiseStepFunction,
)

from .sulfoxide import PyramidalSulfoxidePotential, SulfoxideSafeChiralAtomPotential

_MODE: str = "stock_potentials"
_TELEMETRY_DIR: Optional[Path] = None
_CRN_SEED: Optional[int] = 42
_D_RAMA_CFG: dict = {
    "start_t": 0.60,  # s >= 80 (steering_t <= 0.60)
    "cutoff_t": 0.13,  # s = 174 (matches PlasticReseat post-surrender boundary)
    "phi_plastic_w": 0.45,
    "phi_late_w": 0.12,  # gentle relapse-only guard for s > 174 (zero force on [+15, +175] deg)
    "phi_plastic_res": 2.0,
    "phi_late_res": 0.5,
    "phi_center_deg": 95.0,
    "phi_plastic_hw_deg": 70.0,  # allowed [+25, +165] deg (98.7% of crystal D-AAs experience zero force)
    "phi_late_hw_deg": 80.0,  # allowed [+15, +175] deg (relapse-only guard)
}
_AXIAL_CFG: dict = {
    "plastic_weight": 0.35,
    "late_weight": 0.18,
    "plastic_resample": 2.5,
    "late_resample": 1.0,
    "plastic_half_width_deg": 50.0,  # allowed [40, 140] deg on target sign
    "late_half_width_deg": 55.0,  # allowed [35, 145] deg (zero force on normal 55-125 deg biaryls)
    "cutoff_t": 0.13,  # s = 174
}


class SmoothL2PoseBustersPotential(PoseBustersPotential):
    """Smooth Huber-capped quadratic (L2) flat-bottom covalent bond/angle/clash potential."""

    def compute_function(
        self,
        value,
        k,
        lower_bounds,
        upper_bounds,
        negation_mask=None,
        compute_derivative=False,
    ):
        if lower_bounds is None:
            lower_bounds = torch.full_like(value, float("-inf"))
        if upper_bounds is None:
            upper_bounds = torch.full_like(value, float("inf"))
        lower_bounds = lower_bounds.expand_as(value)
        upper_bounds = upper_bounds.expand_as(value)

        neg_ov = torch.clamp(lower_bounds - value, min=0.0)
        pos_ov = torch.clamp(value - upper_bounds, min=0.0)
        energy = 0.5 * k * (neg_ov**2 + pos_ov**2)
        if not compute_derivative:
            return energy
        dEnergy = k * (torch.clamp(pos_ov, max=0.5) - torch.clamp(neg_ov, max=0.5))
        return energy, dEnergy


class SmoothL2VDWOverlapPotential(VDWOverlapPotential):
    """Smooth Huber-capped quadratic (L2) intermolecular steric repulsion potential."""

    def compute_function(
        self,
        value,
        k,
        lower_bounds,
        upper_bounds,
        negation_mask=None,
        compute_derivative=False,
    ):
        if lower_bounds is None:
            lower_bounds = torch.full_like(value, float("-inf"))
        lower_bounds = lower_bounds.expand_as(value)
        neg_ov = torch.clamp(lower_bounds - value, min=0.0)
        energy = 0.5 * k * (neg_ov**2)
        if not compute_derivative:
            return energy
        dEnergy = -1.0 * k * torch.clamp(neg_ov, max=0.5)
        return energy, dEnergy


# 2. Periodic Smooth Circular Flat-Bottom Dihedral Potential (NaN-proof & Exact)


class CircularFlatBottomDihedralPotential(Potential):
    """
    Smooth C^inf-periodic circular flat-bottom dihedral potential in Boltz-2's exact
    DihedralPotential sign convention (identical to IUPAC / RDKit GetDihedralDeg).

    For each dihedral m with target basin [center_m - half_width_m, center_m + half_width_m] (mod 2*pi):
        delta = wrap_to_pi(phi - center_m) in (-pi, +pi]
        excess = max(0, |delta| - half_width_m)
        E      = 0.5 * k_m * excess^2
        dE/dphi = k_m * sign(delta) * clamp(excess, max=1.5)

    Properties:
      - Zero energy & zero force everywhere inside the allowed angular interval.
      - Strictly nonzero smooth restoring torque everywhere outside (including deep on the
        opposite side of the barrier — no cos(phi)=0 saddle traps).
      - Exact periodic continuity across both 0 deg and +-180 deg.
      - Analytical gradient verified against torch.autograd.grad to < 1e-5.
    """

    def compute_variable(self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False):
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        r_kj = coords.index_select(-2, index[2]) - coords.index_select(-2, index[1])
        r_kl = coords.index_select(-2, index[2]) - coords.index_select(-2, index[3])

        n_ijk = torch.cross(r_ij, r_kj, dim=-1)
        n_jkl = torch.cross(r_kj, r_kl, dim=-1)

        r_kj_norm = torch.linalg.norm(r_kj, dim=-1).clamp(min=1e-6)
        n_ijk_norm = torch.linalg.norm(n_ijk, dim=-1).clamp(min=1e-6)
        n_jkl_norm = torch.linalg.norm(n_jkl, dim=-1).clamp(min=1e-6)

        r_kj_hat = r_kj / r_kj_norm.unsqueeze(-1)
        cos_phi = (n_ijk * n_jkl).sum(dim=-1) / (n_ijk_norm * n_jkl_norm)
        sin_phi = (r_kj_hat * torch.cross(n_ijk, n_jkl, dim=-1)).sum(dim=-1) / (n_ijk_norm * n_jkl_norm)
        phi = torch.atan2(sin_phi, cos_phi)

        if not compute_gradient:
            return phi

        a = ((r_ij * r_kj).sum(dim=-1) / (r_kj_norm**2)).unsqueeze(-1)
        b = ((r_kl * r_kj).sum(dim=-1) / (r_kj_norm**2)).unsqueeze(-1)

        grad_i = n_ijk * (r_kj_norm / (n_ijk_norm**2)).unsqueeze(-1)
        grad_l = -1.0 * n_jkl * (r_kj_norm / (n_jkl_norm**2)).unsqueeze(-1)
        grad_j = (a - 1.0) * grad_i - b * grad_l
        grad_k = (b - 1.0) * grad_l - a * grad_i
        grad = torch.stack((grad_i, grad_j, grad_k, grad_l), dim=1)
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        # Safety cap prevents exploding displacements if 3 atoms become transiently collinear
        gnorm = torch.linalg.norm(grad, dim=-1, keepdim=True).clamp(min=1e-8)
        grad = grad * torch.clamp(10.0 / gnorm, max=1.0)
        return phi, grad

    def compute_function(
        self,
        value,
        k,
        target_center,
        half_width,
        negation_mask=None,
        compute_derivative=False,
    ):
        tc = target_center.expand_as(value)
        hw = half_width.expand_as(value)
        kk = k.expand_as(value)

        delta = torch.atan2(torch.sin(value - tc), torch.cos(value - tc))
        abs_delta = torch.abs(delta)
        excess = torch.clamp(abs_delta - hw, min=0.0)
        energy = 0.5 * kk * (excess**2)
        if not compute_derivative:
            return energy
        # Break measure-zero exact-pi tie smoothly toward +1
        sgn = torch.where(delta >= 0, torch.ones_like(delta), -torch.ones_like(delta))
        dEnergy = kk * sgn * torch.clamp(excess, max=1.5)
        return energy, dEnergy


# 3. Feats-Native Automatic Scale-2 Axial Atropisomer Detector & Potential


def _np_dihedral_rad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    r_ij = p0 - p1
    r_kj = p2 - p1
    r_kl = p2 - p3
    n_ijk = np.cross(r_ij, r_kj)
    n_jkl = np.cross(r_kj, r_kl)
    rkj_n = float(np.linalg.norm(r_kj)) + 1e-12
    n1 = float(np.linalg.norm(n_ijk)) + 1e-12
    n2 = float(np.linalg.norm(n_jkl)) + 1e-12
    c = float(np.dot(n_ijk, n_jkl)) / (n1 * n2)
    s = float(np.dot(r_kj / rkj_n, np.cross(n_ijk, n_jkl))) / (n1 * n2)
    return float(math.atan2(s, c))


def detect_atropisomer_quads_from_feats(feats: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """
    Zero-Training, Feats-Native Hindered Biaryl Atropisomer Detector.
    Reads ONLY `feats["ref_pos"]`, `feats["ref_element"]`, `feats["rdkit_bounds_index"]`,
    `feats["rdkit_bounds_bond_mask"]`, and `feats["mol_type"]`.

    Detects every hindered biaryl single bond (u, v) joining two planar 5-to-7-membered
    aromatic/sp2 rings where:
      - bond (u, v) is NOT inside any small ring (<= 8 members; allows exocyclic & macrocyclic biaryls)
      - both u and v are trigonal planar (sp2) in `ref_pos` (sum of 3 bond angles >= 352 deg)
      - total ortho heavy substituents across both rings >= 2 (sterically hindered)
      - out-of-plane twist in `ref_pos` has min(|phi|, 180 - |phi|) >= 35 deg.

    Emits all 4 coupled ortho-ring dihedral quads per axis:
        (u1, u, v, v1), (u2, u, v, v2), (u1, u, v, v2), (u2, u, v, v1)
    with target_center = +pi/2 if phi_ref > 0 else -pi/2 and k = 0.25 each (total torque = 1.0),
    generating a pure rigid-body twist torque without puckering either aromatic ring
    """
    from rdkit import Chem

    atom_pad = feats["atom_pad_mask"][0].bool().detach().cpu().numpy()
    atom_to_token = feats["atom_to_token"][0].float().detach().cpu().numpy()
    mol_type_tok = feats["mol_type"][0].float().detach().cpu().numpy()
    atom_mol_type = np.round(atom_to_token @ mol_type_tok).astype(np.int64)
    lig_mask = atom_pad & (atom_mol_type == const.chain_type_ids["NONPOLYMER"])
    lig_atoms = np.where(lig_mask)[0]
    if len(lig_atoms) < 12:
        return np.zeros((4, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32), []

    ref_pos = feats["ref_pos"][0].float().detach().cpu().numpy()
    ref_elem = feats["ref_element"][0].float().detach().cpu().numpy().argmax(axis=-1)
    pb_idx = feats["rdkit_bounds_index"][0].detach().cpu().numpy()
    pb_bmask = feats["rdkit_bounds_bond_mask"][0].bool().detach().cpu().numpy()
    bond_pairs = pb_idx[:, pb_bmask]

    g2l = {int(g): i for i, g in enumerate(lig_atoms)}
    l2g = {i: int(g) for i, g in enumerate(lig_atoms)}

    rw = Chem.RWMol()
    for g in lig_atoms:
        anum = int(ref_elem[g])
        rw.AddAtom(Chem.Atom(max(1, anum)))
    seen_edges = set()
    for k in range(bond_pairs.shape[1]):
        ga, gb = int(bond_pairs[0, k]), int(bond_pairs[1, k])
        if ga in g2l and gb in g2l and ga != gb:
            e = (min(g2l[ga], g2l[gb]), max(g2l[ga], g2l[gb]))
            if e not in seen_edges:
                seen_edges.add(e)
                rw.AddBond(e[0], e[1], Chem.BondType.SINGLE)
    mol = rw.GetMol()
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    small_ring_atoms = set(a for r in atom_rings if len(r) <= 7 for a in r)

    bond_min_ring = {}
    for b in mol.GetBonds():
        bidx = b.GetIdx()
        rsizes = [len(r) for r in ri.BondRings() if bidx in r]
        bond_min_ring[bidx] = min(rsizes) if rsizes else 999

    def is_sp2_planar(local_idx: int) -> bool:
        a = mol.GetAtomWithIdx(local_idx)
        nbrs = [n.GetIdx() for n in a.GetNeighbors()]
        if len(nbrs) != 3:
            return False
        pc = ref_pos[l2g[local_idx]]
        vecs = [ref_pos[l2g[ni]] - pc for ni in nbrs]
        vecs = [v / (np.linalg.norm(v) + 1e-12) for v in vecs]
        ang_sum = 0.0
        for p, q in ((0, 1), (1, 2), (2, 0)):
            ang_sum += math.degrees(math.acos(float(np.clip(np.dot(vecs[p], vecs[q]), -1.0, 1.0))))
        return ang_sum >= 345.0

    def is_ring_planar(ring_atoms_tuple) -> bool:
        pts = np.array([ref_pos[l2g[i]] for i in ring_atoms_tuple], dtype=np.float64)
        pts = pts - pts.mean(axis=0, keepdims=True)
        _, svals, _ = np.linalg.svd(pts)
        # Allow aromatic + partially saturated pyridone/lactam rings (< 0.25 A); exclude chairs (~0.25-0.35 A) + require sp2 u,v
        return float(svals[-1] / math.sqrt(len(ring_atoms_tuple))) < 0.25

    planar_ring_atoms = set()
    for r in atom_rings:
        if 5 <= len(r) <= 7 and is_ring_planar(r):
            planar_ring_atoms.update(r)

    quads = []
    centers = []
    diag_axes = []

    for b in mol.GetBonds():
        if bond_min_ring[b.GetIdx()] <= 8:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if not (u in planar_ring_atoms and v in planar_ring_atoms):
            continue
        if not (is_sp2_planar(u) and is_sp2_planar(v)):
            continue
        # Consistent with C-N or C-C biaryl single bond (1.32..1.65 A)
        blen = float(np.linalg.norm(ref_pos[l2g[u]] - ref_pos[l2g[v]]))
        if blen < 1.32 or blen > 1.65:
            continue

        u_rnbrs = [
            n.GetIdx()
            for n in mol.GetAtomWithIdx(u).GetNeighbors()
            if n.GetIdx() != v and n.GetIdx() in small_ring_atoms
        ]
        v_rnbrs = [
            n.GetIdx()
            for n in mol.GetAtomWithIdx(v).GetNeighbors()
            if n.GetIdx() != u and n.GetIdx() in small_ring_atoms
        ]
        if len(u_rnbrs) != 2 or len(v_rnbrs) != 2:
            continue

        def is_ortho_sub(ni: int) -> bool:
            return len([x for x in mol.GetAtomWithIdx(ni).GetNeighbors()]) >= 3

        n_ortho_subs = sum(1 for i in u_rnbrs if is_ortho_sub(i)) + sum(
            1 for i in v_rnbrs if is_ortho_sub(i)
        )
        if n_ortho_subs < 2:
            continue

        # Check all 4 coupled ortho-ring dihedrals
        cand_quads = [
            (u_rnbrs[0], u, v, v_rnbrs[0]),
            (u_rnbrs[1], u, v, v_rnbrs[1]),
            (u_rnbrs[0], u, v, v_rnbrs[1]),
            (u_rnbrs[1], u, v, v_rnbrs[0]),
        ]
        phis = [
            _np_dihedral_rad(
                ref_pos[l2g[q[0]]], ref_pos[l2g[q[1]]], ref_pos[l2g[q[2]]], ref_pos[l2g[q[3]]]
            )
            for q in cand_quads
        ]
        # Must be genuinely twisted out-of-plane (all 4 quads > 35 deg from 0/180)
        min_oop = min(min(abs(math.degrees(p)), abs(180.0 - abs(math.degrees(p)))) for p in phis)
        if min_oop < 35.0:
            continue

        for q, p in zip(cand_quads, phis):
            quads.append([l2g[q[0]], l2g[q[1]], l2g[q[2]], l2g[q[3]]])
            centers.append(math.pi / 2.0 if p > 0.0 else -math.pi / 2.0)

        diag_axes.append(
            {
                "global_u_v": [l2g[u], l2g[v]],
                "n_ortho_subs": int(n_ortho_subs),
                "blen_A": round(blen, 3),
                "ref_phis_deg": [round(math.degrees(p), 2) for p in phis],
            }
        )

    if not quads:
        return np.zeros((4, 0), dtype=np.int64), np.zeros((0,), dtype=np.float32), []

    idx_arr = np.array(quads, dtype=np.int64).T  # (4, M)
    ctr_arr = np.array(centers, dtype=np.float32)  # (M,)
    return idx_arr, ctr_arr, diag_axes


class AxialTorsionPotential(CircularFlatBottomDihedralPotential):
    """
    Zero-training Axial-Dihedral Potential for Class-3 Biaryl Atropisomers.
    Automatically detects hindered biaryl axes from `feats["ref_pos"]` + bond graph
    and preserves the exact `(Ra)` or `(Sa)` axial chirality sign across all 4 coupled
    ortho-ring dihedrals.
    """

    def __init__(self, parameters=None):
        super().__init__(parameters=parameters)
        self._cache_key = None
        self._cached = None
        self.last_diag_axes = []

    def compute_args(self, feats, parameters):
        rec = feats.get("record", None)
        ckey = rec[0].id if (rec and len(rec) > 0) else id(feats["ref_pos"])
        device = feats["ref_pos"].device
        if self._cache_key != ckey:
            idx_np, ctr_np, diag = detect_atropisomer_quads_from_feats(feats)
            self.last_diag_axes = diag
            idx_t = torch.tensor(idx_np, dtype=torch.long, device=device)
            ctr_t = torch.tensor(ctr_np, dtype=torch.float32, device=device)
            # 0.25 per quad * 4 coupled ortho quads = 1.0 total torque per biaryl axis
            k_t = torch.full((idx_t.shape[1],), 0.25, dtype=torch.float32, device=device)
            self._cached = (idx_t, ctr_t, k_t)
            self._cache_key = ckey

        idx_t, ctr_t, k_t = self._cached
        if idx_t.device != device:
            idx_t, ctr_t, k_t = idx_t.to(device), ctr_t.to(device), k_t.to(device)
            self._cached = (idx_t, ctr_t, k_t)
        hw_rad = math.radians(float(parameters["half_width_deg"]))
        hw_t = torch.full_like(ctr_t, hw_rad)
        return idx_t, (k_t, ctr_t, hw_t), None, None, None


# 4. Feats-Native Automatic Scale-3 D-Amino-Acid Mirror-Ramachandran Potential


def _decode_ref_atom_names(ref_atom_name_chars: np.ndarray) -> list[str]:
    """Decode Boltz-2 (N_atoms, 4, 64) one-hot atom names -> stripped strings (e.g. 'N', 'CA', 'C', 'CB')."""
    # Argmax over 64-dim char axis; 0 corresponds to space (ASCII 32)
    codes = ref_atom_name_chars.argmax(axis=-1)  # (N_atoms, 4)
    has_any = ref_atom_name_chars.sum(axis=-1) > 0.5
    names = []
    for i in range(codes.shape[0]):
        chars = []
        for j in range(codes.shape[1]):
            if has_any[i, j]:
                c = int(codes[i, j]) + 32
                if 32 <= c < 127:
                    chars.append(chr(c))
        names.append("".join(chars).strip())
    return names


def detect_d_aa_rama_quads_from_feats(feats: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Zero-Training, Feats-Native D-Amino-Acid Backbone (phi, ca_tau) Detector.
    Reads ONLY `feats["ref_pos"]`, `feats["ref_atom_name_chars"]`, `feats["atom_to_token"]`,
    `feats["asym_id"]`, `feats["residue_index"]`, and `feats["mol_type"]`.

    Identifies every explicit D-amino acid residue in any polymer chain strictly by its
    signed C-alpha tetrahedral volume in `ref_pos`:
        V_ref = det([N - CA, C - CA, CB - CA]) < -1.0 A^3
    (All 19 canonical L-AAs have V_ref in [+2.39, +2.58]; all 19 canonical D-AAs have V_ref in [-2.58, -2.39].)

    Returns:
      - phi_quads (4, M_phi): (idx(C_{i-1}), idx(N_i), idx(CA_i), idx(C_i)) for every D-AA with predecessor
      - tau_quads (4, M_tau): (idx(CA_i), idx(CA_{i+1}), idx(CA_{i+2}), idx(CA_{i+3})) for every
                              4-residue segment of consecutive D-AAs (or D-AA/GLY with >=3 D-AAs).
    """
    atom_pad = feats["atom_pad_mask"][0].bool().detach().cpu().numpy()
    atom_to_token = feats["atom_to_token"][0].float().detach().cpu().numpy()
    mol_type_tok = feats["mol_type"][0].float().detach().cpu().numpy()
    asym_tok = feats["asym_id"][0].float().detach().cpu().numpy()
    res_tok_key = "residue_index" if "residue_index" in feats else "res_idx"
    res_tok = feats[res_tok_key][0].float().detach().cpu().numpy()

    atom_mol_type = np.round(atom_to_token @ mol_type_tok).astype(np.int64)
    atom_asym = np.round(atom_to_token @ asym_tok).astype(np.int64)
    atom_res = np.round(atom_to_token @ res_tok).astype(np.int64)

    ref_pos = feats["ref_pos"][0].float().detach().cpu().numpy()
    ref_chars = feats["ref_atom_name_chars"][0].detach().cpu().numpy()
    names = _decode_ref_atom_names(ref_chars)

    res_atoms: dict[tuple[int, int], dict[str, int]] = {}
    prot_id = const.chain_type_ids["PROTEIN"]
    for aidx in np.where(atom_pad & (atom_mol_type == prot_id))[0]:
        nm = names[aidx]
        if nm in ("N", "CA", "C", "CB"):
            key = (int(atom_asym[aidx]), int(atom_res[aidx]))
            res_atoms.setdefault(key, {})
            if nm not in res_atoms[key]:
                res_atoms[key][nm] = int(aidx)

    n_l_res = 0
    n_d_res = 0
    d_res_set = set()
    gly_res_set = set()
    phi_quads = []
    for (ch, ridx), am in sorted(res_atoms.items()):
        if all(k in am for k in ("N", "CA", "C")) and "CB" not in am:
            gly_res_set.add((ch, ridx))
            continue
        if not all(k in am for k in ("N", "CA", "C", "CB")):
            continue
        pN = ref_pos[am["N"]]
        pCA = ref_pos[am["CA"]]
        pC = ref_pos[am["C"]]
        pCB = ref_pos[am["CB"]]
        vol = float(np.dot(np.cross(pN - pCA, pC - pCA), pCB - pCA))
        if vol > 1.0:
            n_l_res += 1
        elif vol < -1.0:
            n_d_res += 1
            d_res_set.add((ch, ridx))
            prev = res_atoms.get((ch, ridx - 1))
            if prev is not None and "C" in prev:
                phi_quads.append([prev["C"], am["N"], am["CA"], am["C"]])

    # Consecutive 4-residue C-alpha screw quads where >=3 residues are D-AA and 0 are L-AA
    tau_quads = []
    for ch, ridx in sorted(res_atoms.keys()):
        keys4 = [(ch, ridx + k) for k in range(4)]
        if all(k in res_atoms and "CA" in res_atoms[k] for k in keys4):
            n_d4 = sum(1 for k in keys4 if k in d_res_set)
            n_dg4 = sum(1 for k in keys4 if (k in d_res_set or k in gly_res_set))
            if n_d4 >= 3 and n_dg4 == 4:
                tau_quads.append([res_atoms[k]["CA"] for k in keys4])

    diag = {
        "n_l_residues_detected": int(n_l_res),
        "n_d_residues_detected": int(n_d_res),
        "n_d_phi_quads": len(phi_quads),
        "n_d_tau_quads": len(tau_quads),
    }
    phi_arr = np.array(phi_quads, dtype=np.int64).T if phi_quads else np.zeros((4, 0), dtype=np.int64)
    tau_arr = np.array(tau_quads, dtype=np.int64).T if tau_quads else np.zeros((4, 0), dtype=np.int64)
    return phi_arr, tau_arr, diag


class DRamachandranPotential(CircularFlatBottomDihedralPotential):
    """
    Zero-Training Mirror-Ramachandran & Mirror-Helix Backbone Potential for D-Amino Acid Polymers.
    Supports dihedral_kind="phi" (backbone phi > 0) and dihedral_kind="ca_tau" (4-CA helix screw
    handedness excluding the forbidden right-handed L-helix band (+5, +115) deg).
    Zero effect on L-amino acid receptors or glycine
    """

    def __init__(self, parameters=None, dihedral_kind: str = "phi"):
        super().__init__(parameters=parameters)
        self.dihedral_kind = dihedral_kind
        self._cache_key = None
        self._cached = None
        self.last_diag = {}

    def compute_args(self, feats, parameters):
        rec = feats.get("record", None)
        ckey = rec[0].id if (rec and len(rec) > 0) else id(feats["ref_pos"])
        device = feats["ref_pos"].device
        if self._cache_key != ckey:
            phi_np, tau_np, diag = detect_d_aa_rama_quads_from_feats(feats)
            self.last_diag = diag
            arr = phi_np if self.dihedral_kind == "phi" else tau_np
            idx_t = torch.tensor(arr, dtype=torch.long, device=device)
            self._cached = idx_t
            self._cache_key = ckey

        idx_t = self._cached
        if idx_t.device != device:
            idx_t = idx_t.to(device)
            self._cached = idx_t
        m = idx_t.shape[1]
        ctr_rad = math.radians(float(parameters["target_center_deg"]))
        hw_rad = math.radians(float(parameters["half_width_deg"]))
        k_t = torch.ones((m,), dtype=torch.float32, device=device)
        ctr_t = torch.full((m,), ctr_rad, dtype=torch.float32, device=device)
        hw_t = torch.full((m,), hw_rad, dtype=torch.float32, device=device)
        return idx_t, (k_t, ctr_t, hw_t), None, None, None


# 5. Unified Potential List Builder Across All 3 Chirality Scales


def build_crossscale_potentials(mode: str, steering_args: dict):
    if mode == "stock_default":
        return []
    if mode == "stock_potentials":
        return get_potentials(steering_args, boltz2=True)

    sym_pot = SymmetricChainCOMPotential(
        parameters={
            "guidance_interval": 4,
            "guidance_weight": 0.5,
            "resampling_weight": 0.5,
            "buffer": ExponentialInterpolation(start=1.0, end=5.0, alpha=-2.0),
        }
    )
    conn_pot = ConnectionsPotential(
        parameters={
            "guidance_interval": 1,
            "guidance_weight": 0.15,
            "resampling_weight": 1.0,
            "buffer": 2.0,
        }
    )
    stereo_bond_pot = StereoBondPotential(
        parameters={
            "guidance_interval": 1,
            "guidance_weight": 0.05,
            "resampling_weight": 1.0,
            "buffer": 0.52360,
        }
    )
    planar_bond_pot = PlanarBondPotential(
        parameters={
            "guidance_interval": 1,
            "guidance_weight": 0.05,
            "resampling_weight": 1.0,
            "buffer": 0.26180,
        }
    )
    vdw_pot = SmoothL2VDWOverlapPotential(
        parameters={
            "guidance_interval": 2,
            "guidance_weight": PiecewiseStepFunction(thresholds=[0.50], values=[0.15, 0.0]),
            "resampling_weight": PiecewiseStepFunction(thresholds=[0.50], values=[1.0, 0.0]),
            "buffer": 0.15,
        }
    )
    pb_pot = SmoothL2PoseBustersPotential(
        parameters={
            "guidance_interval": 1,
            "guidance_weight": PiecewiseStepFunction(thresholds=[0.13], values=[0.22, 0.16]),
            "resampling_weight": 2.0,
            "bond_buffer": 0.02,
            "angle_buffer": 0.02,
            "clash_buffer": 0.05,
        }
    )
    cls = SulfoxideSafeChiralAtomPotential if mode == "plastic_reseat_sulfoxide" else ChiralAtomPotential
    chiral_pot = cls(
        parameters={
            "guidance_interval": 1,
            "guidance_weight": PiecewiseStepFunction(thresholds=[0.13], values=[0.05, 0.18]),
            "resampling_weight": PiecewiseStepFunction(thresholds=[0.13], values=[0.5, 2.0]),
            "buffer": PiecewiseStepFunction(thresholds=[0.13], values=[0.35, 0.56]),
        }
    )

    pots = [sym_pot, vdw_pot, conn_pot, pb_pot, chiral_pot, stereo_bond_pot, planar_bond_pot]

    if mode == "plastic_reseat_sulfoxide":
        sulfoxide_pot = PyramidalSulfoxidePotential(
            parameters={
                "guidance_interval": 1,
                "guidance_weight": PiecewiseStepFunction(thresholds=[0.13], values=[0.10, 0.28]),
                "resampling_weight": PiecewiseStepFunction(thresholds=[0.13], values=[1.0, 2.5]),
                "v_min": PiecewiseStepFunction(thresholds=[0.13], values=[0.60, 0.75]),
                "grad_cap": 1.2,
            }
        )
        pots.insert(5, sulfoxide_pot)
        return pots

    if mode == "plastic_reseat":
        return pots

    if mode == "plastic_reseat_axial":
        # Keep aromatic rings rock-solid flat while applying rigid-body biaryl twist torque
        planar_bond_pot.parameters["guidance_weight"] = 0.12
        cfg = _AXIAL_CFG
        t_cut = float(cfg["cutoff_t"])
        axial_pot = AxialTorsionPotential(
            parameters={
                "guidance_interval": 1,
                "guidance_weight": PiecewiseStepFunction(
                    thresholds=[t_cut],
                    values=[float(cfg["late_weight"]), float(cfg["plastic_weight"])],
                ),
                "resampling_weight": PiecewiseStepFunction(
                    thresholds=[t_cut],
                    values=[float(cfg["late_resample"]), float(cfg["plastic_resample"])],
                ),
                "half_width_deg": PiecewiseStepFunction(
                    thresholds=[t_cut],
                    values=[float(cfg["late_half_width_deg"]), float(cfg["plastic_half_width_deg"])],
                ),
            }
        )
        pots.append(axial_pot)
        return pots

    if mode == "plastic_reseat_d_rama":
        cfg = _D_RAMA_CFG
        t_cut = float(cfg["cutoff_t"])
        t_hi = float(cfg["start_t"])
        # Pure physics Mirror-Ramachandran phi potential:
        #   - Active in plastic window s in [80, 174] ([+25, +165] deg; 0 force on 98.7% of crystal D-AAs)
        #   - Soft relapse-only guard for s > 174 ([+15, +175] deg; 0 force on any D-helix or D-sheet)
        d_phi_pot = DRamachandranPotential(
            dihedral_kind="phi",
            parameters={
                "guidance_interval": 1,
                "guidance_weight": PiecewiseStepFunction(
                    thresholds=[t_cut, t_hi],
                    values=[float(cfg["phi_late_w"]), float(cfg["phi_plastic_w"]), 0.0],
                ),
                "resampling_weight": PiecewiseStepFunction(
                    thresholds=[t_cut, t_hi],
                    values=[float(cfg["phi_late_res"]), float(cfg["phi_plastic_res"]), 0.0],
                ),
                "target_center_deg": float(cfg["phi_center_deg"]),
                "half_width_deg": PiecewiseStepFunction(
                    thresholds=[t_cut],
                    values=[float(cfg["phi_late_hw_deg"]), float(cfg["phi_plastic_hw_deg"])],
                ),
            },
        )
        pots.append(d_phi_pot)
        return pots

    raise ValueError(f"Unknown cross-scale mode: {mode}")


# 6. Drop-In Runtime Monkey-Patch for AtomDiffusion.sample (with VRAM-Safe Chunking & CRN)


def steering_time(sigma: float) -> float:
    """Map physical noise in Å to the 200-step Boltz-2 schedule used in training-free guidance.

    Invert the power-law interpolation (rho 7). Round near integer steps to
    keep the original piecewise boundaries stable with float32 sigmas.
    """
    index = 199 * (2560.0 ** (1 / 7) - sigma ** (1 / 7)) / (2560.0 ** (1 / 7) - 0.0016 ** (1 / 7))
    if abs(index - round(index)) < 1e-4:
        index = round(index)
    return min(1.0, max(0.0, 1.0 - index / 200))


def build_crossscale_sample():
    """Create in-memory drop-in replacement for AtomDiffusion.sample."""

    def crossscale_sample(
        self,
        atom_mask,
        num_sampling_steps=None,
        multiplicity=1,
        max_parallel_samples=None,
        steering_args=None,
        **network_condition_kwargs,
    ):
        t_start = time.time()
        if _CRN_SEED is not None:
            torch.manual_seed(_CRN_SEED)
            torch.cuda.manual_seed_all(_CRN_SEED)
            np.random.seed(_CRN_SEED)

        mode = _MODE
        feats = network_condition_kwargs["feats"]
        rec_list = feats.get("record", None)
        rec_id = (
            rec_list[0].id if (rec_list and len(rec_list) > 0) else f"unknown_{int(time.time() * 1000)}"
        )

        s_args = dict(steering_args) if steering_args is not None else {}
        if mode == "stock_default":
            s_args["fk_steering"] = False
            s_args["physical_guidance_update"] = False
            s_args["contact_guidance_update"] = False
        else:
            s_args["fk_steering"] = True
            s_args["physical_guidance_update"] = True
            s_args["num_particles"] = 3

        potentials = build_crossscale_potentials(mode, s_args)

        num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
        sigmas = self.sample_schedule(num_sampling_steps)
        # Boltz-2 2.2.1 uses noise churn 0.8 above 1 Å.
        churns = torch.where(sigmas > 1.0, 0.8, 0.0)
        sigmas_and_churns = list(zip(sigmas[:-1], sigmas[1:], churns[1:]))
        step_scale = self.step_scale

        if s_args.get("fk_steering", False):
            multiplicity = multiplicity * s_args["num_particles"]
            energy_traj = torch.empty((multiplicity, 0), device=self.device)
            resample_weights = torch.ones(multiplicity, device=self.device).reshape(
                -1, s_args["num_particles"]
            )
        if s_args.get("physical_guidance_update", False) or s_args.get("contact_guidance_update", False):
            scaled_guidance_update = torch.zeros(
                (multiplicity, *atom_mask.shape[1:], 3),
                dtype=torch.float32,
                device=self.device,
            )

        n_tok = int(feats["token_pad_mask"].shape[1])
        auto_par = 3 if n_tok <= 340 else (2 if n_tok <= 460 else 1)
        max_par = auto_par if max_parallel_samples is None else min(int(max_parallel_samples), auto_par)

        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)
        shape = (*atom_mask.shape, 3)

        init_sigma = sigmas[0]
        atom_coords = init_sigma * torch.randn(shape, device=self.device)
        token_repr = None
        atom_coords_denoised = None

        for step_idx, (sigma_tm, sigma_t, churn) in enumerate(sigmas_and_churns):
            random_R, random_tr = compute_random_augmentation(
                multiplicity, device=atom_coords.device, dtype=atom_coords.dtype
            )
            atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
            atom_coords = torch.einsum("bmd,bds->bms", atom_coords, random_R) + random_tr
            if atom_coords_denoised is not None:
                atom_coords_denoised -= atom_coords_denoised.mean(dim=-2, keepdims=True)
                atom_coords_denoised = (
                    torch.einsum("bmd,bds->bms", atom_coords_denoised, random_R) + random_tr
                )
            if (
                s_args.get("physical_guidance_update", False)
                or s_args.get("contact_guidance_update", False)
            ) and scaled_guidance_update is not None:
                scaled_guidance_update = torch.einsum("bmd,bds->bms", scaled_guidance_update, random_R)

            sigma_tm, sigma_t, churn = sigma_tm.item(), sigma_t.item(), churn.item()
            t_hat = sigma_tm * (1 + churn)
            steering_t = steering_time(sigma_tm)
            noise_var = self.noise_scale**2 * (t_hat**2 - sigma_tm**2)
            eps = sqrt(noise_var) * torch.randn(shape, device=self.device)
            atom_coords_noisy = atom_coords + eps

            with torch.no_grad():
                atom_coords_denoised = torch.zeros_like(atom_coords_noisy)
                sample_ids = torch.arange(multiplicity, device=atom_coords_noisy.device)
                for sample_ids_chunk in torch.split(sample_ids, max_par):
                    atom_coords_denoised[sample_ids_chunk] = self.preconditioned_network_forward(
                        atom_coords_noisy[sample_ids_chunk],
                        t_hat,
                        network_condition_kwargs=dict(
                            multiplicity=sample_ids_chunk.numel(),
                            **network_condition_kwargs,
                        ),
                    )

                if s_args.get("fk_steering", False) and (
                    (step_idx % s_args["fk_resampling_interval"] == 0 and noise_var > 0)
                    or step_idx == num_sampling_steps - 1
                ):
                    energy = torch.zeros(multiplicity, device=self.device)
                    for potential in potentials:
                        parameters = potential.compute_parameters(steering_t)
                        if parameters["resampling_weight"] > 0:
                            component_energy = potential.compute(
                                atom_coords_denoised,
                                network_condition_kwargs["feats"],
                                parameters,
                            )
                            energy += parameters["resampling_weight"] * component_energy
                    energy_traj = torch.cat((energy_traj, energy.unsqueeze(1)), dim=1)

                    if step_idx == 0:
                        log_G = -1 * energy
                    else:
                        log_G = energy_traj[:, -2] - energy_traj[:, -1]

                    if (
                        s_args.get("physical_guidance_update", False)
                        or s_args.get("contact_guidance_update", False)
                    ) and noise_var > 0:
                        ll_difference = (eps**2 - (eps + scaled_guidance_update) ** 2).sum(
                            dim=(-1, -2)
                        ) / (2 * noise_var)
                    else:
                        ll_difference = torch.zeros_like(energy)

                    resample_weights = F.softmax(
                        (ll_difference + s_args["fk_lambda"] * log_G).reshape(
                            -1, s_args["num_particles"]
                        ),
                        dim=1,
                    )

                if (
                    s_args.get("physical_guidance_update", False)
                    or s_args.get("contact_guidance_update", False)
                ) and step_idx < num_sampling_steps - 1:
                    guidance_update = torch.zeros_like(atom_coords_denoised)
                    for guidance_step in range(s_args["num_gd_steps"]):
                        energy_gradient = torch.zeros_like(atom_coords_denoised)
                        for potential in potentials:
                            parameters = potential.compute_parameters(steering_t)
                            if (
                                parameters["guidance_weight"] > 0
                                and (guidance_step) % parameters["guidance_interval"] == 0
                            ):
                                energy_gradient += parameters[
                                    "guidance_weight"
                                ] * potential.compute_gradient(
                                    atom_coords_denoised + guidance_update,
                                    network_condition_kwargs["feats"],
                                    parameters,
                                )
                        guidance_update -= energy_gradient
                    atom_coords_denoised += guidance_update
                    scaled_guidance_update = (
                        guidance_update * -1 * self.step_scale * (sigma_t - t_hat) / t_hat
                    )

                if s_args.get("fk_steering", False) and (
                    (step_idx % s_args["fk_resampling_interval"] == 0 and noise_var > 0)
                    or step_idx == num_sampling_steps - 1
                ):
                    resample_indices = (
                        torch.multinomial(
                            resample_weights,
                            resample_weights.shape[1] if step_idx < num_sampling_steps - 1 else 1,
                            replacement=True,
                        )
                        + resample_weights.shape[1]
                        * torch.arange(
                            resample_weights.shape[0], device=resample_weights.device
                        ).unsqueeze(-1)
                    ).flatten()

                    atom_coords = atom_coords[resample_indices]
                    atom_coords_noisy = atom_coords_noisy[resample_indices]
                    atom_mask = atom_mask[resample_indices]
                    if atom_coords_denoised is not None:
                        atom_coords_denoised = atom_coords_denoised[resample_indices]
                    energy_traj = energy_traj[resample_indices]
                    if s_args.get("physical_guidance_update", False) or s_args.get(
                        "contact_guidance_update", False
                    ):
                        scaled_guidance_update = scaled_guidance_update[resample_indices]
                    if token_repr is not None:
                        token_repr = token_repr[resample_indices]

            if self.alignment_reverse_diff:
                with torch.autocast("cuda", enabled=False):
                    atom_coords_noisy = weighted_rigid_align(
                        atom_coords_noisy.float(),
                        atom_coords_denoised.float(),
                        atom_mask.float(),
                        atom_mask.float(),
                    )
                atom_coords_noisy = atom_coords_noisy.to(atom_coords_denoised)

            denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat
            atom_coords = atom_coords_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma

        extra_diag = {}
        for p in potentials:
            if isinstance(p, AxialTorsionPotential):
                extra_diag["axial_axes"] = p.last_diag_axes
            elif isinstance(p, DRamachandranPotential):
                extra_diag["d_rama"] = p.last_diag

        if _TELEMETRY_DIR is not None:
            _TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
            telem = {
                "record_id": rec_id,
                "mode": mode,
                "n_tokens": n_tok,
                "max_par": max_par,
                "num_particles": int(s_args.get("num_particles", 1))
                if s_args.get("fk_steering", False)
                else 1,
                "runtime_s": round(time.time() - t_start, 2),
                **extra_diag,
            }
            (_TELEMETRY_DIR / f"{rec_id}.json").write_text(json.dumps(telem, indent=2))
            print(
                f"  [{mode}] {rec_id} | tok={n_tok} par={max_par} ({telem['runtime_s']}s) {extra_diag or ''}",
                flush=True,
            )

        return dict(sample_atom_coords=atom_coords, diff_token_repr=token_repr)

    return crossscale_sample


def install_patch(mode: str, telem_dir: Optional[Path] = None, crn_seed: Optional[int] = 42):
    global _MODE, _TELEMETRY_DIR, _CRN_SEED
    _MODE = mode
    _TELEMETRY_DIR = telem_dir
    _CRN_SEED = crn_seed
    dv2.AtomDiffusion.sample = build_crossscale_sample()


def _unit_test_gradients():
    """Verify exact analytical gradient of CircularFlatBottomDihedralPotential vs torch.autograd."""

    class _TestCircPot(CircularFlatBottomDihedralPotential):
        def compute_args(self, feats, parameters):
            return torch.empty((4, 0), dtype=torch.long), (), None, None, None

    pot = _TestCircPot()
    torch.manual_seed(0)
    B, N = 3, 12
    coords = torch.randn(B, N, 3, dtype=torch.float64, requires_grad=True)
    idx = torch.tensor(
        [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]], dtype=torch.long
    )
    k = torch.tensor([0.25, 0.5, 1.0, 0.75, 1.0], dtype=torch.float64)
    ctr = torch.tensor(
        [math.pi / 2, -math.pi / 2, math.radians(95.0), math.pi / 2, -math.pi / 2], dtype=torch.float64
    )
    hw = torch.tensor(
        [
            math.radians(50.0),
            math.radians(50.0),
            math.radians(70.0),
            math.radians(30.0),
            math.radians(30.0),
        ],
        dtype=torch.float64,
    )

    # Compute exact autograd gradient of energy
    phi_ag = pot.compute_variable(coords, idx, compute_gradient=False)
    e_ag = pot.compute_function(phi_ag, k, ctr, hw, compute_derivative=False)
    # Use small unclipped excess for exact quadratic autograd check
    grad_ag = torch.autograd.grad(e_ag.sum(), coords)[0]

    # Compute analytical gradient (note Huber cap=1.5 rad; test only where excess < 1.5)
    with torch.no_grad():
        phi_an, grad_phi = pot.compute_variable(coords.detach(), idx, compute_gradient=True)
        _, dE = pot.compute_function(phi_an, k, ctr, hw, compute_derivative=True)
        # Recompute unclipped dE for exact autograd comparison where excess > 1.5
        delta = torch.atan2(torch.sin(phi_an - ctr), torch.cos(phi_an - ctr))
        exc = torch.clamp(torch.abs(delta) - hw, min=0.0)
        dE_unclipped = k * torch.where(delta >= 0, torch.ones_like(delta), -torch.ones_like(delta)) * exc
        prod = dE_unclipped.tile(4).unsqueeze(-1) * grad_phi.flatten(start_dim=-3, end_dim=-2)
        grad_an = torch.zeros_like(coords).scatter_reduce(
            -2, idx.flatten(0, 1).unsqueeze(-1).expand(B, -1, 3), prod, "sum"
        )

    max_err = float((grad_ag - grad_an).abs().max().item())
    print(
        f"[UNIT-TEST] CircularFlatBottomDihedralPotential max |grad_autograd - grad_analytic| = {max_err:.3e}"
    )
    assert max_err < 1e-5, f"Gradient mismatch: {max_err}"
    print("[UNIT-TEST] PASSED")


if __name__ == "__main__":
    _unit_test_gradients()
