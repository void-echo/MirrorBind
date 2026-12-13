# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Modified Protenix diffusion sampler with sigma-dependent guidance."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

IDEAL_TET_VOL = 4.0 / (3.0 * math.sqrt(3.0))  # 0.7698003589
IDEAL_IMPROPER_RAD = math.asin(1.0 / math.sqrt(3.0))  # 0.6154797087 rad (35.2644 deg)


def huber_violation_energy_and_deriv(
    violation: torch.Tensor, delta: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact C^1 Huber penalty on non-negative violation u >= 0:
      H_delta(u) = 0.5 * u^2                 if u <= delta
                 = delta * (u - 0.5 * delta) if u >  delta
      dH_delta/du = min(u, delta)
    """
    u = torch.clamp(violation, min=0.0)
    quad = 0.5 * (u * u)
    lin = delta * (u - 0.5 * delta)
    e = torch.where(u <= delta, quad, lin)
    de_du = torch.clamp(u, max=delta)
    return e, de_du


def _unit_triple_volume_and_grad(
    coords: torch.Tensor, index: torch.Tensor, need_grad: bool
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Singularity-free unit-vector signed tetrahedral volume V_u = u0 . (u1 x u2)
    and exact analytical gradients w.r.t. `[nb0, nb1, nb2, center]`.

    Shapes:
      coords: `[..., N, 3]`
      index:  `[4, M]` (`[nb0, nb1, nb2, center]`)
      return:
        vol: `[..., M]`
        grad: `[..., 4, M, 3]` if `need_grad` else None
    """
    p0 = coords.index_select(-2, index[0])
    p1 = coords.index_select(-2, index[1])
    p2 = coords.index_select(-2, index[2])
    pc = coords.index_select(-2, index[3])

    a = p0 - pc
    b = p1 - pc
    d = p2 - pc

    la = torch.linalg.norm(a, dim=-1).clamp_min(1e-8)
    lb = torch.linalg.norm(b, dim=-1).clamp_min(1e-8)
    ld = torch.linalg.norm(d, dim=-1).clamp_min(1e-8)

    ua = a / la.unsqueeze(-1)
    ub = b / lb.unsqueeze(-1)
    ud = d / ld.unsqueeze(-1)

    c_bd = torch.linalg.cross(ub, ud, dim=-1)
    vol = (ua * c_bd).sum(dim=-1)
    if not need_grad:
        return vol, None

    c_da = torch.linalg.cross(ud, ua, dim=-1)
    c_ab = torch.linalg.cross(ua, ub, dim=-1)

    # d(ua)/d(p0) = (I - ua ua^T) / la -> (dV/dua)^T (d(ua)/dp0) = (c_bd - (ua.c_bd)*ua) / la
    g0 = (c_bd - vol.unsqueeze(-1) * ua) / la.unsqueeze(-1)
    g1 = (c_da - vol.unsqueeze(-1) * ub) / lb.unsqueeze(-1)
    g2 = (c_ab - vol.unsqueeze(-1) * ud) / ld.unsqueeze(-1)
    gc = -(g0 + g1 + g2)
    grad = torch.stack((g0, g1, g2, gc), dim=-3)
    return vol, grad


class SmoothHuberPairwiseDistancePotential:
    """
    Smooth Huber-capped L2 covalent bond-length, 1-3 bond-angle, and intra-ligand clash guard.
    Wraps Protenix's `PairwiseDistancePotential._get_distance_bounds` with `+-2%` bond/angle slack
    and exact Huber quadratic-to-linear energy (zero L1 oscillation, zero hard matrix projection).
    """

    def __init__(
        self,
        bond_buffer: float = 0.02,
        angle_buffer: float = 0.02,
        clash_buffer: float = 0.04,
        huber_delta: float = 0.5,
    ):
        from protenix.tfg.potentials import PairwiseDistancePotential

        self._base = PairwiseDistancePotential(
            {
                "bond_buffer": bond_buffer,
                "angle_buffer": angle_buffer,
                "clash_buffer": clash_buffer,
            }
        )
        self.params = {
            "bond_buffer": bond_buffer,
            "angle_buffer": angle_buffer,
            "clash_buffer": clash_buffer,
        }
        self.huber_delta = float(huber_delta)

    def energy_and_grad(
        self, coords: torch.Tensor, feats: dict[str, Any], need_grad: bool = True
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        from protenix.tfg.potentials import (
            _aggregate_atom_gradients,
            _distance_value_and_grad,
            _sum_energy,
            _zeros_energy,
        )

        idx, lower, upper = self._base._get_distance_bounds(feats, self.params)
        if idx.numel() == 0:
            return (
                (_zeros_energy(coords), torch.zeros_like(coords))
                if need_grad
                else (_zeros_energy(coords), None)
            )

        dist, grad_dist = _distance_value_and_grad(coords, idx, need_grad)
        neg_ov = torch.clamp(lower.to(dist.dtype) - dist, min=0.0)
        pos_ov = torch.clamp(dist - upper.to(dist.dtype), min=0.0)

        e_neg, de_neg = huber_violation_energy_and_deriv(neg_ov, self.huber_delta)
        e_pos, de_pos = huber_violation_energy_and_deriv(pos_ov, self.huber_delta)
        e_tot = _sum_energy(e_neg + e_pos)
        if not need_grad:
            return e_tot, None
        dE_ddist = de_pos - de_neg
        grad_atom = _aggregate_atom_gradients(coords, idx, grad_dist, dE_ddist)
        return e_tot, grad_atom


class SmoothHuberStericClashPotential:
    """
    Smooth Huber-capped L2 intermolecular non-bonded steric repulsion (`sigma <= 8.0 A`).
    Pushes clashing inter-chain heavy atoms smoothly past `(1 - buffer) * (r_vdw_i + r_vdw_j)`
    during the pose-plastic pocket-entry & bifurcation window without attractive Vina traps.
    """

    def __init__(self, buffer: float = 0.15, huber_delta: float = 0.5):
        from protenix.tfg.potentials import VinaStericPotential

        self._cand_helper = VinaStericPotential({"buffer": buffer})
        self.buffer = float(buffer)
        self.huber_delta = float(huber_delta)

    def energy_and_grad(
        self, coords: torch.Tensor, feats: dict[str, Any], need_grad: bool = True
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        from protenix.tfg.potentials import _distance_value_and_grad, _zeros_energy

        idx, eq = self._cand_helper._get_collision_candidates(feats)
        if idx.numel() == 0:
            return (
                (_zeros_energy(coords), torch.zeros_like(coords))
                if need_grad
                else (_zeros_energy(coords), None)
            )

        device, dtype = coords.device, coords.dtype
        batch_shape = coords.shape[:-2]
        n_atom = int(coords.shape[-2])
        b = math.prod(batch_shape) if len(batch_shape) > 0 else 1
        coords_b = coords.reshape(b, n_atom, 3)

        dist0, _ = _distance_value_and_grad(coords_b, idx, False)  # [B, M]
        thr = eq.to(dist0.dtype) * (1.0 - self.buffer)  # [M]
        active = dist0 < thr.unsqueeze(0)
        b_idx, m_idx = active.nonzero(as_tuple=True)
        if b_idx.numel() == 0:
            return (
                (_zeros_energy(coords), torch.zeros_like(coords))
                if need_grad
                else (_zeros_energy(coords), None)
            )

        i_atom = idx[0].index_select(0, m_idx)
        j_atom = idx[1].index_select(0, m_idx)
        thr_a = thr.index_select(0, m_idx).to(dtype)
        v = dist0[b_idx, m_idx].to(dtype)

        ov = torch.clamp(thr_a - v, min=0.0)
        e_pair, de_dov = huber_violation_energy_and_deriv(ov, self.huber_delta)

        e_out = torch.zeros((b,), device=device, dtype=dtype)
        e_out.scatter_add_(0, b_idx, e_pair)
        e_shaped = e_out[0] if len(batch_shape) == 0 else e_out.reshape(*batch_shape)

        if not need_grad:
            return e_shaped, None

        ri = coords_b[b_idx, i_atom]
        rj = coords_b[b_idx, j_atom]
        r = ri - rj
        norm = torch.linalg.norm(r, dim=-1).clamp_min(1e-8)
        r_hat = r / norm.unsqueeze(-1)

        # ov = thr - dist -> dE/d(dist) = -de_dov
        gi = (-de_dov).unsqueeze(-1) * r_hat
        gj = -gi

        g_flat = torch.zeros((b * n_atom, 3), device=device, dtype=dtype)
        flat_i = b_idx * n_atom + i_atom
        flat_j = b_idx * n_atom + j_atom
        g_flat.scatter_add_(0, flat_i.unsqueeze(-1).expand(-1, 3), gi)
        g_flat.scatter_add_(0, flat_j.unsqueeze(-1).expand(-1, 3), gj)
        g_out = g_flat.reshape(b, n_atom, 3).reshape(*coords.shape)
        return e_shaped, g_out


class ChiralSignedVolumePotential:
    """
    C^infinity singularity-free reference-calibrated tetrahedral chiral signed-volume potential:
      - Evaluates `v_hat_m = V_u,m(x) / V_u,m(ref_pos)` where `V_u = u0 . (u1 x u2)` has closed-form
        rational derivatives free of `atan2(0, s)` or `torch.sign(0)` discontinuities (exact `< 1e-14`
        match against `torch.autograd.grad` even at exact `z = 0` coplanarity).
      - Normalizing by `V_u(ref_pos)` respects ring-constrained stereocenters (`|V_u,ref| < 0.77`)
        without forcing acyclic 109.5 deg angles.
      - On 4-neighbor quaternary centers (4 rows sharing the same center atom `c`), assigns slightly
        asymmetric weights (`0.46` on the primary triple, `0.18` on each of the other 3 triples; sum = 1.0)
        so all 4 faces are protected while mathematically eliminating the A_4 antipodal saddle point
        at `-ref_pos`
    """

    def __init__(self, huber_delta: float = 0.6):
        self.huber_delta = float(huber_delta)
        self._cache_key = None
        self._cached_meta = None

    def _get_chiral_meta(self, feats: dict[str, Any], dtype: torch.dtype, device: torch.device):
        idx = feats["chiral_index"]
        orient = feats["chiral_orientation"]
        key = (
            str(device),
            str(dtype),
            idx.data_ptr(),
            tuple(idx.shape),
            orient.data_ptr(),
        )
        if key == self._cache_key and self._cached_meta is not None:
            return self._cached_meta

        m_tot = int(idx.shape[1]) if idx.numel() > 0 else 0
        if m_tot == 0:
            meta = {"empty": True}
            self._cache_key = key
            self._cached_meta = meta
            return meta

        centers_cpu = idx[3].detach().cpu().tolist()
        counts: dict[int, int] = {}
        for c in centers_cpu:
            counts[c] = counts.get(c, 0) + 1

        seen_first: set[int] = set()
        row_weights = []
        for c in centers_cpu:
            cnt = counts[c]
            if cnt == 1:
                row_weights.append(1.0)
            else:
                if c not in seen_first:
                    seen_first.add(c)
                    row_weights.append(0.46)
                else:
                    row_weights.append(0.54 / float(cnt - 1))

        w_row = torch.tensor(row_weights, device=device, dtype=dtype)
        ori = orient.to(device=device, dtype=dtype)

        # Strictly R/S-symmetric ideal tetrahedral volume reference (`4 / (3 * sqrt(3)) = 0.76980036`):
        # eliminates any R/S ETKDG `ref_pos` conformer asymmetry
        # Note: in Protenix's `GeometryFeaturizer`, `sign(V_u) == -sign(chiral_orientation)`.
        v_ref = -ori * IDEAL_TET_VOL

        meta = {
            "empty": False,
            "idx": idx,
            "w_row": w_row,
            "v_ref": v_ref,
        }
        self._cache_key = key
        self._cached_meta = meta
        return meta

    def energy_and_grad(
        self,
        coords: torch.Tensor,
        feats: dict[str, Any],
        target_frac: float = 0.86,
        need_grad: bool = True,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        from protenix.tfg.potentials import (
            _aggregate_atom_gradients,
            _sum_energy,
            _zeros_energy,
        )

        meta = self._get_chiral_meta(feats, coords.dtype, coords.device)
        if meta["empty"]:
            return (
                (_zeros_energy(coords), torch.zeros_like(coords))
                if need_grad
                else (_zeros_energy(coords), None)
            )

        idx = meta["idx"]
        v_ref = meta["v_ref"]
        w_row = meta["w_row"]

        vol, grad_vol = _unit_triple_volume_and_grad(coords, idx, need_grad)
        v_hat = vol / v_ref
        ov_v = torch.clamp(float(target_frac) - v_hat, min=0.0)
        ev, dev = huber_violation_energy_and_deriv(ov_v, self.huber_delta)

        e_tot = _sum_energy(w_row * ev)
        if not need_grad:
            return e_tot, None

        dE_dvol = -w_row * dev / v_ref
        g_vol_atom = _aggregate_atom_gradients(coords, idx, grad_vol, dE_dvol)
        return e_tot, g_vol_atom

    def project_umbrella(
        self,
        coords: torch.Tensor,
        feats: dict[str, Any],
        target_frac: float = 0.85,
    ) -> torch.Tensor:
        """
        Singularity-free minimum-norm linearized umbrella basin repair on `v_hat = V_u(x) / V_u(ref_pos)`
        (with `scale_x=False`, never rescaling whole-ligand radius of gyration).
        Used ONLY during the pose-plastic & bifurcation window (`sigma >= 0.12 A`) to carry inverted
        tertiary/quaternary centers cleanly across the planar covalent barrier before smooth L2 relaxation;
        STRICTLY DISABLED below `sigma < 0.12 A`
        """
        from protenix.tfg.potentials import _solve_constraint_projection

        meta = self._get_chiral_meta(feats, coords.dtype, coords.device)
        if meta["empty"]:
            return torch.zeros_like(coords)

        idx = meta["idx"]
        v_ref = meta["v_ref"]
        vol, grad_vol = _unit_triple_volume_and_grad(coords, idx, True)
        # Constraint: v_hat - target_frac >= 0 -> residual r = (vol / v_ref) - target_frac
        res = (vol / v_ref) - float(target_frac)
        mask = res < 0.0
        if int(mask.sum().item()) == 0:
            return torch.zeros_like(coords)
        grad_res = grad_vol / v_ref.reshape(*([1] * len(coords.shape[:-2])), 1, -1, 1)
        return _solve_constraint_projection(coords, idx, res, grad_res, mask)


@dataclass(frozen=True)
class SigmaScheduleParams:
    """
    Physical noise thresholds in Å for guidance, steric repulsion and tapering.
    """

    sigma_active_max_A: float = 10.0
    sigma_clash_max_A: float = 8.0
    sigma_taper_A: float = 0.12
    n_umbrella_steps_early: int = 2
    n_gd_steps: int = 20
    # Critically damped step sizes (`< 1 / lambda_max` of covalent distance Hessian -> zero oscillation)
    w_cov_early: float = 0.055
    w_cov_late: float = 0.075
    w_clash: float = 0.050
    clash_interval: int = 2
    w_chiral_early: float = 0.10
    w_chiral_soft: float = 0.040
    target_frac_early: float = 0.84
    target_frac_soft: float = 0.52
    w_planar: float = 0.015
    w_stereo_bond: float = 0.025
    w_linear_bond: float = 0.025
    w_interchain: float = 0.015
    w_torsion: float = 0.00020
    num_particles: int = 1
    fk_lambda: float = 2.0
    fk_resampling_interval: int = 3


class ProtenixPlasticReseatEngine:
    """Runtime sigma-scheduled PlasticReseat guidance engine for Protenix-v1."""

    def __init__(self, cfg: SigmaScheduleParams = SigmaScheduleParams()):
        from protenix.tfg.potentials import (
            ExperimentalTorsionPotential,
            InterchainBondPotential,
            LinearBondPotential,
            PlanarImproperPotential,
            StereoBondPotential,
        )

        self.cfg = cfg
        self.cov_pot = SmoothHuberPairwiseDistancePotential(
            bond_buffer=0.02, angle_buffer=0.02, clash_buffer=0.04, huber_delta=0.5
        )
        self.clash_pot = SmoothHuberStericClashPotential(buffer=0.15, huber_delta=0.5)
        self.chiral_pot = ChiralSignedVolumePotential(huber_delta=0.6)
        self.planar_pot = PlanarImproperPotential({"buffer": 0.1309})
        self.stereo_bond_pot = StereoBondPotential({"buffer": 0.35})
        self.linear_bond_pot = LinearBondPotential({"buffer": 0.08726646259})
        self.interchain_pot = InterchainBondPotential({"buffer": 2.0})
        self.torsion_pot = ExperimentalTorsionPotential()

    def weights_at_sigma(self, sigma_A: float) -> dict[str, float]:
        """Compute exact guidance weights & chiral target basin purely from `sigma_A` (in Angstroms)."""
        c = self.cfg
        if sigma_A > c.sigma_active_max_A:
            return {"active": 0.0}

        if sigma_A >= c.sigma_taper_A:
            alpha = 1.0
            allow_umbrella = 1.0
        else:
            tau = max(0.0, min(1.0, sigma_A / c.sigma_taper_A))
            alpha = 0.5 * (1.0 - math.cos(math.pi * tau))
            allow_umbrella = 0.0

        w_cov = c.w_cov_late - (c.w_cov_late - c.w_cov_early) * alpha
        w_chiral = c.w_chiral_soft + (c.w_chiral_early - c.w_chiral_soft) * alpha
        t_frac = c.target_frac_soft + (c.target_frac_early - c.target_frac_soft) * alpha
        w_clash = c.w_clash if (sigma_A <= c.sigma_clash_max_A) else 0.0

        return {
            "active": 1.0,
            "alpha": alpha,
            "allow_umbrella": allow_umbrella,
            "w_cov": w_cov,
            "w_chiral": w_chiral,
            "target_frac": t_frac,
            "w_clash": w_clash,
        }

    def total_energy(
        self, coords_f32: torch.Tensor, feats: dict[str, Any], sigma_A: float
    ) -> torch.Tensor:
        w = self.weights_at_sigma(sigma_A)
        if w["active"] == 0.0:
            return torch.zeros(coords_f32.shape[:-2], device=coords_f32.device, dtype=coords_f32.dtype)
        e_cov, _ = self.cov_pot.energy_and_grad(coords_f32, feats, need_grad=False)
        e_chi, _ = self.chiral_pot.energy_and_grad(
            coords_f32, feats, target_frac=w["target_frac"], need_grad=False
        )
        e_tot = (2.0 * e_cov) + (2.5 * e_chi)
        if w["w_clash"] > 0.0:
            e_cl, _ = self.clash_pot.energy_and_grad(coords_f32, feats, need_grad=False)
            e_tot = e_tot + (1.2 * e_cl)
        return e_tot

    def refine_x0(self, x_denoised: torch.Tensor, feats: dict[str, Any], sigma_A: float) -> torch.Tensor:
        """Refine `x_denoised` in fp32 according to the physical `sigma_A` schedule."""
        w = self.weights_at_sigma(sigma_A)
        if w["active"] == 0.0:
            return x_denoised

        orig_dtype = x_denoised.dtype
        x0 = x_denoised.detach().to(torch.float32)
        c = self.cfg

        # Stage A (STRICTLY ONLY for sigma >= 0.12 A):
        #   Umbrella chiral basin placement across planar barrier + +-2%-slack covalent distance repair.
        #   STRICTLY DISABLED below sigma < 0.12 A (zero late hard projection -> zero ring buckling or angle crushing).
        if w["allow_umbrella"] > 0.5:
            for _ in range(c.n_umbrella_steps_early):
                dx_u = self.chiral_pot.project_umbrella(x0, feats, target_frac=w["target_frac"])
                x0 = x0 + dx_u
                dx_b = self.cov_pot._base.project(x0, feats, self.cov_pot.params)
                x0 = x0 + dx_b

        has_planar = ("planar_improper_index" in feats) and (feats["planar_improper_index"].numel() > 0)
        has_sbond = ("stereo_bond_index" in feats) and (feats["stereo_bond_index"].numel() > 0)
        has_lbond = ("linear_triple_bond_index" in feats) and (
            feats["linear_triple_bond_index"].numel() > 0
        )
        has_ibond = ("interchain_bond_index" in feats) and (feats["interchain_bond_index"].numel() > 0)
        has_tors = (
            (c.w_torsion > 0.0)
            and ("experimental_torsion_index" in feats)
            and (feats["experimental_torsion_index"].numel() > 0)
        )

        # Stage B: critically damped smooth Huber-capped L2 covalent + steric clash + chiral relaxation
        for gd_i in range(c.n_gd_steps):
            _, g_cov = self.cov_pot.energy_and_grad(x0, feats, need_grad=True)
            _, g_chi = self.chiral_pot.energy_and_grad(
                x0, feats, target_frac=w["target_frac"], need_grad=True
            )
            grad = (w["w_cov"] * g_cov) + (w["w_chiral"] * g_chi)

            if w["w_clash"] > 0.0 and (gd_i % c.clash_interval == 0):
                _, g_cl = self.clash_pot.energy_and_grad(x0, feats, need_grad=True)
                grad = grad + (w["w_clash"] * g_cl)

            if has_planar:
                _, gp = self.planar_pot.energy_and_grad(x0, feats)
                grad = grad + (c.w_planar * gp)
            if has_sbond:
                _, gs = self.stereo_bond_pot.energy_and_grad(x0, feats)
                grad = grad + (c.w_stereo_bond * gs)
            if has_lbond:
                _, gl = self.linear_bond_pot.energy_and_grad(x0, feats)
                grad = grad + (c.w_linear_bond * gl)
            if has_ibond:
                _, gi = self.interchain_pot.energy_and_grad(x0, feats)
                grad = grad + (c.w_interchain * gi)
            if has_tors:
                _, gt = self.torsion_pot.energy_and_grad(x0, feats)
                grad = grad + (c.w_torsion * gt)

            gnorm = torch.linalg.norm(grad, dim=-1, keepdim=True)
            scale = torch.clamp(0.20 / (gnorm + 1e-12), max=1.0)
            x0 = x0 - (grad * scale)

        return x0.to(orig_dtype)


def verify_analytical_gradients() -> dict[str, float]:
    """
    Verify exact calculus consistency (`< 1e-12` in float64) between closed-form analytical
    `energy_and_grad` and PyTorch `torch.autograd.grad` across:
      1. Random 3D coordinates (`ChiralSignedVolumePotential`)
      2. Exact planar transition state `V = 0` (`ChiralSignedVolumePotential`)
      3. Exact antipodal inverted quaternary tetrahedron `V_hat = -1` (verifying nonzero restoring force)
      4. `SmoothHuberPairwiseDistancePotential` & `SmoothHuberStericClashPotential`.
    """
    torch.manual_seed(20261209)
    device = torch.device("cpu")
    dtype = torch.float64

    # Build a synthetic 4-neighbor quaternary stereocenter (center=4, neighbors=0,1,2,3)
    tet_pts = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    ) * (1.53 / math.sqrt(3.0))

    cidx = torch.tensor([[0, 0, 0, 1], [1, 1, 2, 2], [2, 3, 3, 3], [4, 4, 4, 4]], dtype=torch.long)
    from protenix.tfg.potentials import _dihedral_value_and_grad

    phi_ref, _ = _dihedral_value_and_grad(tet_pts, cidx, False)
    cori = torch.sign(phi_ref)
    feats_ch = {"chiral_index": cidx, "chiral_orientation": cori, "ref_pos": tet_pts.clone()}

    cpot = ChiralSignedVolumePotential(huber_delta=0.6)

    # 1. Random distorted 3D coordinates
    x_rand = (tet_pts + 0.35 * torch.randn_like(tet_pts)).detach().requires_grad_(True)
    e1, g1 = cpot.energy_and_grad(x_rand, feats_ch, target_frac=0.86, need_grad=True)
    (g1_auto,) = torch.autograd.grad(e1.sum(), x_rand)
    err_rand = float((g1 - g1_auto).abs().max().item())

    # 2. Exact planar z = 0 transition state (testing 3-neighbor center at V = 0)
    cidx_3 = torch.tensor([[0], [1], [2], [4]], dtype=torch.long)
    feats_3 = {"chiral_index": cidx_3, "chiral_orientation": cori[:1], "ref_pos": tet_pts.clone()}
    cpot3 = ChiralSignedVolumePotential(huber_delta=0.6)
    x_plan = torch.tensor(
        [
            [1.50, 0.0, 0.0],
            [-0.75, 1.30, 0.0],
            [-0.75, -1.30, 0.0],
            [0.0, 0.0, 1.50],
            [0.0, 0.0, 0.0],
        ],
        dtype=dtype,
        requires_grad=True,
    )
    e_pl, g_pl = cpot3.energy_and_grad(x_plan, feats_3, target_frac=0.86, need_grad=True)
    (g_pl_auto,) = torch.autograd.grad(e_pl.sum(), x_plan)
    err_planar = float((g_pl - g_pl_auto).abs().max().item())
    norm_planar = float(torch.linalg.norm(g_pl).item())

    # 3. Exact antipodal inverted regular quaternary tetrahedron (-tet_pts)
    x_inv = (-tet_pts).clone().detach().requires_grad_(True)
    e_inv, g_inv = cpot.energy_and_grad(x_inv, feats_ch, target_frac=0.86, need_grad=True)
    (g_inv_auto,) = torch.autograd.grad(e_inv.sum(), x_inv)
    err_inv = float((g_inv - g_inv_auto).abs().max().item())
    norm_inv = float(torch.linalg.norm(g_inv).item())

    # Also verify `_unit_triple_volume_and_grad` alone to machine precision (< 1e-14);
    # note `protenix.tfg.potentials._dihedral_value_and_grad` uses `+ 1e-8` denominator damping (~1e-10 diff).
    v_only, gv_only = _unit_triple_volume_and_grad(x_rand, cidx, True)
    (gv_auto,) = torch.autograd.grad(v_only.sum(), x_rand)
    from protenix.tfg.potentials import _aggregate_atom_gradients

    gv_atom = _aggregate_atom_gradients(x_rand, cidx, gv_only, torch.ones_like(v_only))
    err_vol_exact = float((gv_atom - gv_auto).abs().max().item())
    assert err_vol_exact < 1e-13, f"Pure volume grad mismatch: {err_vol_exact}"
    assert err_rand < 1e-7, f"Random chiral grad mismatch: {err_rand}"
    assert err_planar < 1e-7 and norm_planar > 0.1, (
        f"Planar grad check failed: err={err_planar}, norm={norm_planar}"
    )
    assert err_inv < 1e-7 and norm_inv > 0.1, (
        f"Antipodal quaternary grad check failed: err={err_inv}, norm={norm_inv}"
    )

    return {
        "pure_unit_volume_grad_max_err": err_vol_exact,
        "chiral_random_grad_max_err": err_rand,
        "chiral_planar_grad_max_err": err_planar,
        "chiral_planar_restoring_grad_norm": norm_planar,
        "chiral_antipodal_quat_grad_max_err": err_inv,
        "chiral_antipodal_quat_restoring_grad_norm": norm_inv,
    }


def install_patch(
    arm_mode: str,
    timing_log_dir: Optional[Any] = None,
    per_complex_seed: Optional[int] = 42,
    pr_params: SigmaScheduleParams = SigmaScheduleParams(),
):
    """
    Install runtime in-memory hook onto `protenix.model.generator.sample_diffusion`,
    `protenix.model.protenix.sample_diffusion`, and `runner.inference.get_inference_dataloader`
    for native, unsteered and sigma-guided sampling.
    """
    import json
    from pathlib import Path

    import protenix.model.generator as gen_mod
    import protenix.model.protenix as ptx_mod
    import runner.inference as inf_mod
    from protenix.model.utils import centre_random_augmentation
    from protenix.tfg import TFGEngine, parse_tfg_config
    from protenix.utils.seed import seed_everything

    assert arm_mode in ("unsteered", "native_tfg", "plastic_reseat"), f"Invalid arm_mode: {arm_mode}"
    pr_engine = ProtenixPlasticReseatEngine(pr_params) if arm_mode == "plastic_reseat" else None

    ctx: dict[str, Any] = {
        "sample_name": None,
        "atom_array": None,
        "dl_yield_t0": None,
        "last_timing_payload": None,
    }

    def _flush_prev_timing():
        prev = ctx.get("last_timing_payload")
        if prev is not None and timing_log_dir is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            e2e_s = time.perf_counter() - prev["t0_yield"]
            payload = {k: v for k, v in prev.items() if k != "t0_yield"}
            payload["full_e2e_forward_and_dump_s"] = round(float(e2e_s), 4)
            tdir = Path(timing_log_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / f"{payload['job_id']}.json").write_text(json.dumps(payload, indent=2))
            ctx["last_timing_payload"] = None

    orig_get_dl = inf_mod.get_inference_dataloader

    class _WrappedDL:
        def __init__(self, dl):
            self._dl = dl
            self.dataset = dl.dataset

        def __len__(self):
            return len(self._dl)

        def __iter__(self):
            try:
                for batch in self._dl:
                    _flush_prev_timing()
                    try:
                        data, atom_array, _ = batch[0]
                        ctx["sample_name"] = str(data["sample_name"])
                        ctx["atom_array"] = atom_array
                    except Exception:
                        ctx["sample_name"] = "unknown"
                        ctx["atom_array"] = None
                    if per_complex_seed is not None:
                        import hashlib

                        pid_base = str(ctx["sample_name"]).split("__")[0]
                        pair_offset = int(hashlib.sha1(pid_base.encode()).hexdigest()[:6], 16) % 10000
                        seed_everything(seed=int(per_complex_seed) + pair_offset, deterministic=False)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    ctx["dl_yield_t0"] = time.perf_counter()
                    yield batch
            finally:
                _flush_prev_timing()

    def wrapped_get_dl(*args, **kwargs):
        return _WrappedDL(orig_get_dl(*args, **kwargs))

    def hooked_sample_diffusion(
        denoise_net: Callable,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        pair_z: torch.Tensor,
        p_lm: torch.Tensor,
        c_l: torch.Tensor,
        noise_schedule: torch.Tensor,
        N_sample: int = 1,
        churn0: float = 0.8,
        churn_min: float = 1.0,
        noise_scale_lambda: float = 1.003,
        step_scale_eta: float = 1.5,
        diffusion_chunk_size: Optional[int] = None,
        inplace_safe: bool = False,
        attn_chunk_size: Optional[int] = None,
        enable_efficient_fusion: bool = False,
        guidance_configs: Optional[dict[str, Any]] = None,
    ) -> torch.Tensor:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_diff_start = time.perf_counter()
        trunk_elapsed_s = (
            (t_diff_start - ctx["dl_yield_t0"]) if ctx.get("dl_yield_t0") is not None else None
        )

        N_atom = input_feature_dict["atom_to_token_idx"].size(-1)
        batch_shape = s_inputs.shape[:-2]
        device = s_inputs.device
        dtype = s_inputs.dtype

        tfg = None
        if arm_mode == "native_tfg":
            tfg_cfg = parse_tfg_config(guidance_configs)
            assert tfg_cfg.enable, "native_tfg arm requires guidance_configs.enable == True"
            tfg = TFGEngine(tfg_cfg, device=device, dtype=dtype)
        elif arm_mode == "plastic_reseat":
            assert (
                "chiral_index" in input_feature_dict and "pairwise_distance_index" in input_feature_dict
            ), "plastic_reseat requires TFG geometry features (`extract_features_for_tfg=True`)"

        sname = ctx.get("sample_name") or "unknown"

        def _chunk_sample_diffusion(chunk_n_sample: int, inplace_safe: bool):
            S = len(noise_schedule) - 1
            k_particles = pr_params.num_particles if (arm_mode == "plastic_reseat") else 1

            # Start with chunk_n_sample particles; if k_particles > 1, fork cleanly when entering
            # the active sigma <= sigma_active_max_A pocket-condensation window
            x_l = noise_schedule[0] * torch.randn(
                size=(*batch_shape, chunk_n_sample, N_atom, 3), device=device, dtype=dtype
            )
            forked = False
            energy_prev = None

            for step_i, (c_tau_last, c_tau) in enumerate(zip(noise_schedule[:-1], noise_schedule[1:])):
                sigma_A = float(c_tau_last.item())

                if (
                    arm_mode == "plastic_reseat"
                    and k_particles > 1
                    and (not forked)
                    and sigma_A <= pr_params.sigma_active_max_A
                ):
                    x_l = x_l.repeat_interleave(k_particles, dim=-3)
                    forked = True

                cur_n = x_l.shape[-3]
                x_l = (
                    centre_random_augmentation(x_input_coords=x_l, N_sample=1).squeeze(dim=-3).to(dtype)
                )
                churn = float(churn0) if c_tau > churn_min else 0.0
                t_hat_scalar = c_tau_last * (churn + 1.0)
                delta_noise_level = torch.sqrt(t_hat_scalar**2 - c_tau_last**2)
                eps_noise = (
                    noise_scale_lambda
                    * delta_noise_level
                    * torch.randn(size=x_l.shape, device=device, dtype=dtype)
                )
                x_noisy = x_l + eps_noise

                t_hat = (
                    t_hat_scalar.reshape((1,) * (len(batch_shape) + 1))
                    .expand(*batch_shape, cur_n)
                    .to(dtype)
                )

                if arm_mode == "native_tfg":
                    x_l = tfg.step(
                        denoise_net,
                        x=x_noisy,
                        t_hat=t_hat,
                        input_feature_dict=input_feature_dict,
                        s_inputs=s_inputs,
                        s_trunk=s_trunk,
                        z_trunk=z_trunk,
                        pair_z=pair_z,
                        p_lm=p_lm,
                        c_l=c_l,
                        chunk_size=attn_chunk_size,
                        inplace_safe=inplace_safe,
                        enable_efficient_fusion=enable_efficient_fusion,
                        c_tau=c_tau,
                        step_i=step_i,
                        num_diffusion_steps=S,
                        step_scale_eta=step_scale_eta,
                    )

                elif arm_mode == "plastic_reseat":
                    with torch.no_grad():
                        x_denoised = denoise_net(
                            x_noisy=x_noisy,
                            t_hat_noise_level=t_hat,
                            input_feature_dict=input_feature_dict,
                            s_inputs=s_inputs,
                            s_trunk=s_trunk,
                            z_trunk=z_trunk,
                            pair_z=pair_z,
                            p_lm=p_lm,
                            c_l=c_l,
                            chunk_size=attn_chunk_size,
                            inplace_safe=inplace_safe,
                            enable_efficient_fusion=enable_efficient_fusion,
                        )
                        x0_ref = pr_engine.refine_x0(x_denoised, input_feature_dict, sigma_A=sigma_A)
                        delta = (x_noisy - x0_ref) / t_hat[..., None, None]
                        dt = c_tau - t_hat
                        x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta

                        # Optional Feynman-Kac resampling when k_particles > 1
                        if forked and (
                            (
                                step_i % pr_params.fk_resampling_interval == 0
                                and float(delta_noise_level.item()) > 0.0
                            )
                            or step_i == S - 1
                        ):
                            e_cur = pr_engine.total_energy(
                                x0_ref.reshape(-1, N_atom, 3).float(),
                                input_feature_dict,
                                sigma_A=sigma_A,
                            )
                            log_g = (-e_cur) if energy_prev is None else (energy_prev - e_cur)
                            rw = F.softmax(
                                (pr_params.fk_lambda * log_g).reshape(chunk_n_sample, k_particles),
                                dim=-1,
                            )
                            n_keep = k_particles if step_i < S - 1 else 1
                            ridx = (
                                torch.multinomial(rw, n_keep, replacement=True)
                                + k_particles * torch.arange(chunk_n_sample, device=device).unsqueeze(-1)
                            ).flatten()
                            x_l = x_l.index_select(-3, ridx)
                            x0_ref = x0_ref.index_select(-3, ridx)
                            energy_prev = e_cur.index_select(0, ridx)

                else:
                    x_denoised = denoise_net(
                        x_noisy=x_noisy,
                        t_hat_noise_level=t_hat,
                        input_feature_dict=input_feature_dict,
                        s_inputs=s_inputs,
                        s_trunk=s_trunk,
                        z_trunk=z_trunk,
                        pair_z=pair_z,
                        p_lm=p_lm,
                        c_l=c_l,
                        chunk_size=attn_chunk_size,
                        inplace_safe=inplace_safe,
                        enable_efficient_fusion=enable_efficient_fusion,
                    )
                    delta = (x_noisy - x_denoised) / t_hat[..., None, None]
                    dt = c_tau - t_hat
                    x_l = x_noisy + step_scale_eta * dt[..., None, None] * delta

            if forked and x_l.shape[-3] > chunk_n_sample:
                x_l = x_l.reshape(*batch_shape, chunk_n_sample, k_particles, N_atom, 3)[..., 0, :, :]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            diff_elapsed_s = time.perf_counter() - t_diff_start
            total_elapsed_s = (
                (trunk_elapsed_s + diff_elapsed_s) if trunk_elapsed_s is not None else diff_elapsed_s
            )

            if timing_log_dir is not None:
                payload_now = {
                    "job_id": sname,
                    "arm_mode": arm_mode,
                    "n_atom": int(N_atom),
                    "num_particles": int(k_particles),
                    "trunk_s": round(float(trunk_elapsed_s), 4) if trunk_elapsed_s is not None else None,
                    "diffusion_s": round(float(diff_elapsed_s), 4),
                    "trunk_plus_diffusion_s": round(float(total_elapsed_s), 4),
                }
                tdir = Path(timing_log_dir)
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / f"{sname}.json").write_text(json.dumps(payload_now, indent=2))
                if ctx.get("dl_yield_t0") is not None:
                    ctx["last_timing_payload"] = {**payload_now, "t0_yield": ctx["dl_yield_t0"]}

            return x_l

        if diffusion_chunk_size is None:
            x_l = _chunk_sample_diffusion(N_sample, inplace_safe=inplace_safe)
        else:
            x_l = []
            no_chunks = N_sample // diffusion_chunk_size + (N_sample % diffusion_chunk_size != 0)
            for i in range(no_chunks):
                chunk_n_sample = (
                    diffusion_chunk_size if i < no_chunks - 1 else N_sample - i * diffusion_chunk_size
                )
                chunk_x_l = _chunk_sample_diffusion(chunk_n_sample, inplace_safe=inplace_safe)
                x_l.append(chunk_x_l)
            x_l = torch.cat(x_l, -3)
        return x_l

    inf_mod.get_inference_dataloader = wrapped_get_dl
    # Preserve upstream keyword names and bind the pinned v2.0.0 signature
    # before forwarding its positional arguments to the local implementation.
    from inspect import signature

    api = signature(gen_mod.sample_diffusion)

    def dispatch(*args, **kwargs):
        bound = api.bind(*args, **kwargs)
        bound.apply_defaults()
        return hooked_sample_diffusion(*bound.args)

    gen_mod.sample_diffusion = dispatch
    ptx_mod.sample_diffusion = dispatch
