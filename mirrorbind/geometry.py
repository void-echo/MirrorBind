"""All-center SE(3) pocket encoder and geometry collation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

VALID_MODES = ("o3_contacts", "se3_frame_only", "strain_only", "full")

_NH_CACHE: dict[str, int] = {}


def get_num_hydrogens(smiles: str) -> int:
    if smiles in _NH_CACHE:
        return _NH_CACHE[smiles]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 20
    n_h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
    _NH_CACHE[smiles] = int(n_h)
    return int(n_h)


class GaussianRBF(nn.Module):
    def __init__(self, d_min: float = 1.5, d_max: float = 8.5, n_bins: int = 12):
        super().__init__()
        centers = torch.linspace(d_min, d_max, n_bins)
        inv_width_sq = 1.0 / ((centers[1] - centers[0]).item() ** 2)
        self.register_buffer("centers", centers)
        self.inv_width_sq = inv_width_sq

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.inv_width_sq * (d.unsqueeze(-1) - self.centers) ** 2)


def collate_geometry(
    items: list[dict],
    device: str,
    mmff_fill_val: float,
    raw_to_hopt_coef: list[float] | tuple[float, float, float, float] | None = None,
    use_diast_mmff: bool = False,
    use_raw_mmff_ablation: bool = False,
    primary_center_only: bool = False,
    k_poc_max: int = 192,
    l_core_max: int = 32,
    c_max: int = 8,
) -> dict:
    """
    Collate single-complex graph records into padded all-center tensors.
    """
    B = len(items)
    g_dim = int(items[0]["g_aff"].shape[0])
    z_dim = int(items[0]["z_chiral"].shape[0])

    boltz_pAff = torch.empty(B, dtype=torch.float32)
    pAff_exp = torch.empty(B, dtype=torch.float32)
    is_chiral = torch.empty(B, dtype=torch.float32)
    n_chiral_f = torch.empty(B, dtype=torch.float32)
    n_heavy = torch.empty(B, dtype=torch.float32)
    mmff_hopt = torch.empty(B, dtype=torch.float32)
    mmff_valid = torch.empty(B, dtype=torch.float32)

    g_aff = torch.empty((B, g_dim), dtype=torch.float32)
    z_lig_mean = torch.empty((B, z_dim), dtype=torch.float32)
    conf_vec = torch.empty((B, 8), dtype=torch.float32)
    drift_vec = torch.empty((B, 3), dtype=torch.float32)

    # All-center tensors (B, C_max, ...)
    c_use_max = 1 if primary_center_only else c_max
    centers_xyz = torch.zeros((B, c_use_max, 3), dtype=torch.float32)
    centers_sub_xyz = torch.zeros((B, c_use_max, 4, 3), dtype=torch.float32)
    centers_sub_feats = torch.zeros((B, c_use_max, 4, 6), dtype=torch.float32)
    centers_ideal = torch.zeros((B, c_use_max, 10), dtype=torch.float32)
    centers_conf = torch.zeros((B, c_use_max, 3), dtype=torch.float32)
    centers_z = torch.zeros((B, c_use_max, z_dim), dtype=torch.float32)
    center_mask = torch.zeros((B, c_use_max), dtype=torch.bool)

    poc_xyz = torch.zeros((B, k_poc_max, 3), dtype=torch.float32)
    poc_feats = torch.zeros((B, k_poc_max, 10), dtype=torch.float32)
    poc_bb_ncac = torch.zeros((B, k_poc_max, 3, 3), dtype=torch.float32)
    poc_vdw = torch.ones((B, k_poc_max), dtype=torch.float32)
    poc_mask = torch.zeros((B, k_poc_max), dtype=torch.bool)

    lig_core_xyz = torch.zeros((B, l_core_max, 3), dtype=torch.float32)
    lig_core_vdw = torch.ones((B, l_core_max), dtype=torch.float32)
    core_mask = torch.zeros((B, l_core_max), dtype=torch.bool)

    for i, r in enumerate(items):
        boltz_pAff[i] = float(r["boltz_pAff"])
        pAff_exp[i] = float(r.get("pAff_exp", 0.0))
        nc_val = int(r["n_chiral"])
        is_chiral[i] = 1.0 if nc_val > 0 else 0.0
        n_chiral_f[i] = float(min(nc_val, c_max))
        nh = max(float(r["n_heavy"]), 1.0)
        n_heavy[i] = nh

        g_aff[i] = torch.as_tensor(r["g_aff"], dtype=torch.float32)
        z_lig_mean[i] = torch.as_tensor(r["z_lig_mean"], dtype=torch.float32)
        conf_vec[i] = torch.as_tensor(r["conf_vec"], dtype=torch.float32)
        dv = r.get("chiral_drift_vec", None)
        drift_vec[i] = torch.as_tensor(dv, dtype=torch.float32) if dv is not None else torch.zeros(3)

        # MMFF94 selection (strictly explicit validity mask)
        if use_raw_mmff_ablation:
            if "mmff_raw_flat" in r:
                mv = float(r["mmff_raw_valid"])
                ms = float(r["mmff_raw_flat"])
            else:
                mv = float(r["ideal_geom"][12])
                ms = float(r["ideal_geom"][8])
        elif "mmff_hopt_flat" in r:
            if use_diast_mmff and float(r.get("mmff_hopt_diast_valid", 0.0)) > 0.5:
                mv = float(r["mmff_hopt_diast_valid"])
                ms = float(r["mmff_hopt_diast"])
            else:
                mv = float(r["mmff_hopt_flat_valid"])
                ms = float(r["mmff_hopt_flat"])
        else:
            mv = float(r["ideal_geom"][12])
            ms = float(r["ideal_geom"][8])
            if mv > 0.5 and math.isfinite(ms) and raw_to_hopt_coef is not None:
                c0, c1, c2, c3 = raw_to_hopt_coef
                n_h = float(r.get("n_hydrogens", get_num_hydrogens(r["smiles"])))
                ms = float(max(-50.0, min(500.0, c0 * ms + c1 * n_h + c2 * nh + c3)))

        if mv < 0.5 or not math.isfinite(ms):
            mmff_hopt[i] = float(mmff_fill_val)
            mmff_valid[i] = 0.0
        else:
            mmff_hopt[i] = float(ms)
            mmff_valid[i] = 1.0

        # Populate All-Center tensors (or primary center if legacy / primary_center_only ablation)
        if (not primary_center_only) and ("centers_xyz" in r):
            nc = min(len(r["centers_xyz"]), c_use_max)
            centers_xyz[i, :nc] = torch.as_tensor(r["centers_xyz"][:nc], dtype=torch.float32)
            centers_sub_xyz[i, :nc] = torch.as_tensor(r["centers_sub_xyz"][:nc], dtype=torch.float32)
            centers_sub_feats[i, :nc] = torch.as_tensor(r["centers_sub_feats"][:nc], dtype=torch.float32)
            # Use flat equilibrium geometry so spectator centers cancel identically across epimers
            ig_key = "centers_ideal_flat" if "centers_ideal_flat" in r else "centers_ideal_diast"
            centers_ideal[i, :nc] = torch.as_tensor(r[ig_key][:nc], dtype=torch.float32)
            centers_conf[i, :nc] = torch.as_tensor(r["centers_conf"][:nc], dtype=torch.float32)
            centers_z[i, :nc] = torch.as_tensor(r["centers_z"][:nc], dtype=torch.float32)
            center_mask[i, :nc] = True
        else:
            centers_xyz[i, 0] = torch.as_tensor(r["center_xyz"], dtype=torch.float32)
            centers_sub_xyz[i, 0] = torch.as_tensor(r["sub_xyz"], dtype=torch.float32)
            centers_sub_feats[i, 0] = torch.as_tensor(r["sub_feats"], dtype=torch.float32)
            ig_src = r["ideal_geom"]
            centers_ideal[i, 0] = torch.tensor(
                [
                    ig_src[0],
                    ig_src[1],
                    ig_src[2],
                    ig_src[3],
                    ig_src[4],
                    ig_src[5],
                    ig_src[6],
                    ig_src[7],
                    ig_src[9],
                    ig_src[11],
                ],
                dtype=torch.float32,
            )
            centers_conf[i, 0] = torch.tensor(
                [r["conf_vec"][3], r["conf_vec"][5], ig_src[10] / 10.0],
                dtype=torch.float32,
            )
            centers_z[i, 0] = torch.as_tensor(r["z_chiral"], dtype=torch.float32)
            center_mask[i, 0] = True

        kp = min(len(r["poc_xyz"]), k_poc_max)
        poc_xyz[i, :kp] = torch.as_tensor(r["poc_xyz"][:kp], dtype=torch.float32)
        poc_feats[i, :kp] = torch.as_tensor(r["poc_feats"][:kp], dtype=torch.float32)
        poc_bb_ncac[i, :kp] = torch.as_tensor(r["poc_bb_ncac"][:kp], dtype=torch.float32)
        poc_vdw[i, :kp] = torch.as_tensor(r["poc_vdw"][:kp], dtype=torch.float32)
        poc_mask[i, :kp] = True

        lc = min(len(r["lig_core_xyz"]), l_core_max)
        lig_core_xyz[i, :lc] = torch.as_tensor(r["lig_core_xyz"][:lc], dtype=torch.float32)
        lig_core_vdw[i, :lc] = torch.as_tensor(r["lig_core_vdw"][:lc], dtype=torch.float32)
        core_mask[i, :lc] = True

    return {
        "boltz_pAff": boltz_pAff.to(device),
        "pAff_exp": pAff_exp.to(device),
        "is_chiral": is_chiral.to(device),
        "n_chiral": n_chiral_f.to(device),
        "n_heavy": n_heavy.to(device),
        "mmff_hopt": mmff_hopt.to(device),
        "mmff_valid": mmff_valid.to(device),
        "g_aff": g_aff.to(device),
        "z_lig_mean": z_lig_mean.to(device),
        "conf_vec": conf_vec.to(device),
        "drift_vec": drift_vec.to(device),
        "centers_xyz": centers_xyz.to(device),
        "centers_sub_xyz": centers_sub_xyz.to(device),
        "centers_sub_feats": centers_sub_feats.to(device),
        "centers_ideal": centers_ideal.to(device),
        "centers_conf": centers_conf.to(device),
        "centers_z": centers_z.to(device),
        "center_mask": center_mask.to(device),
        "poc_xyz": poc_xyz.to(device),
        "poc_feats": poc_feats.to(device),
        "poc_bb_ncac": poc_bb_ncac.to(device),
        "poc_vdw": poc_vdw.to(device),
        "poc_mask": poc_mask.to(device),
        "lig_core_xyz": lig_core_xyz.to(device),
        "lig_core_vdw": lig_core_vdw.to(device),
        "core_mask": core_mask.to(device),
    }


class AllCenterSE3PocketEncoder(nn.Module):
    """
    Strictly Permutation-Invariant All-Center & All-Atom Pocket-Ligand SE(3) Encoder.
    Permutation-invariant simultaneously across:
      - chiral centers c in {1..C},
      - substituents s in {1..4},
      - ligand core atoms l in {1..L},
      - protein pocket atoms k in {1..K}.
    """

    def __init__(self, mode: str = "full", hidden_dim: int = 24, n_rbf: int = 12, dropout: float = 0.25):
        super().__init__()
        assert mode in VALID_MODES, f"Invalid mode: {mode}"
        self.mode = mode
        self.rbf_poc = GaussianRBF(1.5, 8.5, n_rbf)
        self.rbf_pair = GaussianRBF(1.8, 7.5, 8)

        # 12 clean, variance-controlled, strictly O(3)- & permutation-invariant strain channels:
        #   - Mild channels use masked MEAN across centers (zero n_chiral noise inflation)
        #   - Cliff channels (tau > 0, exact 0.0 on unstrained spectator centers) use BOTH
        #     raw SUM (additive thermodynamics, L2-regularized) AND MAX
        #   - Non-compressing cliff basis stays linear across Bin 4 -> Bin 5 (avoiding log over-compression
        #     while remaining exact 0.0 on Bin 1 flats & unstrained FEP+ leads).
        self.strain_dim = 12

        if mode in ("o3_contacts", "full"):
            # All-center O(3) local pocket interaction encoder
            self.poc_o3_mlp = nn.Sequential(
                nn.Linear(10 + n_rbf + 3, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.poc_o3_attn = nn.Linear(hidden_dim, 1)

            self.sub_o3_proj = nn.Linear(6, hidden_dim, bias=False)
            self.poc_o3_key = nn.Linear(10, hidden_dim, bias=False)
            self.pair_o3_geom = nn.Linear(9, hidden_dim)  # rbf_pair(8) + inv_d(1)
            self.sub_o3_norm = nn.LayerNorm(hidden_dim)
            self.sub_o3_poc_attn = nn.Linear(hidden_dim, 1)
            self.sub_o3_sub_attn = nn.Linear(hidden_dim, 1)
            self.center_o3_attn = nn.Linear(2 * hidden_dim, 1)
            self.o3_scalar_dim = 10

        if mode in ("se3_frame_only", "full"):
            self.pair_priority = nn.Sequential(
                nn.Linear(12, 16),
                nn.SiLU(),
                nn.Linear(16, 2),
            )
            self.sub_se3_proj = nn.Linear(6, hidden_dim, bias=False)
            self.poc_se3_key = nn.Linear(10, hidden_dim, bias=False)
            self.pair_se3_geom = nn.Linear(14, hidden_dim)  # rbf_pair(8) + 6 local L-frame projs
            self.sub_se3_norm = nn.LayerNorm(hidden_dim)
            self.sub_se3_poc_attn = nn.Linear(hidden_dim, 1)
            self.sub_se3_sub_attn = nn.Linear(hidden_dim, 1)

            self.poc_se3_edge = nn.Sequential(
                nn.Linear(10 + n_rbf + 8, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.poc_se3_attn = nn.Linear(hidden_dim, 1)

            self.frame_w_mlp = nn.Sequential(
                nn.Linear(10 + n_rbf, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 2),
            )
            self.center_se3_attn = nn.Linear(2 * hidden_dim + 8, 1)
            self.se3_scalar_dim = 8

        if mode == "strain_only":
            self.geom_out_dim = self.strain_dim
        elif mode == "o3_contacts":
            self.geom_out_dim = 2 * hidden_dim + self.o3_scalar_dim
        elif mode == "se3_frame_only":
            self.geom_out_dim = 2 * hidden_dim + self.se3_scalar_dim
        elif mode == "full":
            self.geom_out_dim = 4 * hidden_dim + self.o3_scalar_dim + self.se3_scalar_dim

    @staticmethod
    def _safe_unit(v: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        return v / torch.sqrt((v * v).sum(dim=-1, keepdim=True) + eps * eps)

    @staticmethod
    def _masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
        has_any = mask.any(dim=dim, keepdim=True)
        safe_mask = mask | (~has_any)
        w = F.softmax(logits.masked_fill(~safe_mask.unsqueeze(-1), -1e9), dim=dim)
        return w * mask.unsqueeze(-1).to(w.dtype)

    @staticmethod
    def _log_quad(x: torch.Tensor, tau: float, scale: float) -> torch.Tensor:
        r = F.relu(x - tau)
        return torch.log1p((r * r) / (scale * scale + scale * r))

    @staticmethod
    def _cliff_quad(x: torch.Tensor, tau: float, knee: float, cap: float = 3.5) -> torch.Tensor:
        """
        Non-compressing excess-cliff basis:
          - Exact 0.0 for x <= tau (protects Bin 1 flats & unstrained FEP+ leads)
          - Quadratic near threshold (suppresses thermal jitter)
          - Linear over realistic cliff range (r / knee), only gently capped at `cap` for extreme outliers
        """
        r = F.relu(x - tau)
        lin = (r * r) / (knee * knee + knee * r)
        return cap * torch.tanh(lin / cap)

    def compute_allcenter_strain(
        self,
        centers_xyz: torch.Tensor,
        centers_sub_xyz: torch.Tensor,
        centers_sub_feats: torch.Tensor,
        centers_ideal: torch.Tensor,
        centers_conf: torch.Tensor,
        center_mask: torch.Tensor,
        mmff_hopt: torch.Tensor,
        mmff_valid: torch.Tensor,
        n_heavy: torch.Tensor,
        n_chiral: torch.Tensor,
        is_chiral: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes strictly O(3)- & permutation-invariant all-center strain vector (B, 15),
        all-center Boltz-2 local confidence defects (B, 4) [sum & max of iPAE, pLDDT],
        and sharp excess-strain activity gate (B,).
        """
        B, C, _, _ = centers_sub_xyz.shape
        cm_f = center_mask.to(centers_xyz.dtype)  # (B, C)
        chi_bc = is_chiral.unsqueeze(1) * cm_f  # (B, C)

        v_all = centers_sub_xyz - centers_xyz.unsqueeze(2)  # (B, C, 4, 3)
        u_all = self._safe_unit(v_all)
        lens_all = torch.linalg.norm(v_all, dim=-1)  # (B, C, 4)

        heavy_score = -10.0 * centers_sub_feats[:, :, :, 5] + centers_sub_feats[:, :, :, 0]
        top3_idx = torch.topk(heavy_score, k=3, dim=2).indices  # (B, C, 3)
        idx3 = top3_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        v3 = torch.gather(v_all, 2, idx3)
        u3 = torch.gather(u_all, 2, idx3)
        l3 = torch.gather(lens_all, 2, top3_idx)

        v0, v1, v2 = v3[:, :, 0], v3[:, :, 1], v3[:, :, 2]
        u0, u1, u2 = u3[:, :, 0], u3[:, :, 1], u3[:, :, 2]

        obs_abs_raw_vol = (v0 * torch.cross(v1, v2, dim=-1)).sum(dim=-1).abs()
        obs_abs_unit_vol = (u0 * torch.cross(u1, u2, dim=-1)).sum(dim=-1).abs()

        tet_vol_def = (centers_ideal[:, :, 0] - obs_abs_raw_vol).clamp(-0.6, 3.0)
        tet_uvol_def = (centers_ideal[:, :, 1] - obs_abs_unit_vol).clamp(-0.25, 1.2)

        l3_sorted = torch.sort(l3, dim=-1).values
        eq_l_sorted = torch.sort(centers_ideal[:, :, 2:5], dim=-1).values
        tet_bond_rmsd = torch.sqrt(((l3_sorted - eq_l_sorted) ** 2).mean(dim=-1) + 1e-8).clamp(max=0.6)

        ang01 = torch.rad2deg(torch.acos((u0 * u1).sum(dim=-1).clamp(-0.9999, 0.9999)))
        ang02 = torch.rad2deg(torch.acos((u0 * u2).sum(dim=-1).clamp(-0.9999, 0.9999)))
        ang12 = torch.rad2deg(torch.acos((u1 * u2).sum(dim=-1).clamp(-0.9999, 0.9999)))
        obs_angs_sorted = torch.sort(torch.stack([ang01, ang02, ang12], dim=-1), dim=-1).values
        eq_angs_sorted = torch.sort(centers_ideal[:, :, 5:8], dim=-1).values
        tet_ang_rmsd = torch.sqrt(((obs_angs_sorted - eq_angs_sorted) ** 2).mean(dim=-1) + 1e-8).clamp(
            max=35.0
        )

        # Soft burial weight per center c (buried_frac in centers_ideal[:, :, 8])
        0.25 + 0.75 * torch.sigmoid(3.5 * (centers_ideal[:, :, 8] - 0.40))

        # Per-center two-scale strain defects:
        #   - Mild channels (tau near 0): gentle log-quad averaged across centers
        #   - Cliff channels (tau > 0): exact 0.0 on unstrained spectator centers, linear across Bin 4->5
        d_vol_mild_c = self._log_quad(tet_vol_def, tau=-0.02, scale=0.11) * chi_bc
        d_vol_cliff_c = self._cliff_quad(tet_vol_def, tau=0.06, knee=0.14, cap=3.5) * chi_bc
        d_uvol_mild_c = self._log_quad(tet_uvol_def, tau=-0.01, scale=0.038) * chi_bc
        d_uvol_cliff_c = self._cliff_quad(tet_uvol_def, tau=0.022, knee=0.045, cap=3.5) * chi_bc
        d_ang_c = self._cliff_quad(tet_ang_rmsd, tau=2.4, knee=3.5, cap=3.5) * chi_bc
        d_bond_c = self._cliff_quad(tet_bond_rmsd, tau=0.026, knee=0.042, cap=3.0) * chi_bc

        denom_c = cm_f.sum(dim=1).clamp(min=1.0)
        sqrt_c = torch.sqrt(denom_c)
        mean_vol_mild = d_vol_mild_c.sum(dim=1) / denom_c
        sum_vol_cliff = d_vol_cliff_c.sum(dim=1)
        ssum_vol_cliff = sum_vol_cliff / sqrt_c
        max_vol_cliff = d_vol_cliff_c.amax(dim=1)

        mean_uvol_mild = d_uvol_mild_c.sum(dim=1) / denom_c
        sum_uvol_cliff = d_uvol_cliff_c.sum(dim=1)
        sum_uvol_cliff / sqrt_c
        max_uvol_cliff = d_uvol_cliff_c.amax(dim=1)

        max_ang = d_ang_c.amax(dim=1)
        max_bond = d_bond_c.amax(dim=1)

        # Molecular MMFF94_hopt per heavy atom (calibrated cleanly above unstrained baseline)
        hopt_per_atom = (mmff_hopt / n_heavy.clamp(min=8.0)).clamp(-2.0, 30.0)
        is_single = (n_chiral <= 1.5).to(hopt_per_atom.dtype) * is_chiral
        d_hopt_mod = self._log_quad(hopt_per_atom, tau=1.35, scale=1.70) * mmff_valid * is_chiral
        d_hopt_steep = (
            self._cliff_quad(hopt_per_atom, tau=2.00, knee=1.80, cap=4.0) * mmff_valid * is_chiral
        )
        d_hopt_single = (
            self._cliff_quad(hopt_per_atom, tau=1.10, knee=1.40, cap=4.0) * mmff_valid * is_single
        )

        strain_vec = torch.stack(
            [
                mean_vol_mild,
                sum_vol_cliff,
                max_vol_cliff,
                mean_uvol_mild,
                sum_uvol_cliff,
                max_uvol_cliff,
                ssum_vol_cliff,
                max_ang,
                max_bond,
                d_hopt_mod,
                d_hopt_steep,
                d_hopt_single,
            ],
            dim=-1,
        )

        # Per-center local Boltz-2 confidence frustration (max across all centers)
        d_ipae_c = self._log_quad(centers_conf[:, :, 0], tau=2.6, scale=2.2) * chi_bc
        d_plddt_c = self._log_quad(0.88 - centers_conf[:, :, 1], tau=0.0, scale=0.14) * chi_bc
        conf_def = torch.stack([d_ipae_c.amax(dim=1), d_plddt_c.amax(dim=1)], dim=-1)

        # Sharp excess-strain activity gate (exact ~0 on unstrained FEP+ leads & Bin 1 flat controls)
        activity_gate = torch.tanh(
            0.9 * max_vol_cliff
            + 0.9 * max_uvol_cliff
            + 0.55 * max_ang
            + 0.40 * max_bond
            + 0.65 * d_hopt_mod
            + 0.85 * d_hopt_steep
            + 0.55 * d_hopt_single
        )
        return strain_vec, conf_def, activity_gate

    def _compute_residue_L_frames(self, poc_bb_ncac: torch.Tensor, poc_mask: torch.Tensor):
        bb_n = poc_bb_ncac[:, :, 0, :]
        bb_ca = poc_bb_ncac[:, :, 1, :]
        bb_c = poc_bb_ncac[:, :, 2, :]
        v_n = bb_n - bb_ca
        v_c = bb_c - bb_ca
        has_bb = (
            (torch.linalg.norm(v_n, dim=-1) > 1e-3) & (torch.linalg.norm(v_c, dim=-1) > 1e-3) & poc_mask
        )
        e1 = self._safe_unit(v_n)
        v_c_orth = v_c - (v_c * e1).sum(dim=-1, keepdim=True) * e1
        e2 = self._safe_unit(v_c_orth)
        e3 = self._safe_unit(torch.cross(e1, e2, dim=-1))
        valid_f = has_bb.unsqueeze(-1).to(e1.dtype)
        return e1 * valid_f, e2 * valid_f, e3 * valid_f

    def _compute_o3_branch(
        self,
        centers_xyz: torch.Tensor,
        centers_sub_xyz: torch.Tensor,
        centers_sub_feats: torch.Tensor,
        centers_ideal: torch.Tensor,
        centers_conf: torch.Tensor,
        center_mask: torch.Tensor,
        poc_xyz: torch.Tensor,
        poc_feats: torch.Tensor,
        poc_vdw: torch.Tensor,
        poc_mask: torch.Tensor,
        lig_core_xyz: torch.Tensor,
        lig_core_vdw: torch.Tensor,
        core_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, _ = centers_xyz.shape
        K = poc_xyz.shape[1]
        cm_f = center_mask.to(centers_xyz.dtype)

        # Core <-> pocket O(3) steric overlaps aggregated permutation-invariantly onto pocket atoms
        d_cp = torch.cdist(lig_core_xyz, poc_xyz).clamp(min=1e-4)  # (B, L, K)
        pair_valid = core_mask.unsqueeze(2) & poc_mask.unsqueeze(1)
        vdw_sum = lig_core_vdw.unsqueeze(2) + poc_vdw.unsqueeze(1)
        overlap = F.relu(0.90 * vdw_sum - d_cp) * pair_valid.to(d_cp.dtype)
        clash_mat = overlap * overlap
        lj_mat = torch.where(
            pair_valid & (d_cp < 4.5),
            (0.78 * vdw_sum / d_cp.clamp(min=1.0)) ** 6,
            torch.zeros_like(d_cp),
        ).clamp(max=25.0)

        poc_clash = torch.log1p(clash_mat.sum(dim=1)).unsqueeze(-1)  # (B, K, 1)
        poc_lj = torch.log1p(lj_mat.sum(dim=1) / 5.0).unsqueeze(-1)
        poc_core_mind = (
            d_cp.masked_fill(~pair_valid, 100.0).min(dim=1).values.clamp(max=10.0) / 5.0
        ).unsqueeze(-1)

        # Vectorize across all valid centers c = 1..C: (B, C, K)
        d_p = torch.linalg.norm(poc_xyz.unsqueeze(1) - centers_xyz.unsqueeze(2), dim=-1).clamp(
            min=1e-4
        )  # (B, C, K)
        rbf_p = self.rbf_poc(d_p)  # (B, C, K, n_rbf)
        loc_bias = -2.0 * F.relu(d_p - 8.5).unsqueeze(-1)  # smooth radial locality around each center c

        pf_exp = poc_feats.unsqueeze(1).expand(B, C, K, -1)
        pc_exp = poc_clash.unsqueeze(1).expand(B, C, K, -1)
        pl_exp = poc_lj.unsqueeze(1).expand(B, C, K, -1)
        pm_exp = poc_core_mind.unsqueeze(1).expand(B, C, K, -1)

        h_poc = self.poc_o3_mlp(
            torch.cat([pf_exp, rbf_p, pc_exp, pl_exp, pm_exp], dim=-1)
        )  # (B, C, K, H)
        pm_bc = poc_mask.unsqueeze(1).expand(B, C, K)
        att_p = self._masked_softmax(self.poc_o3_attn(h_poc) + loc_bias, pm_bc, dim=2)
        poc_pool_c = (att_p * h_poc).sum(dim=2)  # (B, C, H)

        # Factorized Substituent <-> Pocket O(3) set-to-set attention across all centers (B, C, 4, K)
        # Flatten (B*C) for memory-clean vectorized cdist
        sub_flat = centers_sub_xyz.reshape(B * C, 4, 3)
        poc_flat = poc_xyz.unsqueeze(1).expand(B, C, K, 3).reshape(B * C, K, 3)
        d_sp = torch.cdist(sub_flat, poc_flat).clamp(min=1e-4).reshape(B, C, 4, K)
        rbf_sp = self.rbf_pair(d_sp)
        inv_sp = (1.0 / d_sp.clamp(min=1.5)).unsqueeze(-1)
        h_sp = F.silu(
            self.sub_o3_norm(
                self.sub_o3_proj(centers_sub_feats).unsqueeze(3)
                + self.poc_o3_key(poc_feats).unsqueeze(1).unsqueeze(2)
                + self.pair_o3_geom(torch.cat([rbf_sp, inv_sp], dim=-1))
            )
        )  # (B, C, 4, K, H)
        sp_mask = poc_mask.unsqueeze(1).unsqueeze(2).expand(B, C, 4, K)
        att_sp = self._masked_softmax(
            self.sub_o3_poc_attn(h_sp) - 2.0 * F.relu(d_sp - 8.5).unsqueeze(-1), sp_mask, dim=3
        )
        h_sub = (att_sp * h_sp).sum(dim=3)  # (B, C, 4, H)
        att_s = F.softmax(self.sub_o3_sub_attn(h_sub), dim=2)
        sub_pool_c = (att_s * h_sub).sum(dim=2)  # (B, C, H)

        # Strictly permutation-invariant center-level attention pooling over c in {1..C}
        c_repr = torch.cat([poc_pool_c, sub_pool_c], dim=-1)  # (B, C, 2H)
        att_c = self._masked_softmax(self.center_o3_attn(c_repr), center_mask, dim=1)
        c_pool = (att_c * c_repr).sum(dim=1)  # (B, 2H)

        # Strictly permutation-invariant O(3) scalars pooled across all valid centers
        sub_min_d = d_sp.masked_fill(~sp_mask, 100.0).min(dim=-1).values  # (B, C, 4)
        sub_min_sorted = torch.sort(sub_min_d.clamp(max=10.0) / 5.0, dim=-1).values  # (B, C, 4)
        denom_c = cm_f.sum(dim=1).clamp(min=1.0)
        sub_m0 = (sub_min_sorted[:, :, 0] * cm_f).sum(dim=1) / denom_c
        sub_m1 = (sub_min_sorted[:, :, 1] * cm_f).sum(dim=1) / denom_c
        sub_m2 = (sub_min_sorted[:, :, 2] * cm_f).sum(dim=1) / denom_c

        bur_mean = (centers_ideal[:, :, 8] * cm_f).sum(dim=1) / denom_c
        sasa_mean = (centers_conf[:, :, 2] * cm_f).sum(dim=1) / denom_c
        poc_dens_mean = (centers_ideal[:, :, 9] * cm_f).sum(dim=1) / denom_c

        core_min_d = d_cp.masked_fill(~pair_valid, 100.0).amin(dim=(1, 2)).clamp(max=10.0) / 5.0
        n_valid_pairs = pair_valid.to(d_cp.dtype).sum(dim=(1, 2)).clamp(min=1.0)
        core_c4 = (pair_valid & (d_cp < 4.0)).to(d_cp.dtype).sum(dim=(1, 2)) / n_valid_pairs

        o3_scalars = torch.stack(
            [
                torch.log1p(clash_mat.sum(dim=(1, 2)).clamp(max=50.0)),
                torch.log1p(lj_mat.sum(dim=(1, 2)).clamp(max=200.0) / 10.0),
                core_min_d,
                core_c4,
                bur_mean,
                sasa_mean,
                poc_dens_mean,
                sub_m0,
                sub_m1,
                sub_m2,
            ],
            dim=-1,
        )
        return torch.cat([c_pool, o3_scalars], dim=-1), o3_scalars

    def _compute_se3_branch(
        self,
        centers_xyz: torch.Tensor,
        centers_sub_xyz: torch.Tensor,
        centers_sub_feats: torch.Tensor,
        center_mask: torch.Tensor,
        poc_xyz: torch.Tensor,
        poc_feats: torch.Tensor,
        poc_bb_ncac: torch.Tensor,
        poc_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, _ = centers_xyz.shape
        K = poc_xyz.shape[1]
        cm_f = center_mask.to(centers_xyz.dtype)

        v_sub = centers_sub_xyz - centers_xyz.unsqueeze(2)  # (B, C, 4, 3)
        u_sub = self._safe_unit(v_sub)

        e1_j, e2_j, e3_j = self._compute_residue_L_frames(poc_bb_ncac, poc_mask)  # (B, K, 3)

        # Factorized Substituent <-> Pocket SE(3) local residue L-frame MP across all centers (B, C, 4, K)
        rel_sp = centers_sub_xyz.unsqueeze(3) - poc_xyz.unsqueeze(1).unsqueeze(2)  # (B, C, 4, K, 3)
        d_sp = torch.linalg.norm(rel_sp, dim=-1).clamp(min=1e-4)
        r_sp_hat = rel_sp / d_sp.unsqueeze(-1)

        e1_exp = e1_j.unsqueeze(1).unsqueeze(2)
        e2_exp = e2_j.unsqueeze(1).unsqueeze(2)
        e3_exp = e3_j.unsqueeze(1).unsqueeze(2)
        u_exp = u_sub.unsqueeze(3)

        proj_feats = torch.cat(
            [
                self.rbf_pair(d_sp),
                (r_sp_hat * e1_exp).sum(dim=-1, keepdim=True),
                (r_sp_hat * e2_exp).sum(dim=-1, keepdim=True),
                (r_sp_hat * e3_exp).sum(dim=-1, keepdim=True),  # SE(3) odd
                (u_exp * e1_exp).sum(dim=-1, keepdim=True),
                (u_exp * e2_exp).sum(dim=-1, keepdim=True),
                (u_exp * e3_exp).sum(dim=-1, keepdim=True),  # SE(3) odd
            ],
            dim=-1,
        )
        sp_mask = poc_mask.unsqueeze(1).unsqueeze(2).expand(B, C, 4, K)
        h_sp = F.silu(
            self.sub_se3_norm(
                self.sub_se3_proj(centers_sub_feats).unsqueeze(3)
                + self.poc_se3_key(poc_feats).unsqueeze(1).unsqueeze(2)
                + self.pair_se3_geom(proj_feats)
            )
        )
        att_sp = self._masked_softmax(
            self.sub_se3_poc_attn(h_sp) - 2.0 * F.relu(d_sp - 8.5).unsqueeze(-1), sp_mask, dim=3
        )
        h_sub = (att_sp * h_sp).sum(dim=3)  # (B, C, 4, H)
        att_s = F.softmax(self.sub_se3_sub_attn(h_sub), dim=2)
        sub_se3_pool_c = (att_s * h_sub).sum(dim=2)  # (B, C, H)

        fk = centers_sub_feats.unsqueeze(3).expand(B, C, 4, 4, -1)
        fm = centers_sub_feats.unsqueeze(2).expand(B, C, 4, 4, -1)
        w_km = self.pair_priority(torch.cat([fk, fm], dim=-1))  # (B, C, 4, 4, 2)
        w_antisym = 0.5 * (w_km - w_km.transpose(2, 3))
        u_cross = torch.cross(
            u_sub.unsqueeze(3).expand(B, C, 4, 4, 3),
            u_sub.unsqueeze(2).expand(B, C, 4, 4, 3),
            dim=-1,
        )
        c1_u = self._safe_unit((w_antisym[..., 0:1] * u_cross).sum(dim=(2, 3)))  # (B, C, 3)
        c2_u = self._safe_unit((w_antisym[..., 1:2] * u_cross).sum(dim=(2, 3)))

        mw_diff = centers_sub_feats[:, :, :, 0].unsqueeze(3) - centers_sub_feats[:, :, :, 0].unsqueeze(2)
        pol_f = centers_sub_feats[:, :, :, 2] + 0.5 * centers_sub_feats[:, :, :, 4]
        pol_diff = pol_f.unsqueeze(3) - pol_f.unsqueeze(2)
        c_steric = self._safe_unit((mw_diff.unsqueeze(-1) * u_cross).sum(dim=(2, 3)))
        c_polar = self._safe_unit((pol_diff.unsqueeze(-1) * u_cross).sum(dim=(2, 3)))

        rel_p = poc_xyz.unsqueeze(1) - centers_xyz.unsqueeze(2)  # (B, C, K, 3)
        d_p = torch.linalg.norm(rel_p, dim=-1).clamp(min=1e-4)
        r_hat = rel_p / d_p.unsqueeze(-1)
        rbf_p = self.rbf_poc(d_p)
        loc_bias = -2.0 * F.relu(d_p - 8.5).unsqueeze(-1)

        pf_exp = poc_feats.unsqueeze(1).expand(B, C, K, -1)
        pm_bc = poc_mask.unsqueeze(1).expand(B, C, K)
        fw = self._masked_softmax(
            self.frame_w_mlp(torch.cat([pf_exp, rbf_p], dim=-1)) + loc_bias, pm_bc, dim=2
        )
        pf1 = self._safe_unit((fw[:, :, :, 0:1] * r_hat).sum(dim=2))
        v_pf2 = (fw[:, :, :, 1:2] * r_hat).sum(dim=2)
        pf2 = self._safe_unit(v_pf2 - (v_pf2 * pf1).sum(dim=-1, keepdim=True) * pf1)
        pf3 = self._safe_unit(torch.cross(pf1, pf2, dim=-1))  # (B, C, 3)

        w_l = (torch.exp(-((d_p / 5.5) ** 2)) * pm_bc.to(d_p.dtype)).unsqueeze(-1)
        l_frame_u = self._safe_unit((w_l * e3_j.unsqueeze(1)).sum(dim=2))

        u_mw_dip = self._safe_unit((centers_sub_feats[:, :, :, 0:1] * u_sub).sum(dim=2))
        u_pol_dip = self._safe_unit((pol_f.unsqueeze(-1) * u_sub).sum(dim=2))

        e3_bc = e3_j.unsqueeze(1)  # (B, 1, K, 3)
        se3_edge = torch.cat(
            [
                (r_hat * c1_u.unsqueeze(2)).sum(dim=-1, keepdim=True),
                (r_hat * c2_u.unsqueeze(2)).sum(dim=-1, keepdim=True),
                (r_hat * c_steric.unsqueeze(2)).sum(dim=-1, keepdim=True),
                (r_hat * c_polar.unsqueeze(2)).sum(dim=-1, keepdim=True),
                (r_hat * pf3.unsqueeze(2)).sum(dim=-1, keepdim=True),
                (e3_bc * u_mw_dip.unsqueeze(2)).sum(dim=-1, keepdim=True),
                (e3_bc * u_pol_dip.unsqueeze(2)).sum(dim=-1, keepdim=True),
                (e3_bc * c_steric.unsqueeze(2)).sum(dim=-1, keepdim=True),
            ],
            dim=-1,
        )
        h_p = self.poc_se3_edge(torch.cat([pf_exp, rbf_p, se3_edge], dim=-1))
        att_p = self._masked_softmax(self.poc_se3_attn(h_p) + loc_bias, pm_bc, dim=2)
        poc_se3_pool_c = (att_p * h_p).sum(dim=2)  # (B, C, H)

        se3_scalars_c = torch.stack(
            [
                (u_mw_dip * pf3).sum(dim=-1),
                (u_pol_dip * pf3).sum(dim=-1),
                (u_mw_dip * l_frame_u).sum(dim=-1),
                (u_pol_dip * l_frame_u).sum(dim=-1),
                (u_mw_dip * c_polar).sum(dim=-1),
                (u_pol_dip * c_steric).sum(dim=-1),
                (c_steric * pf3).sum(dim=-1),
                (c_steric * l_frame_u).sum(dim=-1),
            ],
            dim=-1,
        )  # (B, C, 8)

        # Strictly permutation-invariant center-level pooling across c in {1..C}
        c_full = torch.cat([sub_se3_pool_c, poc_se3_pool_c, se3_scalars_c], dim=-1)  # (B, C, 2H+8)
        att_c = self._masked_softmax(self.center_se3_attn(c_full), center_mask, dim=1)
        c_pool = (att_c * c_full).sum(dim=1)  # (B, 2H+8)
        se3_scalars = (se3_scalars_c * cm_f.unsqueeze(-1)).sum(dim=1) / cm_f.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)
        return c_pool, se3_scalars

    def forward(self, batch: dict, coord_transform=None):
        def tf(x):
            return coord_transform(x) if coord_transform is not None else x

        centers_xyz = tf(batch["centers_xyz"])
        centers_sub_xyz = tf(batch["centers_sub_xyz"])
        centers_sub_feats = batch["centers_sub_feats"]
        centers_ideal = batch["centers_ideal"]
        centers_conf = batch["centers_conf"]
        center_mask = batch["center_mask"]

        if self.mode == "strain_only":
            s_vec, conf_def, a_gate = self.compute_allcenter_strain(
                centers_xyz,
                centers_sub_xyz,
                centers_sub_feats,
                centers_ideal,
                centers_conf,
                center_mask,
                batch["mmff_hopt"],
                batch["mmff_valid"],
                batch["n_heavy"],
                batch["n_chiral"],
                batch["is_chiral"],
            )
            return s_vec, (s_vec, conf_def), a_gate

        poc_xyz = tf(batch["poc_xyz"])
        poc_feats = batch["poc_feats"]
        poc_mask = batch["poc_mask"]

        if self.mode == "o3_contacts":
            lig_core_xyz = tf(batch["lig_core_xyz"])
            o3_feat, o3_sc = self._compute_o3_branch(
                centers_xyz,
                centers_sub_xyz,
                centers_sub_feats,
                centers_ideal,
                centers_conf,
                center_mask,
                poc_xyz,
                poc_feats,
                batch["poc_vdw"],
                poc_mask,
                lig_core_xyz,
                batch["lig_core_vdw"],
                batch["core_mask"],
            )
            return o3_feat, (o3_sc, None), torch.ones_like(batch["n_heavy"])

        poc_bb_ncac = tf(batch["poc_bb_ncac"])
        se3_feat, se3_sc = self._compute_se3_branch(
            centers_xyz,
            centers_sub_xyz,
            centers_sub_feats,
            center_mask,
            poc_xyz,
            poc_feats,
            poc_bb_ncac,
            poc_mask,
        )

        if self.mode == "se3_frame_only":
            return se3_feat, (se3_sc, None), torch.ones_like(batch["n_heavy"])

        lig_core_xyz = tf(batch["lig_core_xyz"])
        o3_feat, _ = self._compute_o3_branch(
            centers_xyz,
            centers_sub_xyz,
            centers_sub_feats,
            centers_ideal,
            centers_conf,
            center_mask,
            poc_xyz,
            poc_feats,
            batch["poc_vdw"],
            poc_mask,
            lig_core_xyz,
            batch["lig_core_vdw"],
            batch["core_mask"],
        )
        s_vec, conf_def, a_gate = self.compute_allcenter_strain(
            centers_xyz,
            centers_sub_xyz,
            centers_sub_feats,
            centers_ideal,
            centers_conf,
            center_mask,
            batch["mmff_hopt"],
            batch["mmff_valid"],
            batch["n_heavy"],
            batch["n_chiral"],
            batch["is_chiral"],
        )
        return torch.cat([o3_feat, se3_feat], dim=-1), (s_vec, conf_def), a_gate
