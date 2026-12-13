"""PoseBusters 0.6.5 and independent five-criterion geometry checks."""

from __future__ import annotations

import math
import tempfile
from importlib.metadata import version as pkg_version
from itertools import combinations
from pathlib import Path
from typing import Optional

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from . import strain as ssf

_PB_REDOCK_INSTANCE = None
_PB_DOCK_INSTANCE = None
_DIAST_GAS_CACHE: dict[str, dict] = {}


def get_pb_redock():
    """
    Unmodified official PoseBusters `config="redock"`: executes all 22 physical & protein-clash
    checks of `config="dock"` PLUS `identity` (`molecular_formula`, `molecular_bonds`,
    `double_bond_stereochemistry`, `tetrahedral_chirality`) against `mol_true`
    """
    global _PB_REDOCK_INSTANCE
    if _PB_REDOCK_INSTANCE is None:
        from posebusters import PoseBusters

        _PB_REDOCK_INSTANCE = PoseBusters(config="redock")
    return _PB_REDOCK_INSTANCE


def get_pb_dock():
    global _PB_DOCK_INSTANCE
    if _PB_DOCK_INSTANCE is None:
        from posebusters import PoseBusters

        _PB_DOCK_INSTANCE = PoseBusters(config="dock")
    return _PB_DOCK_INSTANCE


def get_posebusters_version() -> str:
    return pkg_version("posebusters")


def get_diast_or_flat_gas_reference(smiles: str, is_epimer: bool = False) -> dict:
    """
    For enantiomers: strictly flat-SMILES-keyed gas reference (`|ΔE_gas(R,S)| == 0.000000`).
    For multi-chiral epimers: exact 3D-reflected diastereomer-equivalence key (`max |ΔE_gas| == 0.0`
    between mirror enantiomers, while giving each diastereomer its true equilibrium gas energy).
    """
    if not is_epimer:
        return ssf.get_flat_gas_phase_reference(smiles)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ssf.get_flat_gas_phase_reference(smiles)

    mol_h = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=16, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=8, params=params))
    if not cids:
        return ssf.get_flat_gas_phase_reference(smiles)

    # Canonical diastereomer key = min(canonical_smiles(mol_3d), canonical_smiles(mirror(mol_3d)))
    m0 = Chem.RemoveHs(Chem.Mol(mol_h, False, cids[0]))
    Chem.AssignStereochemistryFrom3D(m0, replaceExistingTags=True)
    s_pos = Chem.MolToSmiles(m0, isomericSmiles=True, canonical=True)

    m_mir = Chem.Mol(m0)
    conf_m = m_mir.GetConformer()
    for idx in range(m_mir.GetNumAtoms()):
        p = conf_m.GetAtomPosition(idx)
        conf_m.SetAtomPosition(idx, (-p.x, -p.y, -p.z))
    Chem.AssignStereochemistryFrom3D(m_mir, replaceExistingTags=True)
    s_neg = Chem.MolToSmiles(m_mir, isomericSmiles=True, canonical=True)
    dkey = min(s_pos, s_neg)

    if dkey in _DIAST_GAS_CACHE:
        return _DIAST_GAS_CACHE[dkey]

    ref_iso = Chem.MolFromSmiles(dkey)
    if ref_iso is None:
        return ssf.get_flat_gas_phase_reference(smiles)
    ref_h = Chem.AddHs(ref_iso)
    p2 = AllChem.ETKDGv3()
    p2.randomSeed = 42
    p2.useSmallRingTorsions = True
    cids2 = list(AllChem.EmbedMultipleConfs(ref_h, numConfs=16, params=p2))
    if not cids2:
        p2.useRandomCoords = True
        cids2 = list(AllChem.EmbedMultipleConfs(ref_h, numConfs=8, params=p2))

    best_cid = cids2[0] if cids2 else -1
    e_min = None
    mmff_ok = False
    props = AllChem.MMFFGetMoleculeProperties(ref_h)
    if props is not None and cids2:
        for cid in cids2:
            ff = AllChem.MMFFGetMoleculeForceField(ref_h, props, confId=cid)
            if ff is None:
                continue
            ff.Minimize(maxIts=500)
            e = float(ff.CalcEnergy())
            if e_min is None or e < e_min:
                e_min = e
                best_cid = cid
                mmff_ok = True

    flat_mol = Chem.Mol(ref_iso)
    Chem.RemoveStereochemistry(flat_mol)
    conf_best = ref_h.GetConformer(best_cid) if best_cid >= 0 else None
    n_heavy = flat_mol.GetNumHeavyAtoms()
    flat_coords = np.zeros((n_heavy, 3), dtype=np.float64) if conf_best is not None else None
    if conf_best is not None:
        for i in range(n_heavy):
            p = conf_best.GetAtomPosition(i)
            flat_coords[i] = (p.x, p.y, p.z)

    out = {
        "flat_smiles": dkey,
        "flat_mol": flat_mol,
        "flat_coords": flat_coords,
        "mmff_gas_min_energy": e_min,
        "mmff_gas_ok": mmff_ok,
    }
    _DIAST_GAS_CACHE[dkey] = out
    return out


def build_true_reference_mol_3d(
    ref_smiles: str,
    true_coords_override: Optional[np.ndarray] = None,
) -> Chem.Mol:
    """
    Build a 3D reference `Chem.Mol` with the EXACT input stereochemistry of `ref_smiles`.
    If `true_coords_override` is supplied (e.g. pocket-aligned crystal ligand coordinates),
    uses those exact 3D heavy-atom coordinates. Otherwise embeds a low-energy 3D reference conformer
    and verifies that 3D IUPAC-2013 CIP matches `ref_smiles` across every stereocenter (including
    pyramidal chiral sulfoxides).
    """
    ref_mol = Chem.MolFromSmiles(ref_smiles)
    if ref_mol is None:
        raise ValueError(f"Invalid SMILES: {ref_smiles}")
    exp_centers = Chem.FindMolChiralCenters(
        ref_mol, includeUnassigned=True, useLegacyImplementation=False
    )
    "".join(c for _, c in exp_centers)
    n_heavy = ref_mol.GetNumHeavyAtoms()

    if true_coords_override is not None:
        assert len(true_coords_override) == n_heavy
        m_out = Chem.Mol(ref_mol)
        conf = Chem.Conformer(n_heavy)
        for i in range(n_heavy):
            x, y, z = true_coords_override[i]
            conf.SetAtomPosition(i, (float(x), float(y), float(z)))
        m_out.RemoveAllConformers()
        m_out.AddConformer(conf, assignId=True)
        return m_out

    from posebusters.tools.inchi import standardize_and_get_inchi

    target_inchi = standardize_and_get_inchi(Chem.MolFromSmiles(ref_smiles))

    def _try_make_3d(seed_val: int, use_rand: bool) -> Chem.Mol | None:
        mh = Chem.AddHs(Chem.Mol(ref_mol))
        pr = AllChem.ETKDGv3()
        pr.randomSeed = seed_val
        pr.useSmallRingTorsions = True
        pr.useRandomCoords = use_rand
        cid_i = AllChem.EmbedMolecule(mh, pr)
        if cid_i < 0:
            return None
        try:
            props = AllChem.MMFFGetMoleculeProperties(mh)
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mh, props)
                if ff is not None:
                    ff.Minimize(maxIts=300)
            else:
                AllChem.UFFOptimizeMolecule(mh, maxIters=300)
        except Exception:
            pass
        m_nh = Chem.RemoveHs(mh)
        if standardize_and_get_inchi(m_nh) == target_inchi:
            return m_nh
        # Check exact spatial reflection (handles 1-center lone-pair sulfoxide inversion cleanly)
        m_mir = Chem.Mol(m_nh)
        cf = m_mir.GetConformer()
        for idx_a in range(n_heavy):
            pt = cf.GetAtomPosition(idx_a)
            cf.SetAtomPosition(idx_a, (-pt.x, -pt.y, -pt.z))
        if standardize_and_get_inchi(m_mir) == target_inchi:
            return m_mir
        # For multi-chiral + sulfoxide epimers: if only pyramidal sulfur inverted, reflect O across S-C1-C2 plane
        for idx_c, _ in exp_centers:
            at = m_nh.GetAtomWithIdx(idx_c)
            if at.GetAtomicNum() == 16 and at.GetDegree() == 3:
                nbrs = [n.GetIdx() for n in at.GetNeighbors()]
                o_list = [n for n in nbrs if m_nh.GetAtomWithIdx(n).GetAtomicNum() == 8]
                others = [n for n in nbrs if m_nh.GetAtomWithIdx(n).GetAtomicNum() != 8]
                if len(o_list) == 1 and len(others) == 2:
                    m_sflip = Chem.Mol(m_nh)
                    cfs = m_sflip.GetConformer()
                    ps = np.array(cfs.GetAtomPosition(idx_c))
                    po = np.array(cfs.GetAtomPosition(o_list[0]))
                    p1 = np.array(cfs.GetAtomPosition(others[0]))
                    p2 = np.array(cfs.GetAtomPosition(others[1]))
                    # Plane spanned by (p1 - ps) and (p2 - ps) -> normal n_hat
                    n_vec = np.cross(p1 - ps, p2 - ps)
                    n_norm = float(np.linalg.norm(n_vec))
                    if n_norm > 1e-6:
                        n_hat = n_vec / n_norm
                        vo = po - ps
                        po_new = ps + (vo - 2.0 * float(np.dot(vo, n_hat)) * n_hat)
                        cfs.SetAtomPosition(
                            o_list[0], (float(po_new[0]), float(po_new[1]), float(po_new[2]))
                        )
                        if standardize_and_get_inchi(m_sflip) == target_inchi:
                            return m_sflip
        return None

    m_no_h = None
    for sv in (42, 137, 2026, 7, 99, 1234):
        m_no_h = _try_make_3d(sv, False)
        if m_no_h is not None:
            break
    if m_no_h is None:
        for sv in (42, 137, 2026, 7):
            m_no_h = _try_make_3d(sv, True)
            if m_no_h is not None:
                break
    if m_no_h is None:
        raise RuntimeError(f"Could not build InChI-verified 3D reference Mol for SMILES: {ref_smiles}")

    m_out = Chem.Mol(ref_mol)
    conf_src = m_no_h.GetConformer()
    conf_dst = Chem.Conformer(n_heavy)
    for i in range(n_heavy):
        p = conf_src.GetAtomPosition(i)
        conf_dst.SetAtomPosition(i, (float(p.x), float(p.y), float(p.z)))
    m_out.RemoveAllConformers()
    m_out.AddConformer(conf_dst, assignId=True)
    return m_out


def write_clean_receptor_pdb(cif_path: Path, lig_chain_name: str, out_pdb: Path):
    """Write all non-ligand, non-water receptor heavy atoms from `cif_path` to a clean `.pdb` file."""
    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    out_st = gemmi.Structure()
    out_st.name = "REC"
    out_m = gemmi.Model("1")
    chain_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    c_counter = 0
    for ch in model:
        if ch.name == lig_chain_name:
            continue
        out_c = gemmi.Chain(chain_chars[c_counter % len(chain_chars)])
        r_seq = 1
        for res in ch:
            rname = res.name.strip().upper()
            if rname in ("HOH", "WAT", "DOD"):
                continue
            rc = gemmi.Residue()
            rc.name = res.name[:3]
            rc.seqid = gemmi.SeqId(str(r_seq))
            for a in res:
                el = a.element.name.strip()
                if el in ("H", "D", ""):
                    continue
                ac = gemmi.Atom()
                ac.name = a.name
                ac.element = a.element
                ac.pos = a.pos
                ac.occ = 1.0
                ac.b_iso = float(a.b_iso)
                rc.add_atom(ac)
            if len(rc) > 0:
                out_c.add_residue(rc)
                r_seq += 1
        if len(out_c) > 0:
            out_m.add_chain(out_c)
            c_counter += 1
    out_st.add_model(out_m)
    out_st.write_pdb(str(out_pdb))


def run_official_posebusters_on_coords(
    cif_path: Path,
    ref_smiles: str,
    ordered_coords: np.ndarray,
    lig_chain_name: str,
    true_coords_override: Optional[np.ndarray] = None,
) -> dict:
    """
    Run PoseBusters redock with identity checks on predicted 3D ligand heavy-atom
    coordinates + predicted receptor `.pdb`, conditioned on `mol_true` carrying the true input
    stereochemistry.
    """
    ref_mol = Chem.MolFromSmiles(ref_smiles)
    flat_mol = Chem.Mol(ref_mol)
    Chem.RemoveStereochemistry(flat_mol)
    n_heavy = flat_mol.GetNumHeavyAtoms()

    pred_mol = Chem.Mol(flat_mol)
    conf_p = Chem.Conformer(n_heavy)
    for i in range(n_heavy):
        x, y, z = ordered_coords[i]
        conf_p.SetAtomPosition(i, (float(x), float(y), float(z)))
    pred_mol.RemoveAllConformers()
    pred_mol.AddConformer(conf_p, assignId=True)
    # Assign 3D stereochemistry strictly from predicted 3D coordinates
    Chem.AssignStereochemistryFrom3D(pred_mol, replaceExistingTags=True)

    true_mol = build_true_reference_mol_3d(ref_smiles, true_coords_override=true_coords_override)

    pb = get_pb_redock()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rec_pdb = td_p / "rec.pdb"
        write_clean_receptor_pdb(cif_path, lig_chain_name, rec_pdb)
        df = pb.bust(
            mol_pred=[pred_mol],
            mol_true=true_mol,
            mol_cond=str(rec_pdb),
            full_report=False,
        )

    row = df.iloc[0].to_dict()
    checks = {}
    for col, val in row.items():
        if isinstance(val, (bool, np.bool_)):
            checks[str(col)] = bool(val)
        elif (
            val is None
            or (isinstance(val, (float, np.floating)) and math.isnan(float(val)))
            or str(val) in ("<NA>", "nan", "NaN")
        ):
            checks[str(col)] = None
        elif isinstance(val, (int, np.integer, float, np.floating)):
            # PoseBusters occasionally emits 1.0/0.0 floats when NaNs exist in other rows
            if str(col) not in ("rmsd",) and val in (0, 1, 0.0, 1.0):
                checks[str(col)] = bool(int(val))
            else:
                checks[str(col)] = round(float(val), 5)

    # Explicit required PoseBusters v0.6.5 `redock` check columns so missing/NaN/None never silently passes:
    required_stereoblind_dock_cols = (
        "mol_pred_loaded",
        "mol_cond_loaded",
        "sanitization",
        "inchi_convertible",
        "all_atoms_connected",
        "no_radicals",
        "bond_lengths",
        "bond_angles",
        "internal_steric_clash",
        "aromatic_ring_flatness",
        "non-aromatic_ring_non-flatness",
        "double_bond_flatness",
        "internal_energy",
        "protein-ligand_maximum_distance",
        "minimum_distance_to_protein",
        "minimum_distance_to_organic_cofactors",
        "minimum_distance_to_inorganic_cofactors",
        "minimum_distance_to_waters",
        "volume_overlap_with_protein",
        "volume_overlap_with_organic_cofactors",
        "volume_overlap_with_inorganic_cofactors",
        "volume_overlap_with_waters",
    )
    identity_cols = {
        "mol_true_loaded",
        "molecular_formula",
        "molecular_bonds",
        "double_bond_stereochemistry",
        "tetrahedral_chirality",
    }
    rmsd_cols = {k for k in checks if "rmsd" in k.lower()} | {"rmsd_≤_2å"}
    energy_cols = {k for k in checks if "internal_energy" in k.lower()} | {"internal_energy"}

    required_redock_no_rmsd = list(required_stereoblind_dock_cols) + sorted(identity_cols)
    observed_non_rmsd_cols = [
        k for k, v in checks.items() if (isinstance(v, bool) or v is None) and (k not in rmsd_cols)
    ]
    dock_no_rmsd_cols = list(dict.fromkeys(required_redock_no_rmsd + observed_non_rmsd_cols))
    dock_no_rmsd_no_energy_cols = [k for k in dock_no_rmsd_cols if (k not in energy_cols)]
    stereo_blind_dock_cols = [k for k in dock_no_rmsd_cols if (k not in identity_cols)]
    dock_all_with_rmsd_cols = list(dict.fromkeys(dock_no_rmsd_cols + ["rmsd_≤_2å"]))

    pb_official_valid = bool(dock_no_rmsd_cols) and all(checks.get(k) is True for k in dock_no_rmsd_cols)
    pb_official_valid_no_energy = bool(dock_no_rmsd_no_energy_cols) and all(
        checks.get(k) is True for k in dock_no_rmsd_no_energy_cols
    )
    pb_official_stereoblind_dock = bool(stereo_blind_dock_cols) and all(
        checks.get(k) is True for k in stereo_blind_dock_cols
    )
    pb_official_dock_with_rmsd = bool(dock_all_with_rmsd_cols) and all(
        checks.get(k) is True for k in dock_all_with_rmsd_cols
    )

    return {
        "pb_official_checks": checks,
        "pb_official_valid": bool(pb_official_valid),
        "pb_official_valid_no_energy": bool(pb_official_valid_no_energy),
        "pb_official_stereoblind_dock": bool(pb_official_stereoblind_dock),
        "pb_official_dock_with_rmsd": bool(pb_official_dock_with_rmsd),
    }


def evaluate_complex_comprehensive(
    cif_path: Path,
    ref_smiles: str,
    partner_smiles: Optional[str] = None,
    is_epimer: bool = False,
    true_coords_override: Optional[np.ndarray] = None,
) -> dict:
    """
    Complete evaluation of a predicted `.cif` complex:
      - PoseBusters redock with identity checks (RMSD excluded from validity)
      - Manuscript 5-check QC (`qc5_all_valid`)
      - Zero-noise `MMFF94_hopt` (flat-ref for enantiomers; diastereomer-ref for epimers as well)
      - Multi-chiral & pyramidal sulfoxide IUPAC-2013 (`useLegacyImplementation=False`) CIP comparison
    """
    st = ssf.analyze_cif_fixed(cif_path, ref_smiles, compute_mmff=True, compute_sasa=True)
    if st.get("_ordered_coords") is None:
        return {
            "status": st.get("stereo_status", "PARSE_FAIL"),
            "pb_official_valid": False,
            "pb_official_valid_no_energy": False,
            "qc5_all_valid": False,
        }

    coords = st["_ordered_coords"]
    lig_chain = st.get("lig_chain") or "B"

    # 1. Official PoseBusters redock, excluding RMSD from the validity metric
    pb_off = run_official_posebusters_on_coords(
        cif_path=cif_path,
        ref_smiles=ref_smiles,
        ordered_coords=coords,
        lig_chain_name=lig_chain,
        true_coords_override=true_coords_override,
    )

    # 2. Modern IUPAC-2013 multi-chiral & sulfoxide stereo check + our 5-check QC
    ref_mol = Chem.MolFromSmiles(ref_smiles)
    exp_centers = Chem.FindMolChiralCenters(
        ref_mol, includeUnassigned=True, useLegacyImplementation=False
    )
    exp_cip = st.get("expected_cip") or "".join(c for _, c in exp_centers)
    obs_cip = st.get("observed_cip") or ""
    flat_ref_q = Chem.Mol(ref_mol)
    Chem.RemoveStereochemistry(flat_ref_q)

    partner_cip_aligned = None
    if partner_smiles:
        pmol = Chem.MolFromSmiles(partner_smiles)
        p_centers = Chem.FindMolChiralCenters(
            pmol, includeUnassigned=True, useLegacyImplementation=False
        )
        flat_p = Chem.Mol(pmol)
        Chem.RemoveStereochemistry(flat_p)
        pmap = {idx: ch for idx, ch in p_centers}
        pmatch = flat_p.GetSubstructMatch(flat_ref_q)
        if pmatch and len(pmatch) == flat_ref_q.GetNumHeavyAtoms():
            partner_cip_aligned = "".join(pmap.get(pmatch[idx], "?") for idx, _ in exp_centers)
        else:
            partner_cip_aligned = "".join(c for _, c in p_centers)

    n_ch = len(exp_cip)
    iupac_stereo_ok = (n_ch == 0) or (obs_cip == exp_cip)
    if iupac_stereo_ok:
        stereo_class = "PRESERVED"
        n_flipped = 0
    elif "?" in obs_cip or len(obs_cip) != n_ch:
        stereo_class = "FLATTENED_OR_UNASSIGNED"
        n_flipped = sum(1 for a, b in zip(exp_cip, obs_cip) if a != b) if len(obs_cip) == n_ch else n_ch
    elif partner_cip_aligned is not None and obs_cip == partner_cip_aligned:
        stereo_class = "LAUNDERED_TO_PARTNER"
        n_flipped = sum(1 for a, b in zip(exp_cip, obs_cip) if a != b)
    else:
        stereo_class = "INVERTED" if n_ch == 1 else "PARTIAL_OR_OTHER_FLIP"
        n_flipped = sum(1 for a, b in zip(exp_cip, obs_cip) if a != b)

    # Whole-ligand covalent bond/angle errors vs shared flat-SMILES MMFF94 reference
    gas_ref_flat = ssf.get_flat_gas_phase_reference(ref_smiles)
    fm, fcoords = gas_ref_flat["flat_mol"], gas_ref_flat["flat_coords"]
    max_bond_rel_err = None
    all_ang_errs = []
    if fcoords is not None:
        match = flat_ref_q.GetSubstructMatch(fm)
        if match and len(match) == flat_ref_q.GetNumHeavyAtoms():
            q2f = {q_i: f_i for f_i, q_i in enumerate(match)}
            bond_errs = []
            for b in flat_ref_q.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                d_obs = float(np.linalg.norm(coords[i] - coords[j]))
                d_eq = float(np.linalg.norm(fcoords[q2f[i]] - fcoords[q2f[j]]))
                if d_eq > 0.5:
                    bond_errs.append(abs(d_obs - d_eq) / d_eq)
            if bond_errs:
                max_bond_rel_err = float(max(bond_errs))
            for atom in flat_ref_q.GetAtoms():
                c = atom.GetIdx()
                nbrs = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
                for a, b_idx in combinations(nbrs, 2):
                    va, vb = coords[a] - coords[c], coords[b_idx] - coords[c]
                    ca = float(
                        np.clip(
                            np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12), -1.0, 1.0
                        )
                    )
                    fa, fb = fcoords[q2f[a]] - fcoords[q2f[c]], fcoords[q2f[b_idx]] - fcoords[q2f[c]]
                    cf = float(
                        np.clip(
                            np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12), -1.0, 1.0
                        )
                    )
                    all_ang_errs.append(abs(math.degrees(math.acos(ca)) - math.degrees(math.acos(cf))))

    all_ang_rmsd = float(np.sqrt(np.mean(np.square(all_ang_errs)))) if all_ang_errs else None
    max_ang_err = float(max(all_ang_errs)) if all_ang_errs else None

    qc5_bond_ok = max_bond_rel_err is not None and max_bond_rel_err <= 0.25
    qc5_angle_ok = max_ang_err is not None and max_ang_err <= 20.0
    qc5_no_intra = st.get("min_intra_dist") is not None and st["min_intra_dist"] >= 1.05
    qc5_no_prot = st.get("min_prot_lig_dist") is not None and st["min_prot_lig_dist"] >= 1.80
    qc5_all_valid = bool(
        qc5_bond_ok and qc5_angle_ok and qc5_no_intra and qc5_no_prot and iupac_stereo_ok
    )

    # Also compute diastereomer-keyed MMFF94_hopt when is_epimer=True
    mmff_diast_hopt = st.get("mmff_strain_hopt")
    mmff_diast_unclipped = st.get("mmff_strain_hopt_unclipped")
    if is_epimer:
        mol_3d = Chem.Mol(flat_ref_q)
        conf_3d = Chem.Conformer(flat_ref_q.GetNumHeavyAtoms())
        for i in range(flat_ref_q.GetNumHeavyAtoms()):
            x, y, z = coords[i]
            conf_3d.SetAtomPosition(i, (float(x), float(y), float(z)))
        mol_3d.RemoveAllConformers()
        mol_3d.AddConformer(conf_3d, assignId=True)
        Chem.AssignStereochemistryFrom3D(mol_3d, replaceExistingTags=True)
        d_ref = get_diast_or_flat_gas_reference(ref_smiles, is_epimer=True)
        md = ssf.compute_bound_mmff_strain(mol_3d, d_ref)
        if md.get("mmff_strain_hopt") is not None:
            mmff_diast_hopt = md["mmff_strain_hopt"]
            mmff_diast_unclipped = md["mmff_strain_hopt_unclipped"]

    has_sulfoxide = any(ref_mol.GetAtomWithIdx(idx).GetAtomicNum() == 16 for idx, _ in exp_centers)

    out = {k: v for k, v in st.items() if not k.startswith("_")}
    out.update(
        {
            "stereo_class": stereo_class,
            "iupac_stereo_ok": bool(iupac_stereo_ok),
            "has_chiral_sulfoxide": bool(has_sulfoxide),
            "n_chiral_total": int(n_ch),
            "n_chiral_flipped": int(n_flipped),
            "mmff_strain_hopt_diast": mmff_diast_hopt,
            "mmff_strain_hopt_diast_unclipped": mmff_diast_unclipped,
            "max_bond_rel_err": round(max_bond_rel_err, 4) if max_bond_rel_err is not None else None,
            "all_angle_rmsd_deg": round(all_ang_rmsd, 4) if all_ang_rmsd is not None else None,
            "max_angle_err_deg": round(max_ang_err, 4) if max_ang_err is not None else None,
            "qc5_bond_ok": bool(qc5_bond_ok),
            "qc5_angle_ok": bool(qc5_angle_ok),
            "qc5_no_intra_clash": bool(qc5_no_intra),
            "qc5_no_prot_clash": bool(qc5_no_prot),
            "qc5_stereo_ok": bool(iupac_stereo_ok),
            "qc5_all_valid": bool(qc5_all_valid),
            **pb_off,
            "pb_official_and_iupac_valid": bool(pb_off["pb_official_valid"] and iupac_stereo_ok),
            "pb_official_no_energy_and_iupac_valid": bool(
                pb_off["pb_official_valid_no_energy"] and iupac_stereo_ok
            ),
            "_prot_ca": st.get("_prot_ca"),
            "_ordered_coords": st.get("_ordered_coords"),
            "_automorphisms": st.get("_automorphisms"),
        }
    )
    return out


def main():
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cif", type=Path, help="Predicted complex in mmCIF format")
    p.add_argument("--smiles", required=True, help="Intended isomeric ligand SMILES")
    p.add_argument("--partner", help="Isomeric SMILES of the other member of the pair")
    p.add_argument(
        "--epimer", action="store_true", help="Also compute diastereomer-specific H-relaxed strain"
    )
    args = p.parse_args()
    metrics = evaluate_complex_comprehensive(args.cif, args.smiles, args.partner, args.epimer)
    public = {key: value for key, value in metrics.items() if not key.startswith("_")}
    print(json.dumps(public, indent=2, allow_nan=False, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
