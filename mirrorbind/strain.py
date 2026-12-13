"""Canonical gas references, H-relaxed MMFF94 strain and pose comparison."""

import math
from itertools import combinations
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

PT = Chem.GetPeriodicTable()

IDEAL_TET_VOL = 4.0 / (3.0 * math.sqrt(3.0))  # 0.7698003589
IDEAL_TET_ANGLE_DEG = math.degrees(math.acos(-1.0 / 3.0))  # 109.4712206 deg
IDEAL_IMPROPER_DEG = math.degrees(math.acos(math.sqrt(2.0 / 3.0)))  # 35.2643897 deg

VDW = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "SI": 2.10,
    "SE": 1.90,
    "ZN": 1.39,
    "MG": 1.73,
    "NA": 2.27,
    "K": 2.75,
    "CA": 2.31,
    "FE": 1.94,
    "MN": 1.97,
}

# Strictly keyed by canonical FLAT (non-isomeric) SMILES
_FLAT_GAS_CACHE: dict[str, dict] = {}


def canonical_flat_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return Chem.MolToSmiles(flat, isomericSmiles=False, canonical=True)


def get_flat_gas_phase_reference(smiles: str, n_confs: int = 16) -> dict:
    """
    Compute gas-phase MMFF94 minimum energy and equilibrium geometry ONCE per
    canonical FLAT (non-isomeric) SMILES. Enantiomers are strictly isoenergetic in vacuum,
    so both (R) and (S) look up the EXACT SAME cached reference object.
    """
    flat_smi = canonical_flat_smiles(smiles)
    if flat_smi in _FLAT_GAS_CACHE:
        return _FLAT_GAS_CACHE[flat_smi]

    flat_mol = Chem.MolFromSmiles(flat_smi)
    # Assign one arbitrary definite stereo configuration on the flat mol so ETKDGv3 embeds
    # a single clean tetrahedral geometry; both R and S have identical equilibrium bond
    # lengths, bond angles, unsigned triple volumes, and MMFF94 energy
    mol_h = Chem.AddHs(flat_mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=8, params=params))

    best_cid = cids[0] if cids else -1
    e_min = None
    best_single_e = None
    mmff_ok = False
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol_h)
        if props is not None and cids:
            for idx_i, cid in enumerate(cids):
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
                if ff is None:
                    continue
                ff.Minimize(maxIts=500)
                e = float(ff.CalcEnergy())
                if idx_i == 0:
                    best_single_e = e
                if e_min is None or e < e_min:
                    e_min = e
                    best_cid = cid
                    mmff_ok = True
        elif cids:
            AllChem.UFFOptimizeMolecule(mol_h, confId=best_cid, maxIters=500)
    except Exception:
        if cids:
            try:
                AllChem.UFFOptimizeMolecule(mol_h, confId=best_cid, maxIters=500)
            except Exception:
                pass

    conf = mol_h.GetConformer(best_cid) if best_cid >= 0 else None
    n_heavy = flat_mol.GetNumHeavyAtoms()
    flat_coords = np.zeros((n_heavy, 3), dtype=np.float64) if conf is not None else None
    if conf is not None:
        for i in range(n_heavy):
            p = conf.GetAtomPosition(i)
            flat_coords[i] = (p.x, p.y, p.z)

    res = {
        "flat_smiles": flat_smi,
        "flat_mol": flat_mol,
        "flat_coords": flat_coords,
        "mmff_gas_min_energy": e_min,
        "mmff_gas_single_energy": best_single_e,
        "mmff_gas_ok": mmff_ok,
    }
    _FLAT_GAS_CACHE[flat_smi] = res
    return res


def map_query_center_to_flat_ref(query_flat_mol: Chem.Mol, c_idx: int, flat_ref: dict) -> dict:
    """
    Map query molecule atom indices (around chiral center c_idx) onto the canonical flat_ref
    molecule via exact substructure isomorphism so R and S get IDENTICAL equilibrium bond
    lengths, equilibrium angles, and equilibrium volumes even if atom numbering differs
    """
    fm = flat_ref["flat_mol"]
    fcoords = flat_ref["flat_coords"]
    atom_c = query_flat_mol.GetAtomWithIdx(c_idx)
    q_nbrs = sorted([n.GetIdx() for n in atom_c.GetNeighbors() if n.GetAtomicNum() > 1])

    if fcoords is None:
        return {
            "ideal_bond_lens": {},
            "ideal_angles": {},
            "ideal_raw_vol_min": None,
            "ideal_unit_vol_min": None,
        }

    # match[flat_idx] = query_idx -> invert to q2f[query_idx] = flat_idx
    match = query_flat_mol.GetSubstructMatch(fm)
    if not match or len(match) != query_flat_mol.GetNumHeavyAtoms():
        return {
            "ideal_bond_lens": {},
            "ideal_angles": {},
            "ideal_raw_vol_min": None,
            "ideal_unit_vol_min": None,
        }
    q2f = {q_i: f_i for f_i, q_i in enumerate(match)}

    fc = fcoords[q2f[c_idx]]
    eq_lens = {}
    eq_angles = {}
    for j in q_nbrs:
        eq_lens[j] = float(np.linalg.norm(fcoords[q2f[j]] - fc))
    for i_idx in range(len(q_nbrs)):
        for j_idx in range(i_idx + 1, len(q_nbrs)):
            a, b = q_nbrs[i_idx], q_nbrs[j_idx]
            va = fcoords[q2f[a]] - fc
            vb = fcoords[q2f[b]] - fc
            cos_t = float(
                np.clip(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12), -1.0, 1.0)
            )
            eq_angles[(a, b)] = math.degrees(math.acos(cos_t))

    raw_vols = []
    unit_vols = []
    for i, j, k in combinations(q_nbrs, 3):
        v1 = fcoords[q2f[i]] - fc
        v2 = fcoords[q2f[j]] - fc
        v3 = fcoords[q2f[k]] - fc
        raw_vols.append(abs(float(np.dot(v1, np.cross(v2, v3)))))
        u1 = v1 / (np.linalg.norm(v1) + 1e-12)
        u2 = v2 / (np.linalg.norm(v2) + 1e-12)
        u3 = v3 / (np.linalg.norm(v3) + 1e-12)
        unit_vols.append(abs(float(np.dot(u1, np.cross(u2, u3)))))

    return {
        "ideal_bond_lens": eq_lens,
        "ideal_angles": eq_angles,
        "ideal_raw_vol_min": min(raw_vols) if raw_vols else None,
        "ideal_raw_vol_mean": float(np.mean(raw_vols)) if raw_vols else None,
        "ideal_unit_vol_min": min(unit_vols) if unit_vols else None,
        "ideal_unit_vol_mean": float(np.mean(unit_vols)) if unit_vols else None,
    }


def extract_cif_atoms_auto(cif_path: Path, expected_lig_heavy: int | None = None):
    """Extract protein CA, protein heavy atoms + vdW, and ligand heavy atoms from mmCIF."""
    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    chains_info = []
    for chain in model:
        prot_ca = []
        all_heavy = []
        n_res = 0
        for res in chain:
            if res.name.strip().upper() in ("HOH", "WAT"):
                continue
            n_res += 1
            for atom in res:
                elem = atom.element.name.strip()
                if elem in ("H", "D", ""):
                    continue
                pos = (atom.pos.x, atom.pos.y, atom.pos.z)
                bfac = float(atom.b_iso)
                all_heavy.append((elem, pos[0], pos[1], pos[2], bfac))
                if atom.name.strip().upper() == "CA":
                    prot_ca.append(pos)
        chains_info.append(
            {
                "name": chain.name,
                "n_res": n_res,
                "prot_ca": prot_ca,
                "all_heavy": all_heavy,
            }
        )

    lig_idx = None
    if expected_lig_heavy is not None:
        for i, c in enumerate(chains_info):
            if len(c["prot_ca"]) == 0 and len(c["all_heavy"]) == expected_lig_heavy:
                lig_idx = i
                break
    if lig_idx is None:
        for i, c in enumerate(chains_info):
            if len(c["prot_ca"]) == 0 and len(c["all_heavy"]) > 0:
                lig_idx = i
                break
    if lig_idx is None and len(chains_info) >= 2:
        lig_idx = 1

    prot_ca_all = []
    prot_heavy_all = []
    prot_vdw_all = []
    lig_heavy = []
    lig_chain_name = None
    for i, c in enumerate(chains_info):
        if i == lig_idx:
            lig_heavy = c["all_heavy"]
            lig_chain_name = c["name"]
        else:
            prot_ca_all.extend(c["prot_ca"])
            for elem, x, y, z, _ in c["all_heavy"]:
                prot_heavy_all.append((x, y, z))
                eu = elem.upper()
                anum = PT.GetAtomicNumber(eu[0] + eu[1:].lower()) if eu else 6
                prot_vdw_all.append(VDW.get(eu, PT.GetRvdw(anum)))

    return (
        np.array(prot_ca_all, dtype=np.float64) if prot_ca_all else np.zeros((0, 3)),
        np.array(prot_heavy_all, dtype=np.float64) if prot_heavy_all else np.zeros((0, 3)),
        np.array(prot_vdw_all, dtype=np.float64) if prot_vdw_all else np.zeros((0,)),
        lig_heavy,
        lig_chain_name,
    )


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = b1 / (np.linalg.norm(b1) + 1e-12)
    v = b0 - np.dot(b0, b1_norm) * b1_norm
    w = b2 - np.dot(b2, b1_norm) * b1_norm
    x = np.dot(v, w)
    y = np.dot(np.cross(b1_norm, v), w)
    return abs(math.degrees(math.atan2(y, x)))


def compute_hasel_still_sasa(target_xyz, target_vdw, occ_xyz, occ_vdw, probe_r=1.4, n_pts=92):
    """Shrake-Rupley Fibonacci-sphere SASA (A^2) on target_xyz occluded by occ_xyz."""
    if len(target_xyz) == 0:
        return 0.0
    # Deterministic Fibonacci sphere
    idx = np.arange(n_pts, dtype=np.float64)
    phi = np.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (idx / float(n_pts - 1)) * 2.0
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = phi * idx
    sphere = np.stack([np.cos(theta) * r, y, np.sin(theta) * r], axis=-1)  # (P, 3)

    total_sasa = 0.0
    occ_r = occ_vdw + probe_r
    for ti in range(len(target_xyz)):
        c = target_xyz[ti]
        rad = target_vdw[ti] + probe_r
        # Filter nearby occluders (excluding exact self atom at dist < 1e-4)
        d_occ = np.linalg.norm(occ_xyz - c[None, :], axis=-1)
        mask = (d_occ > 1e-4) & (d_occ < (rad + occ_r))
        pts = c[None, :] + rad * sphere  # (P, 3)
        if np.any(mask):
            near_xyz = occ_xyz[mask]
            near_r2 = (occ_r[mask]) ** 2
            d2 = np.sum((pts[:, None, :] - near_xyz[None, :, :]) ** 2, axis=-1)
            buried = np.any(d2 < near_r2[None, :], axis=-1)
            exposed_frac = float(np.mean(~buried))
        else:
            exposed_frac = 1.0
        total_sasa += 4.0 * math.pi * (rad**2) * exposed_frac
    return total_sasa


def compute_bound_mmff_strain(mol_3d: Chem.Mol, flat_gas_ref: dict) -> dict:
    """
    Compute MMFF94 internal conformational strain (E_bound - E_gas_min, kcal/mol)
    using the FLAT-SMILES-keyed gas reference. zero silent 0.0 fallback
    Also decomposes heavy-atom strain via both raw AddHs and H-only-relaxed MMFF94.
    """
    e_gas = flat_gas_ref.get("mmff_gas_min_energy")
    if e_gas is None:
        return {
            "mmff_status": "GAS_REF_FAILED",
            "mmff_strain_hopt": None,
            "mmff_strain_raw": None,
            "mmff_strain_hopt_unclipped": None,
            "mmff_e_bound_hopt": None,
            "mmff_e_gas_min": None,
        }
    n_heavy = mol_3d.GetNumHeavyAtoms()
    try:
        mol_h = Chem.AddHs(mol_3d, addCoords=True)
        props = AllChem.MMFFGetMoleculeProperties(mol_h)
        if props is None:
            return {
                "mmff_status": "PROPS_NONE",
                "mmff_strain_hopt": None,
                "mmff_strain_raw": None,
                "mmff_strain_hopt_unclipped": None,
                "mmff_e_bound_hopt": None,
                "mmff_e_gas_min": round(e_gas, 4),
            }
        ff_raw = AllChem.MMFFGetMoleculeForceField(mol_h, props)
        if ff_raw is None:
            return {
                "mmff_status": "FF_NONE",
                "mmff_strain_hopt": None,
                "mmff_strain_raw": None,
                "mmff_strain_hopt_unclipped": None,
                "mmff_e_bound_hopt": None,
                "mmff_e_gas_min": round(e_gas, 4),
            }
        e_raw = float(ff_raw.CalcEnergy())

        mol_h2 = Chem.Mol(mol_h)
        props2 = AllChem.MMFFGetMoleculeProperties(mol_h2)
        ff_hopt = AllChem.MMFFGetMoleculeForceField(mol_h2, props2)
        for i in range(n_heavy):
            ff_hopt.AddFixedPoint(i)
        ff_hopt.Minimize(maxIts=300)
        e_hopt = float(ff_hopt.CalcEnergy())

        diff_hopt = e_hopt - e_gas
        diff_raw = e_raw - e_gas
        return {
            "mmff_status": "OK",
            "mmff_strain_hopt": round(float(np.clip(diff_hopt, -50.0, 500.0)), 4),
            "mmff_strain_raw": round(float(np.clip(diff_raw, -50.0, 500.0)), 4),
            "mmff_strain_hopt_unclipped": round(float(diff_hopt), 4),
            "mmff_e_bound_hopt": round(e_hopt, 4),
            "mmff_e_gas_min": round(e_gas, 4),
        }
    except Exception as exc:
        return {
            "mmff_status": f"ERR:{type(exc).__name__}",
            "mmff_strain_hopt": None,
            "mmff_strain_raw": None,
            "mmff_strain_hopt_unclipped": None,
            "mmff_e_bound_hopt": None,
            "mmff_e_gas_min": round(e_gas, 4),
        }


def analyze_cif_fixed(
    cif_path: Path, ref_smiles: str, compute_mmff: bool = True, compute_sasa: bool = True
) -> dict:
    """
    Complete fixed stereochemical, ChiralStrain tetrahedral geometry (proper 3-nbr & 4-nbr),
    flat-SMILES-referenced MMFF94 strain, steric clashes, and chiral-center burial SASA.
    """
    ref_mol = Chem.MolFromSmiles(ref_smiles)
    if ref_mol is None:
        return {"stereo_status": "BAD_REF_SMILES"}

    expected_centers = Chem.FindMolChiralCenters(
        ref_mol, includeUnassigned=True, useLegacyImplementation=False
    )
    expected_cip = "".join(c for _, c in expected_centers)
    c_idx = expected_centers[0][0] if expected_centers else None
    n_ref = ref_mol.GetNumHeavyAtoms()

    prot_ca, prot_heavy, prot_vdw, lig_heavy, lig_chain = extract_cif_atoms_auto(
        cif_path, expected_lig_heavy=n_ref
    )
    if len(lig_heavy) != n_ref:
        return {
            "stereo_status": f"ATOM_COUNT_MISMATCH({len(lig_heavy)}!={n_ref})",
            "expected_cip": expected_cip,
            "observed_cip": None,
            "lig_chain": lig_chain,
        }

    rw = Chem.RWMol()
    coords = np.zeros((n_ref, 3), dtype=np.float64)
    radii = []
    bfacs = []
    for i, (elem, x, y, z, bfac) in enumerate(lig_heavy):
        eu = elem.upper()
        anum = PT.GetAtomicNumber(eu[0] + eu[1:].lower()) if eu else 6
        rw.AddAtom(Chem.Atom(anum))
        coords[i] = (x, y, z)
        radii.append(PT.GetRcovalent(anum))
        bfacs.append(bfac)

    lig_plddt = float(np.mean(bfacs)) if bfacs else None
    if lig_plddt is not None and lig_plddt > 1.5:
        lig_plddt = lig_plddt / 100.0

    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    n_ref_bonds = ref_mol.GetNumBonds()

    flat_ref = Chem.Mol(ref_mol)
    Chem.RemoveStereochemistry(flat_ref)

    skel_ref = Chem.RWMol()
    for a in flat_ref.GetAtoms():
        skel_ref.AddAtom(Chem.Atom(a.GetAtomicNum()))
    for b in flat_ref.GetBonds():
        skel_ref.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    skel_ref_mol = skel_ref.GetMol()

    match = None
    for tol in (0.45, 0.55, 0.38, 0.65, 0.32):
        rw_try = Chem.RWMol(rw)
        for i in range(n_ref):
            for j in range(i + 1, n_ref):
                if 0.4 < dmat[i, j] < radii[i] + radii[j] + tol:
                    rw_try.AddBond(i, j, Chem.BondType.SINGLE)
        cif_skel = rw_try.GetMol()
        if cif_skel.GetNumBonds() == n_ref_bonds:
            m = cif_skel.GetSubstructMatch(skel_ref_mol)
            if m and len(m) == n_ref:
                match = m
                break

    if match is None:
        pairs = sorted(
            (dmat[i, j] - (radii[i] + radii[j]), i, j) for i in range(n_ref) for j in range(i + 1, n_ref)
        )
        rw_try = Chem.RWMol(rw)
        for _, i, j in pairs[:n_ref_bonds]:
            rw_try.AddBond(i, j, Chem.BondType.SINGLE)
        m = rw_try.GetMol().GetSubstructMatch(skel_ref_mol)
        if m and len(m) == n_ref:
            match = m

    if match is None:
        ref_elems = [a.GetAtomicNum() for a in flat_ref.GetAtoms()]
        cif_elems = [PT.GetAtomicNumber(e[0].upper() + e[1:].lower()) for e, _, _, _, _ in lig_heavy]
        if ref_elems == cif_elems:
            match = tuple(range(n_ref))
        else:
            return {
                "stereo_status": "GRAPH_MATCH_FAIL",
                "expected_cip": expected_cip,
                "observed_cip": None,
                "lig_chain": lig_chain,
            }

    mol_3d = Chem.Mol(flat_ref)
    conf = Chem.Conformer(n_ref)
    ordered_coords = np.zeros((n_ref, 3), dtype=np.float64)
    ordered_vdw = np.zeros(n_ref, dtype=np.float64)
    for ref_idx, cif_idx in enumerate(match):
        x, y, z = coords[cif_idx]
        conf.SetAtomPosition(ref_idx, (float(x), float(y), float(z)))
        ordered_coords[ref_idx] = (x, y, z)
        anum = flat_ref.GetAtomWithIdx(ref_idx).GetAtomicNum()
        ordered_vdw[ref_idx] = VDW.get(PT.GetElementSymbol(anum).upper(), PT.GetRvdw(anum))
    mol_3d.RemoveAllConformers()
    mol_3d.AddConformer(conf, assignId=True)

    Chem.AssignStereochemistryFrom3D(mol_3d, replaceExistingTags=True)
    obs_centers = Chem.FindMolChiralCenters(
        mol_3d, includeUnassigned=True, useLegacyImplementation=False
    )
    obs_cip = "".join(c for _, c in obs_centers)

    if obs_cip == expected_cip:
        status = "PRESERVED"
    elif obs_cip in ("R", "S") and expected_cip in ("R", "S") and obs_cip != expected_cip:
        status = "INVERTED"
    elif "?" in obs_cip or obs_cip == "":
        status = "FLATTENED_OR_UNASSIGNED"
    else:
        status = f"OTHER({obs_cip})"

    # Flat-SMILES gas reference (strictly identical for R and S enantiomers)
    flat_gas_ref = get_flat_gas_phase_reference(ref_smiles)

    geom_dict = {
        "n_heavy_nbrs": None,
        "tet_vol_norm_mean": None,
        "tet_vol_norm_min": None,
        "tet_vol_raw_mean": None,
        "tet_vol_raw_min": None,
        "tet_flattening_mean": None,
        "tet_flattening_min": None,
        "tet_vol_min_vs_gas_drop": None,
        "improper_deg_3nbr": None,
        "improper_flattening_3nbr": None,
        "bond_angle_rmsd_deg": None,
        "bond_angle_max_dev_deg": None,
        "bond_angle_rmsd_vs_gas_deg": None,
        "tet_bond_rmsd_A": None,
    }
    local_idxs = []
    if c_idx is not None:
        atom = flat_ref.GetAtomWithIdx(c_idx)
        nbrs = sorted([n.GetIdx() for n in atom.GetNeighbors()])
        local_idxs = [c_idx] + nbrs
        vecs = [ordered_coords[ni] - ordered_coords[c_idx] for ni in nbrs]
        u = [v / (np.linalg.norm(v) + 1e-12) for v in vecs]

        unit_vols = []
        raw_vols = []
        for i, j, k in combinations(range(len(nbrs)), 3):
            unit_vols.append(abs(float(np.dot(u[i], np.cross(u[j], u[k])))))
            raw_vols.append(abs(float(np.dot(vecs[i], np.cross(vecs[j], vecs[k])))))

        tv_mean = float(np.mean(unit_vols)) if unit_vols else None
        tv_min = float(np.min(unit_vols)) if unit_vols else None
        rv_mean = float(np.mean(raw_vols)) if raw_vols else None
        rv_min = float(np.min(raw_vols)) if raw_vols else None

        # Proper 3-nbr improper ONLY when n_heavy_nbrs == 3 (avoid quaternary non-monotonic bug)
        imp_3nbr = None
        imp_flat_3nbr = None
        if len(nbrs) == 3:
            d1 = dihedral_deg(
                ordered_coords[nbrs[0]],
                ordered_coords[nbrs[1]],
                ordered_coords[nbrs[2]],
                ordered_coords[c_idx],
            )
            d2 = dihedral_deg(
                ordered_coords[nbrs[1]],
                ordered_coords[nbrs[2]],
                ordered_coords[nbrs[0]],
                ordered_coords[c_idx],
            )
            d3 = dihedral_deg(
                ordered_coords[nbrs[2]],
                ordered_coords[nbrs[0]],
                ordered_coords[nbrs[1]],
                ordered_coords[c_idx],
            )
            imp_3nbr = (d1 + d2 + d3) / 3.0
            imp_flat_3nbr = max(0.0, IDEAL_IMPROPER_DEG - imp_3nbr)

        # All C(n_nbrs, 2) angles: 3 angles for CH centers, all 6 angles for quaternary centers
        angs = []
        for i, j in combinations(range(len(u)), 2):
            cos_a = float(np.clip(np.dot(u[i], u[j]), -1.0, 1.0))
            angs.append(math.degrees(math.acos(cos_a)))
        ang_rmsd = (
            float(np.sqrt(np.mean([(a - IDEAL_TET_ANGLE_DEG) ** 2 for a in angs]))) if angs else None
        )
        ang_max_dev = float(np.max([abs(a - IDEAL_TET_ANGLE_DEG) for a in angs])) if angs else None

        # Flat-SMILES equilibrium angles & bond lengths (zero R/S reference noise)
        mapped_eq = map_query_center_to_flat_ref(flat_ref, c_idx, flat_gas_ref)
        ang_vs_gas = []
        for (a, b), eq_ang in mapped_eq["ideal_angles"].items():
            va = ordered_coords[a] - ordered_coords[c_idx]
            vb = ordered_coords[b] - ordered_coords[c_idx]
            cos_t = float(
                np.clip(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12), -1.0, 1.0)
            )
            ang_vs_gas.append(math.degrees(math.acos(cos_t)) - eq_ang)
        ang_rmsd_gas = float(np.sqrt(np.mean(np.square(ang_vs_gas)))) if ang_vs_gas else None

        len_diffs = [
            float(np.linalg.norm(ordered_coords[j] - ordered_coords[c_idx])) - eq_l
            for j, eq_l in mapped_eq["ideal_bond_lens"].items()
        ]
        bond_len_rmsd = float(np.sqrt(np.mean(np.square(len_diffs)))) if len_diffs else None

        eq_tv_min = mapped_eq["ideal_unit_vol_min"]
        tv_min_drop = (eq_tv_min - tv_min) if (eq_tv_min is not None and tv_min is not None) else None

        geom_dict = {
            "n_heavy_nbrs": len(nbrs),
            "tet_vol_norm_mean": round(tv_mean, 5) if tv_mean is not None else None,
            "tet_vol_norm_min": round(tv_min, 5) if tv_min is not None else None,
            "tet_vol_raw_mean": round(rv_mean, 5) if rv_mean is not None else None,
            "tet_vol_raw_min": round(rv_min, 5) if rv_min is not None else None,
            "tet_flattening_mean": round(max(0.0, IDEAL_TET_VOL - tv_mean), 5)
            if tv_mean is not None
            else None,
            "tet_flattening_min": round(max(0.0, IDEAL_TET_VOL - tv_min), 5)
            if tv_min is not None
            else None,
            "tet_vol_min_vs_gas_drop": round(tv_min_drop, 5) if tv_min_drop is not None else None,
            "improper_deg_3nbr": round(imp_3nbr, 4) if imp_3nbr is not None else None,
            "improper_flattening_3nbr": round(imp_flat_3nbr, 4) if imp_flat_3nbr is not None else None,
            "bond_angle_rmsd_deg": round(ang_rmsd, 4) if ang_rmsd is not None else None,
            "bond_angle_max_dev_deg": round(ang_max_dev, 4) if ang_max_dev is not None else None,
            "bond_angle_rmsd_vs_gas_deg": round(ang_rmsd_gas, 4) if ang_rmsd_gas is not None else None,
            "tet_bond_rmsd_A": round(bond_len_rmsd, 5) if bond_len_rmsd is not None else None,
        }

    mmff_dict = (
        compute_bound_mmff_strain(mol_3d, flat_gas_ref)
        if compute_mmff
        else {
            "mmff_status": "SKIPPED",
            "mmff_strain_hopt": None,
            "mmff_strain_raw": None,
            "mmff_strain_hopt_unclipped": None,
            "mmff_e_bound_hopt": None,
            "mmff_e_gas_min": None,
        }
    )

    np.fill_diagonal(dmat, 999.0)
    min_intra_dist = float(dmat.min())

    clash_dict = {
        "min_prot_lig_dist": None,
        "local_min_prot_lig_dist": None,
        "clashes_22": None,
        "clashes_24": None,
        "clashes_25": None,
        "clashes_26": None,
        "clashes_28": None,
        "local_clashes_26": None,
        "vdw_clash_energy": None,
        "local_vdw_clash_energy": None,
        "contacts_40": None,
        "chiral_1hop_sasa_free": None,
        "chiral_1hop_sasa_bound": None,
        "chiral_1hop_buried_frac": None,
        "lig_sasa_free": None,
        "lig_sasa_bound": None,
        "lig_buried_frac": None,
    }
    if len(prot_heavy) > 0 and len(ordered_coords) > 0:
        dists = np.linalg.norm(ordered_coords[:, None, :] - prot_heavy[None, :, :], axis=-1)
        vdw_sum = ordered_vdw[:, None] + prot_vdw[None, :]
        overlap = np.maximum(0.0, (vdw_sum - 0.6) - dists)
        clash_energy = float(np.sum(overlap**2))
        loc_min = float(dists[local_idxs, :].min()) if local_idxs else None
        loc_c26 = int((dists[local_idxs, :] < 2.6).sum()) if local_idxs else None
        loc_vdw = float(np.sum(overlap[local_idxs, :] ** 2)) if local_idxs else None
        clash_dict.update(
            {
                "min_prot_lig_dist": round(float(dists.min()), 4),
                "local_min_prot_lig_dist": round(loc_min, 4) if loc_min is not None else None,
                "clashes_22": int((dists < 2.2).sum()),
                "clashes_24": int((dists < 2.4).sum()),
                "clashes_25": int((dists < 2.5).sum()),
                "clashes_26": int((dists < 2.6).sum()),
                "clashes_28": int((dists < 2.8).sum()),
                "local_clashes_26": loc_c26,
                "vdw_clash_energy": round(clash_energy, 4),
                "local_vdw_clash_energy": round(loc_vdw, 4) if loc_vdw is not None else None,
                "contacts_40": int((dists < 4.0).sum()),
            }
        )
        if compute_sasa:
            occ_xyz = np.vstack([ordered_coords, prot_heavy])
            occ_vdw = np.concatenate([ordered_vdw, prot_vdw])
            lig_free = compute_hasel_still_sasa(ordered_coords, ordered_vdw, ordered_coords, ordered_vdw)
            lig_bound = compute_hasel_still_sasa(ordered_coords, ordered_vdw, occ_xyz, occ_vdw)
            clash_dict["lig_sasa_free"] = round(lig_free, 3)
            clash_dict["lig_sasa_bound"] = round(lig_bound, 3)
            clash_dict["lig_buried_frac"] = round(1.0 - lig_bound / max(lig_free, 1e-3), 4)
            if local_idxs:
                idx_arr = np.array(local_idxs, dtype=int)
                c_free = compute_hasel_still_sasa(
                    ordered_coords[idx_arr], ordered_vdw[idx_arr], ordered_coords, ordered_vdw
                )
                c_bound = compute_hasel_still_sasa(
                    ordered_coords[idx_arr], ordered_vdw[idx_arr], occ_xyz, occ_vdw
                )
                clash_dict["chiral_1hop_sasa_free"] = round(c_free, 3)
                clash_dict["chiral_1hop_sasa_bound"] = round(c_bound, 3)
                clash_dict["chiral_1hop_buried_frac"] = round(1.0 - c_bound / max(c_free, 1e-3), 4)

    automorphisms = flat_ref.GetSubstructMatches(flat_ref, uniquify=False, maxMatches=256)
    if not automorphisms:
        automorphisms = [tuple(range(n_ref))]

    return {
        "stereo_status": status,
        "expected_cip": expected_cip,
        "observed_cip": obs_cip,
        "min_intra_dist": round(min_intra_dist, 4),
        "lig_plddt_cif": round(lig_plddt, 4) if lig_plddt is not None else None,
        "lig_chain": lig_chain,
        **geom_dict,
        **mmff_dict,
        **clash_dict,
        "_prot_ca": prot_ca,
        "_ordered_coords": ordered_coords,
        "_automorphisms": automorphisms,
        "_local_idxs": local_idxs,
    }


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    t = cQ - cP @ R
    return R, t


def symmetry_rmsd(coords_a: np.ndarray, coords_b: np.ndarray, automorphisms: list) -> float:
    best = float("inf")
    for perm in automorphisms:
        diff = coords_a[list(perm)] - coords_b
        r = float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))))
        if r < best:
            best = r
    return best


def aligned_ligand_rmsd(res_a: dict, res_b: dict, pocket_cutoff: float = 10.0) -> dict:
    pa, pb = res_a.get("_prot_ca"), res_b.get("_prot_ca")
    la, lb = res_a.get("_ordered_coords"), res_b.get("_ordered_coords")
    autos = res_a.get("_automorphisms") or [tuple(range(len(la)))]
    if pa is None or pb is None or la is None or lb is None:
        return {"pose_rmsd_full": None, "pose_rmsd_pkt": None}
    if len(pa) != len(pb) or len(pa) < 20 or len(la) != len(lb):
        return {"pose_rmsd_full": None, "pose_rmsd_pkt": None}

    R_f, t_f = kabsch_align(pb, pa)
    rmsd_full = symmetry_rmsd(lb @ R_f + t_f, la, autos)

    d_ca = np.linalg.norm(pa[:, None, :] - la[None, :, :], axis=-1).min(axis=-1)
    pkt_mask = d_ca < pocket_cutoff
    if pkt_mask.sum() < 12:
        pkt_mask = np.argsort(d_ca)[: min(20, len(pa))]
    R_p, t_p = kabsch_align(pb[pkt_mask], pa[pkt_mask])
    rmsd_pkt = symmetry_rmsd(lb @ R_p + t_p, la, autos)

    return {
        "pose_rmsd_full": round(rmsd_full, 4),
        "pose_rmsd_pkt": round(rmsd_pkt, 4),
    }
