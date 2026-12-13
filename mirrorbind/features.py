"""Build stereocenter and pocket features from a co-fold and its affinity embeddings."""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

PT = Chem.GetPeriodicTable()

RT_LN10 = 1.987204258e-3 * 298.15 * math.log(10.0)
MMFF_CLIP_MIN = -50.0
MMFF_CLIP_MAX = 500.0

VDW = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "CL": 1.75,
    "Br": 1.85,
    "BR": 1.85,
    "I": 1.98,
    "B": 1.92,
    "Si": 2.10,
    "SE": 1.90,
}
EN = {
    "H": 2.20,
    "C": 2.55,
    "N": 3.04,
    "O": 3.44,
    "F": 3.98,
    "P": 2.19,
    "S": 2.58,
    "Cl": 3.16,
    "Br": 2.96,
    "I": 2.66,
    "B": 2.04,
}

PROT_DONORS = {
    ("*", "N"),
    ("SER", "OG"),
    ("THR", "OG1"),
    ("TYR", "OH"),
    ("ASN", "ND2"),
    ("GLN", "NE2"),
    ("LYS", "NZ"),
    ("ARG", "NE"),
    ("ARG", "NH1"),
    ("ARG", "NH2"),
    ("HIS", "ND1"),
    ("HIS", "NE2"),
    ("TRP", "NE1"),
    ("CYS", "SG"),
}
PROT_ACCEPTORS = {
    ("*", "O"),
    ("*", "OXT"),
    ("SER", "OG"),
    ("THR", "OG1"),
    ("TYR", "OH"),
    ("ASP", "OD1"),
    ("ASP", "OD2"),
    ("GLU", "OE1"),
    ("GLU", "OE2"),
    ("ASN", "OD1"),
    ("GLN", "OE1"),
    ("HIS", "ND1"),
    ("HIS", "NE2"),
    ("MET", "SD"),
    ("CYS", "SG"),
}
PROT_POS = {
    ("ARG", "NH1"),
    ("ARG", "NH2"),
    ("ARG", "NE"),
    ("ARG", "CZ"),
    ("LYS", "NZ"),
    ("HIS", "ND1"),
    ("HIS", "NE2"),
}
PROT_NEG = {("ASP", "OD1"), ("ASP", "OD2"), ("ASP", "CG"), ("GLU", "OE1"), ("GLU", "OE2"), ("GLU", "CD")}
AROM_RES_ATOMS = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
}
STANDARD_AA = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}

GAS_REF_CACHE: dict[str, dict] = {}


def parse_cif_complex(cif_path: Path, lig_chain: str = "B"):
    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    prot_atoms = []
    rep_cb_coords = []
    lig_heavy = []
    n_prot_res = 0

    for ch in model:
        is_lig = (
            (ch.name == lig_chain)
            if lig_chain is not None
            else (len(ch) > 0 and ch[0].name.strip().upper() not in STANDARD_AA)
        )
        if is_lig:
            for res in ch:
                for a in res:
                    elem = a.element.name.strip()
                    if elem in ("H", "D", ""):
                        continue
                    lig_heavy.append((elem, a.pos.x, a.pos.y, a.pos.z))
        else:
            for res in ch:
                rname = res.name.strip().upper()
                if rname not in STANDARD_AA:
                    continue
                n_prot_res += 1
                res_map = {}
                elem_map = {}
                for a in res:
                    elem = a.element.name.strip().upper()
                    if elem in ("H", "D", ""):
                        continue
                    an = a.name.strip().upper()
                    res_map[an] = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float64)
                    elem_map[an] = elem
                ca = res_map.get("CA")
                cb = res_map.get("CB")
                n_pt = res_map.get("N")
                c_pt = res_map.get("C")
                rep = cb if cb is not None else ca
                if rep is not None:
                    rep_cb_coords.append(rep)
                has_bb = ca is not None and n_pt is not None and c_pt is not None
                bb_ncac = (
                    np.stack([n_pt, ca, c_pt], axis=0) if has_bb else np.zeros((3, 3), dtype=np.float64)
                )

                for aname, xyz in res_map.items():
                    elem = elem_map.get(aname, "C")
                    is_bb = aname in ("N", "CA", "C", "O", "OXT")
                    is_donor = (
                        ("*", aname) in PROT_DONORS and not (rname == "PRO" and aname == "N")
                    ) or ((rname, aname) in PROT_DONORS)
                    is_acc = (("*", aname) in PROT_ACCEPTORS) or ((rname, aname) in PROT_ACCEPTORS)
                    is_pos = (rname, aname) in PROT_POS
                    is_neg = (rname, aname) in PROT_NEG
                    is_arom = rname in AROM_RES_ATOMS and aname in AROM_RES_ATOMS[rname]
                    is_hydro = (
                        elem == "C" and aname not in ("C", "CA") and not is_pos and not is_neg
                    ) or (rname == "MET" and elem == "S")
                    prot_atoms.append(
                        {
                            "xyz": xyz,
                            "vdw": VDW.get(elem, 1.70),
                            "bb_ncac": bb_ncac,
                            "has_bb": float(has_bb),
                            "feats": np.array(
                                [
                                    VDW.get(elem, 1.70) / 2.0,
                                    float(is_bb),
                                    float(is_donor),
                                    float(is_acc),
                                    float(is_pos),
                                    float(is_neg),
                                    float(is_arom),
                                    float(is_hydro),
                                    float(elem in ("N", "O")),
                                    float(elem in ("S", "P")),
                                ],
                                dtype=np.float32,
                            ),
                        }
                    )
    rep_cb_arr = (
        np.array(rep_cb_coords, dtype=np.float64)
        if rep_cb_coords
        else np.zeros((1, 3), dtype=np.float64)
    )
    return prot_atoms, rep_cb_arr, lig_heavy, n_prot_res


def get_canonical_flat_and_diast_smiles(smiles: str) -> tuple[str, str]:
    """
    Strictly atom-order-invariant canonical keys:
      1. `flat_smi`: canonical non-isomeric SMILES (identical for all stereoisomers of the same 2D graph).
      2. `diast_key`: min(canon_iso(L), canon_iso(mirror(L)))
         - IDENTICAL (0.000000 diff) for any enantiomer pair (L, mirror(L))
         - DISTINCT for diastereomeric epimers (e.g. (R,R) vs (R,S)) so each diastereomer
           gets its true intrinsic gas-phase conformer energy minimum
         - independent of input SMILES atom ordering or CW/CCW tags
    """
    mol_raw = Chem.MolFromSmiles(smiles)
    mol_flat = Chem.Mol(mol_raw)
    Chem.RemoveStereochemistry(mol_flat)
    flat_smi = Chem.MolToSmiles(mol_flat, isomericSmiles=False, canonical=True)

    # Use exact 3D spatial reflection (x, y, z) -> (-x, -y, -z) + AssignStereochemistryFrom3D so
    # pseudoasymmetric (r/s) and 1,4-cyclohexane cis/trans centers map to their TRUE enantiomer
    can_iso = Chem.MolToSmiles(mol_raw, isomericSmiles=True, canonical=True)
    mol_can = Chem.MolFromSmiles(can_iso)
    centers = Chem.FindMolChiralCenters(mol_can, includeUnassigned=False, useLegacyImplementation=False)
    if not centers:
        return flat_smi, can_iso

    mir_iso = None
    try:
        m3 = Chem.AddHs(mol_can)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(m3, params) == 0:
            conf = m3.GetConformer()
            for ai in range(m3.GetNumAtoms()):
                pos = conf.GetAtomPosition(ai)
                conf.SetAtomPosition(ai, (-pos.x, -pos.y, -pos.z))
            Chem.AssignStereochemistryFrom3D(m3, replaceExistingTags=True)
            mir_iso = Chem.MolToSmiles(Chem.RemoveHs(m3), isomericSmiles=True, canonical=True)
    except Exception:
        mir_iso = None

    if mir_iso is None:
        mol_mir = Chem.Mol(mol_can)
        for idx, _ in centers:
            atom = mol_mir.GetAtomWithIdx(idx)
            tag = atom.GetChiralTag()
            if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
                atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
            elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
        mir_iso = Chem.MolToSmiles(mol_mir, isomericSmiles=True, canonical=True)
    diast_key = min(can_iso, mir_iso)
    return flat_smi, diast_key


def map_ligand_canonical(ref_smiles: str, lig_heavy: list):
    """
    Map CIF heavy atoms onto the CANONICAL FLAT topology (`flat_smi`) so that heavy-atom ordering,
    `AddHs`, and H-only MMFF94 minimization are invariant to input SMILES atom order AND CW/CCW flips
    """
    ref_mol_in = Chem.MolFromSmiles(ref_smiles)
    flat_smi, diast_key = get_canonical_flat_and_diast_smiles(ref_smiles)
    can_iso = Chem.MolToSmiles(ref_mol_in, isomericSmiles=True, canonical=True)
    ref_mol_can = Chem.MolFromSmiles(can_iso)
    flat_mol_can = Chem.MolFromSmiles(flat_smi)

    # Map chiral center indices from canonical isomeric mol onto canonical flat mol
    iso_centers = Chem.FindMolChiralCenters(
        ref_mol_can, includeUnassigned=True, useLegacyImplementation=False
    )
    iso_chiral_set = {idx for idx, c in iso_centers if c in ("R", "S")}
    exp_cip = "".join(c for _, c in iso_centers)

    flat_from_iso = Chem.Mol(ref_mol_can)
    Chem.RemoveStereochemistry(flat_from_iso)
    m_iso_to_flat = flat_from_iso.GetSubstructMatch(flat_mol_can)
    if m_iso_to_flat and len(m_iso_to_flat) == flat_mol_can.GetNumHeavyAtoms():
        chiral_idxs = sorted(
            flat_i for flat_i, iso_i in enumerate(m_iso_to_flat) if iso_i in iso_chiral_set
        )
    else:
        pot = Chem.FindMolChiralCenters(
            flat_mol_can, includeUnassigned=True, useLegacyImplementation=False
        )
        chiral_idxs = sorted(idx for idx, _ in pot)

    n_ref = flat_mol_can.GetNumHeavyAtoms()
    assert len(lig_heavy) == n_ref, f"Atom count mismatch: {len(lig_heavy)} vs {n_ref}"

    coords = np.array([[x, y, z] for _, x, y, z in lig_heavy], dtype=np.float64)
    radii = [PT.GetRcovalent(PT.GetAtomicNumber(e)) for e, _, _, _ in lig_heavy]
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    skel_ref = Chem.RWMol()
    for a in flat_mol_can.GetAtoms():
        skel_ref.AddAtom(Chem.Atom(a.GetAtomicNum()))
    for b in flat_mol_can.GetBonds():
        skel_ref.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    skel_ref_mol = skel_ref.GetMol()

    rw = Chem.RWMol()
    for e, _, _, _ in lig_heavy:
        rw.AddAtom(Chem.Atom(PT.GetAtomicNumber(e)))

    n_ref_bonds = flat_mol_can.GetNumBonds()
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
        match = tuple(range(n_ref))

    mol_3d = Chem.Mol(flat_mol_can)
    conf = Chem.Conformer(n_ref)
    ordered = np.zeros((n_ref, 3), dtype=np.float64)
    for ref_idx, cif_idx in enumerate(match):
        x, y, z = coords[cif_idx]
        conf.SetAtomPosition(ref_idx, (float(x), float(y), float(z)))
        ordered[ref_idx] = (x, y, z)
    mol_3d.RemoveAllConformers()
    mol_3d.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol_3d, replaceExistingTags=True)
    obs_centers = Chem.FindMolChiralCenters(
        mol_3d, includeUnassigned=True, useLegacyImplementation=False
    )
    obs_cip = "".join(c for _, c in obs_centers)

    # Also verify stereo preservation in canonical isomeric atom order
    mol_3d_iso = Chem.Mol(ref_mol_can)
    Chem.RemoveStereochemistry(mol_3d_iso)
    # Use canonical SMILES equality for exact stereo preservation check
    obs_can_iso = Chem.MolToSmiles(mol_3d, isomericSmiles=True, canonical=True)
    if len(iso_chiral_set) == 0:
        status = "ACHIRAL"
    elif obs_can_iso == can_iso:
        status = "PRESERVED"
    else:
        obs_defined = [c for _, c in obs_centers if c in ("R", "S")]
        if len(obs_defined) == len(iso_chiral_set):
            status = "INVERTED"
        else:
            status = "FLATTENED"

    mol_h_raw = Chem.AddHs(mol_3d, addCoords=True)
    return mol_3d, mol_h_raw, ordered, match, chiral_idxs, flat_smi, diast_key, exp_cip, obs_cip, status


def compute_hasel_still_sasa(query_xyz, query_vdw, occ_xyz, occ_vdw, probe=1.4):
    total_sasa = 0.0
    p_scale = 0.8875
    for i in range(len(query_xyz)):
        r_i = float(query_vdw[i]) + probe
        s_i = 4.0 * math.pi * (r_i**2)
        d_occ = np.linalg.norm(occ_xyz - query_xyz[i][None, :], axis=-1)
        r_j = occ_vdw + probe
        mask = (d_occ > 1e-4) & (d_occ < (r_i + r_j))
        if not np.any(mask):
            total_sasa += s_i
            continue
        dm = d_occ[mask]
        rj = r_j[mask]
        b_ij = math.pi * r_i * (r_i + rj - dm) * (1.0 + (rj - r_i) / np.maximum(dm, 1e-4))
        frac_occ = np.clip(p_scale * b_ij / s_i, 0.0, 0.95)
        total_sasa += s_i * float(np.prod(1.0 - frac_occ))
    return total_sasa


def compute_branch_order(mol_h: Chem.Mol, c_idx: int):
    hops = {c_idx: 0}
    q = deque([c_idx])
    while q:
        u = q.popleft()
        for nb in mol_h.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if v not in hops:
                hops[v] = hops[u] + 1
                q.append(v)

    flat_h = Chem.Mol(mol_h)
    Chem.RemoveStereochemistry(flat_h)
    canon_ranks = list(Chem.CanonicalRankAtoms(flat_h, breakTies=False))
    atom_c = mol_h.GetAtomWithIdx(c_idx)
    branches = []
    for nb_atom in atom_c.GetNeighbors():
        nb_idx = nb_atom.GetIdx()
        c_rank = int(canon_ranks[nb_idx])
        if nb_atom.GetAtomicNum() == 1:
            branches.append(
                {
                    "nbr_idx": nb_idx,
                    "is_h": True,
                    "branch_mw": 1.008,
                    "branch_n_heavy": 0,
                    "branch_polar": 0.0,
                    "branch_arom": 0,
                    "nbr_en": EN["H"],
                    "canon_rank": c_rank,
                }
            )
        else:
            visited = {c_idx, nb_idx}
            sq = deque([(nb_idx, 1)])
            sub_h = [nb_idx]
            while sq:
                u, d = sq.popleft()
                if d >= 3:
                    continue
                for wa in mol_h.GetAtomWithIdx(u).GetNeighbors():
                    w = wa.GetIdx()
                    if w not in visited and wa.GetAtomicNum() > 1:
                        visited.add(w)
                        sub_h.append(w)
                        sq.append((w, d + 1))
            mw = sum(mol_h.GetAtomWithIdx(i).GetMass() for i in sub_h)
            polar = sum(
                1.0 for i in sub_h if mol_h.GetAtomWithIdx(i).GetAtomicNum() in (7, 8, 9, 15, 16, 17)
            )
            arom = sum(1 for i in sub_h if mol_h.GetAtomWithIdx(i).GetIsAromatic())
            branches.append(
                {
                    "nbr_idx": nb_idx,
                    "is_h": False,
                    "branch_mw": float(mw),
                    "branch_n_heavy": len(sub_h),
                    "branch_polar": float(polar),
                    "branch_arom": int(arom),
                    "nbr_en": EN.get(nb_atom.GetSymbol(), 2.55),
                    "canon_rank": c_rank,
                }
            )
    branches.sort(
        key=lambda b: (b["branch_mw"], b["branch_n_heavy"], b["branch_polar"], b["canon_rank"]),
        reverse=True,
    )
    return hops, branches


def _extract_center_eq_geom(mol_h: Chem.Mol, conf_id: int, c_idx: int) -> dict:
    ideal_raw_vol = 2.55
    ideal_unit_vol = 0.77
    eq_lens = [1.53, 1.53, 1.53]
    eq_angs = [109.5, 109.5, 109.5]
    _, branches = compute_branch_order(mol_h, c_idx)
    heavy_nbrs = [b["nbr_idx"] for b in branches if not b["is_h"]]
    if len(heavy_nbrs) >= 3:
        conf = mol_h.GetConformer(conf_id)

        def pos(i):
            p = conf.GetAtomPosition(i)
            return np.array([p.x, p.y, p.z], dtype=np.float64)

        pc = pos(c_idx)
        vecs = [pos(j) - pc for j in heavy_nbrs[:3]]
        ideal_raw_vol = abs(float(np.dot(vecs[0], np.cross(vecs[1], vecs[2]))))
        uvecs = [v / (np.linalg.norm(v) + 1e-12) for v in vecs]
        ideal_unit_vol = abs(float(np.dot(uvecs[0], np.cross(uvecs[1], uvecs[2]))))
        eq_lens = sorted(float(np.linalg.norm(v)) for v in vecs)
        eq_angs = sorted(
            float(np.degrees(np.arccos(np.clip(np.dot(uvecs[a], uvecs[b]), -1.0, 1.0))))
            for a, b in ((0, 1), (0, 2), (1, 2))
        )
    return {
        "ideal_raw_vol": float(ideal_raw_vol),
        "ideal_unit_vol": float(ideal_unit_vol),
        "eq_lens": [float(x) for x in eq_lens],
        "eq_angs": [float(x) for x in eq_angs],
    }


def compute_gas_phase_ref_all_centers(ref_smi: str, flat_smi: str) -> dict:
    """
    Compute ETKDGv3 + MMFF94 gas-phase minimum conformer ONCE for `ref_smi`, returning:
      - `e_min`, `gas_mmff_valid`
      - `per_flat_atom_geom`: dict mapping `flat_mol_can` atom index -> equilibrium tetrahedral geometry
    Works identically for both `flat_smi` (flat reference) and `diast_key` (canonical diastereomer-pair ref).
    """
    cache_key = f"{ref_smi}||{flat_smi}"
    if cache_key in GAS_REF_CACHE:
        return GAS_REF_CACHE[cache_key]

    mol_ref = Chem.MolFromSmiles(ref_smi)
    mol_h = Chem.AddHs(mol_ref)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=5, params=params))
    if not cids:
        params.useRandomCoords = True
        rc = AllChem.EmbedMolecule(mol_h, params)
        cids = [0] if rc == 0 else []

    best_cid = cids[0] if cids else None
    e_min = None
    gas_mmff_valid = False

    if cids:
        try:
            props = AllChem.MMFFGetMoleculeProperties(mol_h)
            if props is not None:
                best_e = float("inf")
                for cid in cids:
                    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
                    if ff is None:
                        continue
                    ff.Minimize(maxIts=500)
                    e_val = float(ff.CalcEnergy())
                    if math.isfinite(e_val) and e_val < best_e:
                        best_e = e_val
                        best_cid = cid
                if math.isfinite(best_e):
                    e_min = best_e
                    gas_mmff_valid = True
        except Exception:
            pass
        if not gas_mmff_valid:
            try:
                for cid in cids[:1]:
                    AllChem.UFFOptimizeMolecule(mol_h, maxIters=500, confId=cid)
                best_cid = cids[0]
            except Exception:
                pass

    # Map heavy atoms of `mol_ref` -> `flat_mol_can` atom indices
    per_flat_atom_geom = {}
    if best_cid is not None:
        flat_mol_can = Chem.MolFromSmiles(flat_smi)
        ref_flat = Chem.Mol(mol_ref)
        Chem.RemoveStereochemistry(ref_flat)
        m = ref_flat.GetSubstructMatch(flat_mol_can)
        if not m or len(m) != flat_mol_can.GetNumHeavyAtoms():
            m = tuple(range(flat_mol_can.GetNumHeavyAtoms()))
        # Only compute for potential chiral atoms (degree >= 3 heavy or tetrahedral centers)
        pot_centers = {
            idx
            for idx, _ in Chem.FindMolChiralCenters(
                flat_mol_can, includeUnassigned=True, useLegacyImplementation=False
            )
        }
        for flat_i in pot_centers:
            ref_i = int(m[flat_i])
            per_flat_atom_geom[flat_i] = _extract_center_eq_geom(mol_h, best_cid, ref_i)

    out = {
        "ref_smi": ref_smi,
        "e_min": e_min,
        "gas_mmff_valid": bool(gas_mmff_valid),
        "per_flat_atom_geom": per_flat_atom_geom,
    }
    GAS_REF_CACHE[cache_key] = out
    return out


def build_allcenter_complex_graph(
    rec_id: str,
    smiles: str,
    pdir: Path,
    embeddings: dict,
    lig_chain: str = "B",
    k_poc_max: int = 192,
    l_core_max: int = 32,
    c_max: int = 8,
) -> dict:
    prot_atoms, rep_cb_arr, lig_heavy, n_prot_res = parse_cif_complex(
        pdir / f"{rec_id}_model_0.cif", lig_chain=lig_chain
    )
    (
        mol_3d,
        mol_h_raw,
        ord_xyz,
        match,
        chiral_idxs,
        flat_smi,
        diast_key,
        exp_cip,
        obs_cip,
        st_pot,
    ) = map_ligand_canonical(smiles, lig_heavy)

    n_heavy = mol_3d.GetNumHeavyAtoms()
    n_hydrogens = mol_h_raw.GetNumAtoms() - n_heavy

    # 1. Gas-phase references (flat & canonical diastereomer-pair)
    gas_flat = compute_gas_phase_ref_all_centers(flat_smi, flat_smi)
    gas_diast = compute_gas_phase_ref_all_centers(diast_key, flat_smi)

    # 2. Compute MMFF94_raw AND MMFF94_hopt (heavy atoms strictly frozen with k=1e6, H relaxed)
    mmff_raw_flat = float("nan")
    mmff_raw_valid = 0.0
    mmff_hopt_flat = float("nan")
    mmff_hopt_flat_valid = 0.0
    mmff_hopt_diast = float("nan")
    mmff_hopt_diast_valid = 0.0

    mol_h_opt = Chem.Mol(mol_h_raw)
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol_h_opt)
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h_opt, props)
            if ff is not None:
                e_raw = float(ff.CalcEnergy())
                if math.isfinite(e_raw) and gas_flat["gas_mmff_valid"] and gas_flat["e_min"] is not None:
                    mmff_raw_flat = float(
                        np.clip(e_raw - gas_flat["e_min"], MMFF_CLIP_MIN, MMFF_CLIP_MAX)
                    )
                    mmff_raw_valid = 1.0
                for hi in range(n_heavy):
                    ff.MMFFAddPositionConstraint(hi, 0.0, 1.0e6)
                ff.Minimize(maxIts=300)
                e_hopt = float(ff.CalcEnergy())
                if math.isfinite(e_hopt):
                    if gas_flat["gas_mmff_valid"] and gas_flat["e_min"] is not None:
                        mmff_hopt_flat = float(
                            np.clip(e_hopt - gas_flat["e_min"], MMFF_CLIP_MIN, MMFF_CLIP_MAX)
                        )
                        mmff_hopt_flat_valid = 1.0
                    if gas_diast["gas_mmff_valid"] and gas_diast["e_min"] is not None:
                        mmff_hopt_diast = float(
                            np.clip(e_hopt - gas_diast["e_min"], MMFF_CLIP_MIN, MMFF_CLIP_MAX)
                        )
                        mmff_hopt_diast_valid = 1.0
    except Exception:
        pass

    # Use H-optimized coordinates for ligand (heavy atoms identical, hydrogens relaxed)
    conf_h = mol_h_opt.GetConformer()
    lig_all_xyz = np.array(
        [
            [conf_h.GetAtomPosition(i).x, conf_h.GetAtomPosition(i).y, conf_h.GetAtomPosition(i).z]
            for i in range(mol_h_opt.GetNumAtoms())
        ],
        dtype=np.float64,
    )
    lig_xyz = ord_xyz.copy()  # exact frozen heavy atom coordinates from CIF
    lig_all_xyz[:n_heavy] = lig_xyz
    lig_elems = [mol_3d.GetAtomWithIdx(i).GetSymbol() for i in range(n_heavy)]
    lig_vdw = np.array([VDW.get(e, 1.70) for e in lig_elems], dtype=np.float64)

    prot_xyz = np.array([a["xyz"] for a in prot_atoms], dtype=np.float64)
    prot_vdw = np.array([a["vdw"] for a in prot_atoms], dtype=np.float64)
    prot_feats_all = np.stack([a["feats"] for a in prot_atoms], axis=0)
    prot_bb_all = np.stack([a["bb_ncac"] for a in prot_atoms], axis=0)

    # Load Boltz-2 affinity, confidence, PAE, pLDDT, PDE, and z_aff embeddings
    aff = embeddings
    conf_json = pdir / f"confidence_{rec_id}_model_0.json"
    conf = json.loads(conf_json.read_text()) if conf_json.exists() else {}
    apv = aff.get("affinity_pred_value")
    boltz_pAff = float(6.0 - apv) if apv is not None else float("nan")
    boltz_prob = float(aff.get("affinity_probability_binary", 0.5))

    min_ipae, top10_ipae = 10.0, 10.0
    ipae_sym = None
    pae_f = pdir / f"pae_{rec_id}_model_0.npz"
    if pae_f.exists():
        pae = np.load(pae_f)["pae"]
        if pae.shape[0] > n_prot_res:
            ipae_sym = 0.5 * (pae[:n_prot_res, n_prot_res:] + pae[n_prot_res:, :n_prot_res].T)
            min_ipae = float(ipae_sym.min())
            top10_ipae = float(np.sort(ipae_sym.min(axis=1))[: min(10, n_prot_res)].mean())

    lig_plddt_mean = 0.7
    lp = None
    plddt_f = pdir / f"plddt_{rec_id}_model_0.npz"
    if plddt_f.exists():
        plddt = np.load(plddt_f)["plddt"]
        if len(plddt) > n_prot_res:
            lp = plddt[n_prot_res:]
            lig_plddt_mean = float(lp.mean())

    min_pde = 5.0
    pde_f = pdir / f"pde_{rec_id}_model_0.npz"
    if pde_f.exists():
        pde = np.load(pde_f)["pde"]
        if pde.shape[0] > n_prot_res:
            min_pde = float(pde[:n_prot_res, n_prot_res:].min())

    ez = embeddings
    g1 = ez["g1"].astype(np.float32)
    g2 = ez["g2"].astype(np.float32)
    g_aff = np.concatenate([g1, g2], axis=0)
    z1_l = ez["z1_lig_cross"].astype(np.float32)
    z2_l = ez["z2_lig_cross"].astype(np.float32)
    z_lig_mean = np.concatenate([z1_l.mean(axis=0), z2_l.mean(axis=0)], axis=0)
    s1_c = ez["lig_coords_s1"].astype(np.float64) if "lig_coords_s1" in ez else None
    if math.isnan(boltz_pAff) and "affinity_pred_value" in ez:
        boltz_pAff = float(6.0 - float(ez["affinity_pred_value"]))

    # Precompute nearby protein atoms for Hasel-Still SASA
    d_lig_prot = np.linalg.norm(lig_xyz[:, None, :] - prot_xyz[None, :, :], axis=-1)
    near_p = d_lig_prot.min(axis=0) < 8.0
    all_occ_xyz = np.vstack([lig_xyz, prot_xyz[near_p]]) if np.any(near_p) else lig_xyz
    all_occ_vdw = np.concatenate([lig_vdw, prot_vdw[near_p]]) if np.any(near_p) else lig_vdw

    # ALL-CENTER EXTRACTION: EVERY defined tetrahedral stereocenter c in 1..n_chiral

    n_chiral = len(chiral_idxs)
    use_centers = chiral_idxs[:c_max]

    centers_xyz_list = []
    centers_sub_xyz_list = []
    centers_sub_feats_list = []
    centers_ideal_diast_list = []
    centers_ideal_flat_list = []
    centers_conf_list = []
    centers_z_list = []
    union_core_set = set()

    default_eq = {
        "ideal_raw_vol": 2.55,
        "ideal_unit_vol": 0.77,
        "eq_lens": [1.53, 1.53, 1.53],
        "eq_angs": [109.5, 109.5, 109.5],
    }

    for ci in use_centers:
        hops, branches = compute_branch_order(mol_h_opt, ci)
        cxyz = lig_xyz[ci].copy()
        sxyz = np.zeros((4, 3), dtype=np.float32)
        sfeats = np.zeros((4, 6), dtype=np.float32)
        for bi in range(min(4, len(branches))):
            b = branches[bi]
            sxyz[bi] = lig_all_xyz[b["nbr_idx"]]
            sfeats[bi] = [
                b["branch_mw"] / 100.0,
                b["branch_n_heavy"] / 10.0,
                b["branch_polar"] / 5.0,
                float(b["branch_arom"] > 0),
                b["nbr_en"] / 4.0,
                float(b["is_h"]),
            ]

        for i in range(n_heavy):
            if hops.get(i, 99) <= 2:
                union_core_set.add(i)
        c1_idxs = [i for i in range(n_heavy) if hops.get(i, 99) <= 1]

        sasa_free = compute_hasel_still_sasa(lig_xyz[c1_idxs], lig_vdw[c1_idxs], lig_xyz, lig_vdw)
        sasa_bound = compute_hasel_still_sasa(
            lig_xyz[c1_idxs], lig_vdw[c1_idxs], all_occ_xyz, all_occ_vdw
        )
        buried_frac = float(1.0 - sasa_bound / max(sasa_free, 1e-3))

        d_to_c = np.linalg.norm(prot_xyz - cxyz[None, :], axis=-1)
        poc_cnt_c = int((d_to_c < 8.5).sum())

        eq_d = gas_diast["per_flat_atom_geom"].get(ci, default_eq)
        eq_f = gas_flat["per_flat_atom_geom"].get(ci, eq_d)

        ig_d = np.array(
            [
                eq_d["ideal_raw_vol"],
                eq_d["ideal_unit_vol"],
                eq_d["eq_lens"][0],
                eq_d["eq_lens"][1],
                eq_d["eq_lens"][2],
                eq_d["eq_angs"][0],
                eq_d["eq_angs"][1],
                eq_d["eq_angs"][2],
                buried_frac,
                float(min(poc_cnt_c, k_poc_max)) / 100.0,
            ],
            dtype=np.float32,
        )
        ig_f = np.array(
            [
                eq_f["ideal_raw_vol"],
                eq_f["ideal_unit_vol"],
                eq_f["eq_lens"][0],
                eq_f["eq_lens"][1],
                eq_f["eq_lens"][2],
                eq_f["eq_angs"][0],
                eq_f["eq_angs"][1],
                eq_f["eq_angs"][2],
                buried_frac,
                float(min(poc_cnt_c, k_poc_max)) / 100.0,
            ],
            dtype=np.float32,
        )

        cif_ci = int(match[ci])
        c_ipae = (
            float(ipae_sym[:, cif_ci].min())
            if (ipae_sym is not None and cif_ci < ipae_sym.shape[1])
            else min_ipae
        )
        c_plddt = float(lp[cif_ci]) if (lp is not None and cif_ci < len(lp)) else lig_plddt_mean

        if s1_c is not None and len(s1_c) == len(z1_l) and len(z1_l) > 0:
            d_s1 = np.linalg.norm(s1_c - cxyz[None, :], axis=-1)
            z_ci = int(np.argmin(d_s1)) if d_s1.min() < 0.25 else min(cif_ci, len(z1_l) - 1)
            zc = np.concatenate([z1_l[z_ci], z2_l[z_ci]], axis=0)
        else:
            zc = z_lig_mean.copy()

        centers_xyz_list.append(cxyz.astype(np.float32))
        centers_sub_xyz_list.append(sxyz)
        centers_sub_feats_list.append(sfeats)
        centers_ideal_diast_list.append(ig_d)
        centers_ideal_flat_list.append(ig_f)
        centers_conf_list.append(np.array([c_ipae, c_plddt, sasa_bound / 10.0], dtype=np.float32))
        centers_z_list.append(zc.astype(np.float32))

    # Primary center (backward-compatible single-center summary: most buried center)
    if n_chiral > 0:
        counts_6 = [
            int((np.linalg.norm(prot_xyz - cxyz[None, :], axis=-1) < 6.0).sum())
            for cxyz in centers_xyz_list
        ]
        p_idx = int(np.argmax(counts_6))
        center_xyz = centers_xyz_list[p_idx]
        sub_xyz = centers_sub_xyz_list[p_idx]
        sub_feats = centers_sub_feats_list[p_idx]
        z_chiral = centers_z_list[p_idx]
        chiral_min_ipae = float(centers_conf_list[p_idx][0])
        chiral_plddt = float(centers_conf_list[p_idx][1])
        chiral_buried_frac = float(centers_ideal_diast_list[p_idx][8])
        sasa_c1_bound = float(centers_conf_list[p_idx][2] * 10.0)
        p_eq_d = centers_ideal_diast_list[p_idx]

        # Union pocket atoms within 8.5 A of ANY chiral center (strictly permutation-invariant)
        all_c_arr = np.stack(centers_xyz_list, axis=0).astype(np.float64)  # (C, 3)
        d_p_to_any_c = np.linalg.norm(prot_xyz[:, None, :] - all_c_arr[None, :, :], axis=-1).min(axis=1)
        poc_cand = np.where(d_p_to_any_c < 8.5)[0]
        if len(poc_cand) < 16:
            poc_cand = np.argsort(d_p_to_any_c)[: min(32, len(prot_xyz))]
        elif len(poc_cand) > k_poc_max:
            poc_cand = poc_cand[np.argsort(d_p_to_any_c[poc_cand])[:k_poc_max]]

        core_idxs = sorted(union_core_set)
        if len(core_idxs) > l_core_max:
            d_core = np.linalg.norm(lig_xyz[core_idxs][:, None, :] - all_c_arr[None, :, :], axis=-1).min(
                axis=1
            )
            order_c = np.argsort(d_core)[:l_core_max]
            core_idxs = [core_idxs[i] for i in order_c]

        centers_xyz_arr = np.stack(centers_xyz_list, axis=0)  # (C, 3)
        centers_sub_xyz_arr = np.stack(centers_sub_xyz_list, axis=0)  # (C, 4, 3)
        centers_sub_feats_arr = np.stack(centers_sub_feats_list, axis=0)  # (C, 4, 6)
        centers_ideal_diast_arr = np.stack(centers_ideal_diast_list, axis=0)  # (C, 10)
        centers_ideal_flat_arr = np.stack(centers_ideal_flat_list, axis=0)  # (C, 10)
        centers_conf_arr = np.stack(centers_conf_list, axis=0)  # (C, 3)
        centers_z_arr = np.stack(centers_z_list, axis=0)  # (C, 256)
    else:
        center_xyz = lig_xyz.mean(axis=0).astype(np.float32)
        d_cen = np.linalg.norm(lig_xyz - center_xyz[None, :], axis=-1)
        top4 = np.argsort(d_cen)[: min(4, n_heavy)]
        sub_xyz = np.zeros((4, 3), dtype=np.float32)
        sub_feats = np.zeros((4, 6), dtype=np.float32)
        for bi, ai in enumerate(top4):
            sub_xyz[bi] = lig_xyz[ai]
            a = mol_3d.GetAtomWithIdx(int(ai))
            sub_feats[bi] = [
                a.GetMass() / 100.0,
                0.1,
                float(a.GetAtomicNum() in (7, 8, 9, 16)),
                float(a.GetIsAromatic()),
                EN.get(a.GetSymbol(), 2.55) / 4.0,
                0.0,
            ]
        z_chiral = z_lig_mean.copy()
        chiral_min_ipae = min_ipae
        chiral_plddt = lig_plddt_mean
        chiral_buried_frac = 0.5
        sasa_c1_bound = 2.0
        p_eq_d = np.array(
            [2.55, 0.77, 1.53, 1.53, 1.53, 109.5, 109.5, 109.5, 0.5, 0.5], dtype=np.float32
        )
        d_to_cen = np.linalg.norm(prot_xyz - center_xyz[None, :], axis=-1)
        poc_cand = np.where(d_to_cen < 8.5)[0]
        if len(poc_cand) < 16:
            poc_cand = np.argsort(d_to_cen)[: min(32, len(prot_xyz))]
        elif len(poc_cand) > k_poc_max:
            poc_cand = poc_cand[np.argsort(d_to_cen[poc_cand])[:k_poc_max]]
        core_idxs = list(range(min(n_heavy, l_core_max)))

        centers_xyz_arr = center_xyz[None, :]
        centers_sub_xyz_arr = sub_xyz[None, :, :]
        centers_sub_feats_arr = sub_feats[None, :, :]
        centers_ideal_diast_arr = p_eq_d[None, :]
        centers_ideal_flat_arr = p_eq_d[None, :]
        centers_conf_arr = np.array(
            [[chiral_min_ipae, chiral_plddt, sasa_c1_bound / 10.0]], dtype=np.float32
        )
        centers_z_arr = z_chiral[None, :]

    poc_xyz = prot_xyz[poc_cand].astype(np.float32)
    poc_feats = prot_feats_all[poc_cand].astype(np.float32)
    poc_bb_ncac = prot_bb_all[poc_cand].astype(np.float32)
    poc_vdw = prot_vdw[poc_cand].astype(np.float32)
    lig_core_xyz = lig_xyz[core_idxs].astype(np.float32)
    lig_core_vdw = lig_vdw[core_idxs].astype(np.float32)

    ideal_geom = np.array(
        [
            p_eq_d[0],
            p_eq_d[1],
            p_eq_d[2],
            p_eq_d[3],
            p_eq_d[4],
            p_eq_d[5],
            p_eq_d[6],
            p_eq_d[7],
            mmff_hopt_flat,
            chiral_buried_frac,
            sasa_c1_bound,
            float(len(poc_cand)) / 100.0,
            mmff_hopt_flat_valid,
        ],
        dtype=np.float32,
    )

    conf_vec = np.array(
        [
            float(conf.get("ligand_iptm", 0.5)),
            float(conf.get("iptm", 0.5)),
            float(conf.get("complex_plddt", 0.7)),
            chiral_min_ipae,
            top10_ipae,
            chiral_plddt,
            lig_plddt_mean,
            min_pde,
        ],
        dtype=np.float32,
    )

    return {
        "complex_id": rec_id,
        "smiles": smiles,
        "flat_smi": flat_smi,
        "diast_key": diast_key,
        "gas_e_min_flat": gas_flat["e_min"],
        "gas_e_min_diast": gas_diast["e_min"],
        "n_heavy": int(n_heavy),
        "n_hydrogens": int(n_hydrogens),
        "n_chiral": int(n_chiral),
        "stage1_stereo": st_pot,
        "exp_cip": exp_cip,
        "obs_cip": obs_cip,
        # MMFF94 channels (all explicit validity flags)
        "mmff_hopt_flat": float(mmff_hopt_flat),
        "mmff_hopt_flat_valid": float(mmff_hopt_flat_valid),
        "mmff_hopt_diast": float(mmff_hopt_diast),
        "mmff_hopt_diast_valid": float(mmff_hopt_diast_valid),
        "mmff_raw_flat": float(mmff_raw_flat),
        "mmff_raw_valid": float(mmff_raw_valid),
        "mmff_strain": float(mmff_hopt_flat),
        "mmff_valid": float(mmff_hopt_flat_valid),
        # Boltz-2 scalar & representation fields
        "boltz_pAff": boltz_pAff,
        "boltz_prob": boltz_prob,
        "g_aff": g_aff,
        "z_chiral": z_chiral,
        "z_lig_mean": z_lig_mean,
        "conf_vec": conf_vec,
        "chiral_drift_vec": np.zeros(3, dtype=np.float32),
        # Backward-compatible primary center fields
        "center_xyz": center_xyz,
        "sub_xyz": sub_xyz,
        "sub_feats": sub_feats,
        "ideal_geom": ideal_geom,
        # NEW MirrorBind-2.1 All-Center fields (C <= c_max)
        "centers_xyz": centers_xyz_arr,
        "centers_sub_xyz": centers_sub_xyz_arr,
        "centers_sub_feats": centers_sub_feats_arr,
        "centers_ideal_diast": centers_ideal_diast_arr,
        "centers_ideal_flat": centers_ideal_flat_arr,
        "centers_conf": centers_conf_arr,
        "centers_z": centers_z_arr,
        # Union pocket & core fields covering all stereocenters
        "poc_xyz": poc_xyz,
        "poc_feats": poc_feats,
        "poc_bb_ncac": poc_bb_ncac,
        "poc_vdw": poc_vdw,
        "lig_core_xyz": lig_core_xyz,
        "lig_core_vdw": lig_core_vdw,
    }
