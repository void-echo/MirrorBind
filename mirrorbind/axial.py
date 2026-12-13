"""Create crystal-anchored axial pairs for the nine clinical cases."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import gemmi
import numpy as np
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from .inputs import DATA

AA3_TO_1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def extract_atrop_receptors(atrop_rows: list[dict], cif_dir: Path) -> dict[str, dict]:
    """Extract exact receptor chain & sequence for all 9 clinical atropisomers from RCSB CIFs."""
    rec_info = {}
    for row in atrop_rows:
        pdb_id = row["pdb_id"]
        ccd = row["ccd"]
        st = gemmi.read_structure(str(cif_dir / f"{pdb_id}.cif"))
        st.setup_entities()
        model = st[0]

        lig_res = None
        for ch in model:
            for res in ch:
                if res.name == ccd:
                    lig_res = res
                    break
            if lig_res is not None:
                break
        assert lig_res is not None, f"Missing ligand CCD {ccd} in {pdb_id}.cif"
        lig_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in lig_res if not a.is_hydrogen()])

        best_rec = None
        best_contacts = -1
        for ch in model:
            poly = [r for r in ch.get_polymer() if r.name in AA3_TO_1]
            if len(poly) < 60:
                continue
            rpts = np.array(
                [[a.pos.x, a.pos.y, a.pos.z] for r in poly for a in r if not a.is_hydrogen()]
            )
            if len(rpts) == 0:
                continue
            n_c = int(np.sum(np.linalg.norm(lig_pts[:, None, :] - rpts[None, :, :], axis=-1) < 4.5))
            if n_c > best_contacts:
                best_contacts = n_c
                best_rec = (ch.name, "".join(AA3_TO_1[r.name] for r in poly), len(poly))
        assert best_rec is not None, f"No receptor chain found for {pdb_id}"
        rec_info[row["id"]] = {
            "pdb_id": pdb_id,
            "ccd": ccd,
            "receptor_chain": best_rec[0],
            "receptor_seq": best_rec[1],
            "receptor_len": best_rec[2],
            "n_contacts_4p5A": best_contacts,
        }

    return rec_info


def find_primary_biaryl_axis(mol: Chem.Mol, conf) -> dict:
    """Select a substituted biaryl axis, breaking ties by proximity to a right angle."""
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    small_ring_atoms = set(a for r in atom_rings if len(r) <= 7 for a in r)
    bond_min_ring = {}
    for b in mol.GetBonds():
        bidx = b.GetIdx()
        rsizes = [len(r) for r in ri.BondRings() if bidx in r]
        bond_min_ring[bidx] = min(rsizes) if rsizes else 999

    axes = []
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.SINGLE:
            continue
        if bond_min_ring[b.GetIdx()] <= 8:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        au, av = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
        if not (au.GetIsAromatic() and av.GetIsAromatic()):
            if not (
                u in small_ring_atoms
                and v in small_ring_atoms
                and au.GetHybridization() == Chem.HybridizationType.SP2
                and av.GetHybridization() == Chem.HybridizationType.SP2
            ):
                continue
        u_ring_nbrs = [
            n.GetIdx() for n in au.GetNeighbors() if n.GetIdx() != v and n.GetIdx() in small_ring_atoms
        ]
        v_ring_nbrs = [
            n.GetIdx() for n in av.GetNeighbors() if n.GetIdx() != u and n.GetIdx() in small_ring_atoms
        ]
        if len(u_ring_nbrs) < 2 or len(v_ring_nbrs) < 2:
            continue

        def ortho_score(nbr_idx, parent_idx):
            na = mol.GetAtomWithIdx(nbr_idx)
            is_sub = len([x for x in na.GetNeighbors() if x.GetAtomicNum() > 1]) >= 3
            sub_mass = sum(
                x.GetAtomicNum()
                for x in na.GetNeighbors()
                if x.GetIdx() != parent_idx and x.GetAtomicNum() > 1
            )
            return (int(is_sub), sub_mass, na.GetAtomicNum(), nbr_idx)

        u_sorted = sorted(u_ring_nbrs, key=lambda i: ortho_score(i, u), reverse=True)
        v_sorted = sorted(v_ring_nbrs, key=lambda i: ortho_score(i, v), reverse=True)
        n_ortho_subs = sum(1 for i in u_ring_nbrs if ortho_score(i, u)[0]) + sum(
            1 for i in v_ring_nbrs if ortho_score(i, v)[0]
        )
        if n_ortho_subs < 2:
            continue

        a1, a2, a3, a4 = u_sorted[0], u, v, v_sorted[0]
        phi = float(rdMolTransforms.GetDihedralDeg(conf, a1, a2, a3, a4))
        # Find the two small rings containing u and v for planarity auditing
        u_ring = next((list(r) for r in atom_rings if u in r and len(r) <= 7), [])
        v_ring = next((list(r) for r in atom_rings if v in r and len(r) <= 7), [])
        axes.append(
            {
                "atoms_idx": [a1, a2, a3, a4],
                "atoms_names": [mol.GetAtomWithIdx(i).GetProp("name") for i in (a1, a2, a3, a4)],
                "u_ring_names": [mol.GetAtomWithIdx(i).GetProp("name") for i in u_ring],
                "v_ring_names": [mol.GetAtomWithIdx(i).GetProp("name") for i in v_ring],
                "n_ortho_subs": n_ortho_subs,
                "phi_deg": round(phi, 2),
            }
        )
    axes.sort(key=lambda x: (-x["n_ortho_subs"], abs(abs(x["phi_deg"]) - 90.0)))
    assert axes, "No biaryl axis found"
    return axes[0]


def make_eut_and_dis_mols(item: dict, cache: Path, cif_dir: Path) -> tuple:
    """Construct a single conformer per hand, keeping tetrahedral centers fixed."""
    ccd = item["ccd"]
    with open(cache / "mols" / f"{ccd}.pkl", "rb") as f:
        mol_base = pickle.load(f)

    st = gemmi.read_structure(str(cif_dir / f"{item['pdb_id']}.cif"))
    lig_res = None
    for ch in st[0]:
        for r in ch:
            if r.name == ccd:
                lig_res = r
                break
        if lig_res is not None:
            break
    assert lig_res is not None, f"Missing {ccd} in {item['pdb_id']}.cif"
    xtal_xyz = {a.name: (a.pos.x, a.pos.y, a.pos.z) for a in lig_res if not a.is_hydrogen()}

    mol_eut = Chem.Mol(mol_base)
    conf0 = Chem.Conformer(mol_eut.GetConformer(0))
    mol_eut.RemoveAllConformers()
    mol_eut.AddConformer(conf0, assignId=True)
    mol_eut = Chem.RemoveHs(mol_eut, sanitize=False)
    mol_eut.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol_eut)
    conf_e = mol_eut.GetConformer(0)
    name_to_idx = {}
    for a in mol_eut.GetAtoms():
        nm = a.GetProp("name")
        name_to_idx[nm] = a.GetIdx()
        if nm in xtal_xyz:
            conf_e.SetAtomPosition(a.GetIdx(), xtal_xyz[nm])
    conf_e.SetProp("name", "Computed")

    pts = np.array(
        [
            [conf_e.GetAtomPosition(i).x, conf_e.GetAtomPosition(i).y, conf_e.GetAtomPosition(i).z]
            for i in range(mol_eut.GetNumAtoms())
        ]
    )
    pts -= pts.mean(axis=0, keepdims=True)
    for i in range(mol_eut.GetNumAtoms()):
        conf_e.SetAtomPosition(i, (float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))

    primary_axis = find_primary_biaryl_axis(mol_eut, conf_e)
    a1, a2, a3, a4 = [name_to_idx[n] for n in primary_axis["atoms_names"]]
    phi_eut = float(rdMolTransforms.GetDihedralDeg(conf_e, a1, a2, a3, a4))

    mol_dis = Chem.Mol(mol_eut)
    conf_d = mol_dis.GetConformer(0)
    if item["pure_axial_zero_sp3"]:
        for i in range(mol_dis.GetNumAtoms()):
            p = conf_d.GetAtomPosition(i)
            conf_d.SetAtomPosition(i, (float(p.x), float(p.y), float(-p.z)))
        method = "exact_3d_reflection_isoenergetic"
    else:
        rdMolTransforms.SetDihedralDeg(conf_d, a1, a2, a3, a4, -phi_eut)
        try:
            mol_h = Chem.AddHs(mol_dis, addCoords=True)
            Chem.SanitizeMol(mol_h)
            mp = AllChem.MMFFGetMoleculeProperties(mol_h)
            if mp is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, mp)
                ff.MMFFAddTorsionConstraint(a1, a2, a3, a4, False, -phi_eut - 3.0, -phi_eut + 3.0, 200.0)
                ff.Minimize(maxIts=300)
                c_opt = mol_h.GetConformer(0)
                for i in range(mol_dis.GetNumAtoms()):
                    p = c_opt.GetAtomPosition(i)
                    conf_d.SetAtomPosition(i, (float(p.x), float(p.y), float(p.z)))
                method = "dihedral_invert_mmff_constrained"
            else:
                method = "dihedral_invert_rigid"
        except Exception:
            method = "dihedral_invert_rigid"
        pts_d = np.array(
            [
                [conf_d.GetAtomPosition(i).x, conf_d.GetAtomPosition(i).y, conf_d.GetAtomPosition(i).z]
                for i in range(mol_dis.GetNumAtoms())
            ]
        )
        pts_d -= pts_d.mean(axis=0, keepdims=True)
        for i in range(mol_dis.GetNumAtoms()):
            conf_d.SetAtomPosition(i, (float(pts_d[i, 0]), float(pts_d[i, 1]), float(pts_d[i, 2])))
    conf_d.SetProp("name", "Computed")
    phi_dis = float(rdMolTransforms.GetDihedralDeg(conf_d, a1, a2, a3, a4))
    assert phi_eut * phi_dis < 0, f"Failed axial inversion on {item['id']}: {phi_eut} vs {phi_dis}"

    # Verify sp3 chirality & extract canonical isomeric SMILES
    m_e_chk = Chem.Mol(mol_eut)
    Chem.SanitizeMol(m_e_chk)
    Chem.AssignStereochemistryFrom3D(m_e_chk)
    m_d_chk = Chem.Mol(mol_dis)
    Chem.SanitizeMol(m_d_chk)
    Chem.AssignStereochemistryFrom3D(m_d_chk)
    if not item["pure_axial_zero_sp3"]:
        c_e = Chem.FindMolChiralCenters(m_e_chk, includeUnassigned=True, useLegacyImplementation=False)
        c_d = Chem.FindMolChiralCenters(m_d_chk, includeUnassigned=True, useLegacyImplementation=False)
        assert c_e == c_d, f"sp3 center flipped on {item['id']}: {c_e} vs {c_d}"

    smi_iso = Chem.MolToSmiles(m_e_chk, isomericSmiles=True)
    return mol_eut, mol_dis, primary_axis, round(phi_eut, 2), round(phi_dis, 2), method, smi_iso


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdb_id", help="Clinical case PDB accession")
    p.add_argument(
        "--cif-dir", type=Path, required=True, help="Folder with uppercase PDB accession .cif files"
    )
    p.add_argument("--out", type=Path, required=True, help="New directory for YAML and a separate cache")
    p.add_argument("--cache", type=Path, default=Path(".boltz"), help="Trusted Boltz-2 cache")
    p.add_argument("--msa", type=Path)
    args = p.parse_args()
    rows = json.loads((DATA / "atropisomers_9_and_36pdb.json").read_text())["clinical"]
    entry = next((r for r in rows if r["pdb_id"] == args.pdb_id.upper()), None)
    if entry is None:
        p.error("PDB ID is absent from the clinical axial set")
    rec = extract_atrop_receptors([entry], args.cif_dir)[entry["id"]]
    if entry["pdb_id"] == "5LOF" and rec["receptor_len"] > 300:
        # Use the MCL-1 domain from the second structure to exclude the fusion tag.
        mcl = next(r for r in rows if r["pdb_id"] == "6FS0")
        rec = extract_atrop_receptors([mcl], args.cif_dir)[mcl["id"]]
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    pair = make_eut_and_dis_mols(entry, args.cache, args.cif_dir)
    local = args.out / "cache"
    mols = local / "mols"
    mols.mkdir(parents=True, exist_ok=False)
    # Symlink only the standard residues needed for protein inputs and the upstream assets.
    from boltz.data import const

    for name in const.canonical_tokens:
        src = args.cache / "mols" / f"{name}.pkl"
        (mols / src.name).symlink_to(src.resolve(strict=True))
    for name in ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar"):
        (local / name).symlink_to((args.cache / name).resolve(strict=True))
    for side, mol, code in zip(("eutomer", "distomer"), pair[:2], ("AXE", "AXD")):
        with (mols / f"{code}.pkl").open("xb") as f:
            pickle.dump(mol, f)
        spec = {
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": rec["receptor_seq"],
                        "msa": str(args.msa.resolve(strict=True)) if args.msa else "empty",
                    }
                },
                {"ligand": {"id": "B", "ccd": code}},
            ],
        }
        (args.out / f"{side}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))


if __name__ == "__main__":
    main()
