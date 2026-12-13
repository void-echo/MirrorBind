"""Turn a benchmark identifier into one folding input with an optional local MSA."""

import argparse
import json
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parents[1] / "benchmarks"


def lookup(identifier, side):
    for path in sorted(DATA.glob("*.json")):
        manifest = json.loads(path.read_text())
        for r in (
            manifest.get("pairs", []) + manifest.get("drugs", []) + manifest.get("flat_controls", [])
        ):
            if identifier == r.get("pair_id", r.get("drug_id")):
                seq = r.get("receptor_fold_sequence")
                if seq is None:
                    seq = manifest["targets"][r.get("target_key", r["uniprot"])]["sequence"]
                return seq, r[side + "_smiles"]
        for r in manifest.get("complexes", []):
            if identifier == r["pdb_id"]:
                return r["receptor_seq"], r
    raise ValueError(f"Unknown pair, drug or D-peptide ID {identifier}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("identifier", help="Pair ID, drug ID, or D-peptide PDB code")
    p.add_argument("--side", choices=("eutomer", "distomer"), default="eutomer")
    p.add_argument("--format", choices=("boltz", "affinity", "protenix"), default="boltz")
    p.add_argument("--msa", type=Path, help="Local A3M for chain A")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    seq, partner = lookup(args.identifier, args.side)
    msa = str(args.msa.resolve(strict=True)) if args.msa else "empty"
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if isinstance(partner, dict) and args.format != "boltz":
        p.error("The D-peptide input writer supports Boltz structure prediction only")
    if args.format == "protenix":
        protein = {"sequence": seq, "count": 1}
        if args.msa:
            paired = args.out.with_suffix(".paired.a3m")
            paired.write_text(f">query\n{seq}\n")
            protein.update(unpairedMsaPath=msa, pairedMsaPath=str(paired.resolve()))
        job = {
            "name": args.identifier + "__" + args.side,
            "sequences": [{"proteinChain": protein}, {"ligand": {"ligand": partner, "count": 1}}],
        }
        args.out.write_text(json.dumps([job], indent=2) + "\n")
        return
    if isinstance(partner, dict):
        chain = {
            "protein": {
                "id": "B",
                "sequence": partner["peptide_seq_1l"],
                "msa": "empty",
                "modifications": partner["peptide_modifications"],
            }
        }
    else:
        chain = {"ligand": {"id": "B", "smiles": partner}}
    spec = {"version": 1, "sequences": [{"protein": {"id": "A", "sequence": seq, "msa": msa}}, chain]}
    if args.format == "affinity":
        spec["properties"] = [{"affinity": {"binder": "B"}}]
    args.out.write_text(yaml.safe_dump(spec, sort_keys=False))


if __name__ == "__main__":
    main()
