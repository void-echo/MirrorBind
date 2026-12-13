# Benchmark manifests

Pair records use `eutomer` for the more active member and `distomer` for the less active member. Strip these labels before anonymous ranking. `*_nM` values are in nanomolar units. pAff is the negative base-10 logarithm of the reported activity in molar units. Keep Ki, Kd and IC50 separate when comparing assays. A null value means the field was unavailable.

| Manifest | Cohort and source | How to select records |
| --- | --- | --- |
| [ChiralBench-150 and Core-51](chiralbench150_and_core51.json) | 150 single-center enantiomer cliffs with ≥50-fold activity differences, plus 36 low-contrast controls across 123 targets in total. BindingDB assay records include document and monomer identifiers. | `pairs` holds the cliffs. Filter by `core51_ids` for the seven-family subset. `flat_controls` holds the original 36 controls. |
| [Matched-51](matched51.json) | 51 low-contrast controls from BindingDB, 44 matched to the same target as a Core-51 cliff and seven matched by family. | `paired_core51_cliff_id` is null for family-only matches. |
| [Temporal-140 and Temporal-64](temporal140_and_temporal64.json) | 140 BindingDB patent pairs from 2024–2026 across 23 targets. The ≥20-fold subset contains 32 enantiomer and 32 epimer pairs. | Filter by `temporal64_ids`. The five sulfoxide pairs are in `sulfoxide_ids`. |
| [StereoCube-24](stereocube24_manifest.json) | 12 clinical and 12 patent series, with 16 four-way and eight eight-way cubes. The 128 structures enumerate the assigned centers. | Each patent series has two experimentally measured members. Additional enumerated candidates are decoys. Join on `temporal140_pair_id` for activities. |
| [Clinical drugs](clinical_drugs_16.json) | 16 clinical stereoisomer pairs curated from reported drug pharmacology and target structures. | Ten entries have `us_fda_pure_single_enantiomer` set to true. |
| [Atropisomers](atropisomers_9_and_36pdb.json) | Nine reported clinical biaryls, four purely axial and five also bearing tetrahedral centers, plus 36 purely axial PDB complexes. | Use PDB and CCD identifiers to recover the 3D reference. Preserve the indicated atom order for signed torsions. |
| [D-peptides](dpeptides_21.json) | 21 receptor–peptide crystal complexes from the PDB. | Use `peptide_modifications` with the one-letter sequence. The listed CCD modifications specify D residues with one-based positions. |
| [Dual crystals](dual_crystals_20.json) | 20 pairs of experimental complexes from the PDB, with activity provenance per pair. | The crystal ligand RMSD separates 11 conserved scaffold pairs below 2 Å from nine reoriented pairs. |

Protein sequences are stored once under `targets` where applicable. Look up `target_key` when present and otherwise use `uniprot`. The input writer accepts pair IDs, drug IDs and D-peptide PDB codes. The axial helper uses a local crystal file and the Boltz chemical dictionary.

## Training overlap

We compared the first 14 characters of the ligand InChIKey (connectivity) with the 992-pair MirrorBind-Aff training pool. No connectivity overlap was found for ChiralBench-150, the 36 original controls, Temporal-140, StereoCube-24, the 16 clinical drug pairs or the 36 pure-axial PDB entries. This check does not establish independence from upstream model pretraining.

Matched-51 and the dual-crystal set preserve the original structural evaluation cohorts. One control and three crystal pairs share ligand connectivity with the affinity training pool. The affected records have `training_connectivity_overlap` set to true. For a connectivity-disjoint comparison, use `training_disjoint_ids` (50 controls and 17 crystal pairs).

```python
import json
from pathlib import Path

for name in ("matched51", "dual_crystals_20"):
    cohort = json.loads(Path("benchmarks", name + ".json").read_text())
    keep = set(cohort["training_disjoint_ids"])
    pairs = [row for row in cohort["pairs"] if row["pair_id"] in keep]
    print(name, len(pairs))
```

## Sources

The study used [BindingDB](https://www.bindingdb.org/) (December 2026), [ChEMBL](https://www.ebi.ac.uk/chembl/) 37, [UniProt](https://www.uniprot.org/) and the [RCSB Protein Data Bank](https://www.rcsb.org/). Please cite the originating assays, patents and structure depositions identified in the manifests. The original data providers' terms apply to their respective records.
