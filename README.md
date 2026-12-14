# MirrorBind

**All-atom biomolecular foundation models learn biological handedness, not 3D chirality**

Ding Wang\*, Junru Jin\*, Xuyang Ma, Dingshuo Chen, Jianbo Qiao, Leyi Wei, Shu Wu<sup>#</sup>, Qiang Liu<sup>#</sup>

\* Equal contribution · <sup>#</sup> Corresponding authors

**Preprint:** [Manuscript PDF (21 pages, inline figures)](paper/MirrorBind_preprint.pdf) · [Supplementary Information PDF (12 pages)](paper/MirrorBind_Supplementary_Information.pdf)

MirrorBind asks whether a predicted complex still contains the stereoisomer that went into the model. It measures how unsteered predictions change handedness, intervenes during reverse diffusion, and scores the resulting geometry and binding affinity.

| Question | Input | Method | Output |
| --- | --- | --- | --- |
| Which hand does the model favor? | Unsteered predictions for anonymous A and B | [ChiralDrift](mirrorbind/chiraldrift.py) | A, B or a tie |
| Can the intended hand survive folding? | Sequence and specified stereochemistry | [PlasticReseat](mirrorbind/sample.py) | Guided coordinates |
| Is the pose plausible? | Predicted mmCIF and reference SMILES | [Geometry evaluation](mirrorbind/evaluate.py) | Strain, five checks and PoseBusters |
| How strong is the predicted interaction? | Protein and one ligand | [MirrorBind-Aff](mirrorbind/affinity.py) | Five-fold mean pK and chiral contribution |

## Recompute the Core-51 vote

From the repository root, run the following with Python 3.11. This calculation uses only the standard library.

```bash
python -m mirrorbind.chiraldrift
```

This sums six archived model scores for each Core-51 pair and recomputes a two-sided exact binomial test on decisive pairs. Native sampling gives **43/51** correct (*P* = 6.87 × 10⁻⁷). Taking a single sample from every architecture gives **42/51**. The [result files](results/README.md) separate the two protocols.

## Environment

Use Python 3.11 and a CUDA GPU with bfloat16 support for co-folding and affinity prediction. Install a compatible PyTorch build first. The Boltz experiments used PyTorch 2.8.0. Evaluation and manifest preparation run on CPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first Boltz run fetches the upstream checkpoints and chemical dictionary into `.boltz/`. Set `--cache` to reuse a trusted Boltz cache. The repository includes the MirrorBind-Aff weights, benchmark inputs and compact results. Base checkpoints, MSAs, crystal coordinates and trajectories are external. The examples use single sequences for a short setup. To reproduce the study inputs, give `mirrorbind.inputs` a matching UniRef30 alignment with `--msa receptor.a3m` and use a fresh output directory for each run.

## 1. PlasticReseat

The Boltz-2 hook applies guidance to the denoised coordinates during sampling. It uses the physical noise level σ in Å to recover the reference 200-step schedule, with three resampling particles, smooth covalent restraints and a softer late stereochemical guard. Each command runs in a fresh process. The hooks leave installed packages and checkpoint files unchanged.

| Boltz-2 variant | Input feature | Guidance |
| --- | --- | --- |
| `PlasticReseat` | Tetrahedral centers | Retain orientation while permitting local relaxation |
| `PlasticReseat-Sulfoxide` | Pyramidal sulfur | Replace the sulfur constraint with a signed volume from reference coordinates |
| `PlasticReseat-Axial` | Biaryl axis in a 3D reference | Couple the four ortho dihedrals |
| `PlasticReseat-D-Rama` | Explicit D-residue modifications | Apply a flat-bottom restraint to backbone φ |

```bash
python -m mirrorbind.inputs CLF_01_RORC --side distomer --out runs/rorc.yaml
python -m mirrorbind.sample runs/rorc.yaml --out runs/carbon

python -m mirrorbind.inputs TMP24_0010 --out runs/sulfur.yaml
python -m mirrorbind.sample runs/sulfur.yaml --variant PlasticReseat-Sulfoxide --out runs/sulfur

python -m mirrorbind.inputs 3IWY --out runs/peptide.yaml
python -m mirrorbind.sample runs/peptide.yaml --variant PlasticReseat-D-Rama --out runs/peptide
```

For axial pairs, the 3D reference specifies the hand. After the first Boltz run, prepare the two ligand entries in a separate cache. The helper links the standard residues and checkpoints to the existing cache.

```bash
mkdir -p runs/crystals
curl -fL https://files.rcsb.org/download/5V9U.cif -o runs/crystals/5V9U.cif
python -m mirrorbind.axial 5V9U --cif-dir runs/crystals --out runs/axis
python -m mirrorbind.sample runs/axis/distomer.yaml --cache runs/axis/cache \
  --variant PlasticReseat-Axial --out runs/axial_prediction
```

For the five-arm timing experiment, replace `--variant` with `--window` and one of `guards_only`, `window_pre_anchor`, `window_bifurcation`, `window_late` or `plastic_reseat_ref`. These runs use the unmodified Boltz-2 sampler and the original integer windows. See the [arm-level and paired results](results/window_shift_core51.json).

### Protenix-v1

The second backend implements tetrahedral PlasticReseat. It activates guidance at σ ≤ 10 Å, adds steric repulsion at σ ≤ 8 Å and tapers chiral guidance below 0.12 Å. The three motif-specific extensions and the window ablation use Boltz-2.

Use a separate Linux CUDA environment because the two packages require different NumPy versions. The Protenix package version is 2.0.0 and the model checkpoint is `protenix_base_default_v1.0.0.pt`.

```bash
python3.11 -m venv runs/ptx
runs/ptx/bin/python -m pip install protenix==2.0.0 PyYAML
runs/ptx/bin/python -m mirrorbind.inputs CLF_01_RORC --format protenix --out runs/rorc.json
runs/ptx/bin/python -m mirrorbind.sample runs/rorc.json --backend protenix --out runs/ptx_prediction
```

For local alignments, add `--msa receptor.a3m` to the input command and `--use-msa` to the sampling command. Use `--kernel cuequivariance` for the study kernel on supported GPUs.

## 2. MirrorBind-Aff

The affinity workflow folds one complex with default Boltz-2 potentials, then passes those coordinates directly to the affinity trunk. It captures the two embeddings in memory, builds an all-center pocket graph and evaluates the five trained folds in float32. No second diffusion pass is needed.

```bash
python -m mirrorbind.inputs FDA_03_PROPRANOLOL --format affinity --out runs/propranolol.yaml
python -m mirrorbind.affinity runs/propranolol.yaml --out runs/aff
```

Read `runs/aff/mirrorbind_aff.json`. Higher `pK_e2e` indicates stronger predicted binding. `f_chiral` is the chiral contribution relative to the adapted trunk, `pK_trunk`. The separate `stock_s1` field reports the baseline on the original coordinates. For custom inputs use a single protein chain A and one isomeric SMILES ligand B with B marked as the affinity binder. See [weights and verification](weights/README.md).

## 3. ChiralDrift and pose evaluation

Use **unsteered** samples for voting. For each architecture, compare the fractions of predictions retaining A and B. Each model contributes one difference, so drawing more samples from one model gives it no extra votes. A positive sum selects A, a negative sum selects B, and a zero sum abstains.

```python
from mirrorbind.chiraldrift import chiral_drift

calls = {"model_1": {"A": ["R", "R"], "B": ["R", "S"]},
         "model_2": {"A": ["R"], "B": ["R"]}}
print(chiral_drift("R", "S", calls))  # {'score': 1.5, 'choice': 'A'}
```

Pass aligned CIP strings in the order of the reference centers for each input. Use `?` for an unresolved predicted center. For epimers, `per_center=True` counts retained centers separately. Join the experimental labels after voting.

Evaluate the example affinity pose with its intended SMILES.

```bash
python -m mirrorbind.evaluate runs/aff/predictions/propranolol/propranolol_model_0.cif \
  --smiles 'CC(C)NC[C@H](O)COc1cccc2ccccc12'
```

- `mmff_strain_hopt` measures the MMFF94 energy excess after hydrogen relaxation at fixed heavy-atom coordinates, relative to a shared gas-phase reference. Treat it as a geometric strain probe. Use `--epimer` for a diastereomer-specific reference.
- `qc5_all_valid` requires correct stereochemistry, maximum bond error ≤ 25%, maximum angle error ≤ 20°, minimum intraligand heavy-atom distance ≥ 1.05 Å and minimum protein–ligand distance ≥ 1.80 Å.
- `pb_official_valid` requires the 22 physical checks and four identity checks from PoseBusters 0.6.5. The redock RMSD test is excluded. `pb_official_and_iupac_valid` additionally requires agreement with the reference CIP labels.

## Repository

| Location | Contents |
| --- | --- |
| [paper/](paper/) | Preprint manuscript PDF (21 pages, inline figures) and Supplementary Information PDF (12 pages) |
| [mirrorbind/](mirrorbind/) | Python package, input writers and command-line entry points |
| [benchmarks/](benchmarks/README.md) | Eight manifests, split identifiers, sources and training-overlap filters |
| [weights/](weights/README.md) | Five-fold MirrorBind-Aff checkpoint and SHA-256 |
| [results/](results/README.md) | Cohort summaries, paired tests, rankings and depth curves |

## Citation

The following bioRxiv citation template uses the manuscript title and author order. Add the DOI once assigned.

```bibtex
@article{wang2026mirrorbind,
  title = {All-atom biomolecular foundation models learn biological handedness, not 3D chirality},
  author = {Wang, Ding and Jin, Junru and Ma, Xuyang and Chen, Dingshuo and Qiao, Jianbo and Wei, Leyi and Wu, Shu and Liu, Qiang},
  journal = {bioRxiv},
  year = {2026}
}
```

GitHub software citation metadata is in [CITATION.cff](CITATION.cff).

## License

MirrorBind code is released under the [MIT License](LICENSE). Adapted portions of [Boltz](mirrorbind/LICENSE-Boltz) and [Protenix](mirrorbind/LICENSE-Protenix) retain their respective notices. Please credit the [original data sources](benchmarks/README.md) and follow their terms when reusing records or upstream checkpoints.
