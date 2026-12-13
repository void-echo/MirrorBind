# Reference results

These files contain aggregated measurements and selected per-pair values. Fractions are reported with denominators. A pair passes a joint test only if both members pass. Pooled counts treat each complex as one observation.

| File | What to compare |
| --- | --- |
| [Six architectures on Core-51](core51_six_architectures.json) | The native protocol uses five samples for Chai-1, three for RF3 and one each for Boltz-2, BoltzGen-1, OpenFold3 and Protenix-v1. The other protocol uses sample zero throughout. Each pair stores signed retention differences in eutomer-first order. The separate Boltz and Protenix sections report guided arms. |
| [Temporal-64](temporal64.json) | Anonymous three-model voting, RF3 and Boltz-2 validity. For default potentials versus sulfoxide-aware rescue, joint PoseBusters validity changes from 53/64 to 60/64 (paired *P* = 0.0654). The pooled comparison uses 112/128 versus 124/128 (*P* = 0.00418). |
| [Window shifts](window_shift_core51.json) | Five Boltz-2 arms on 51 pairs. The three shifted windows apply strong guidance over 105–139, 140–174 and 165–199, inclusive. The first two have a soft tail over 175–199. Comparators use only geometry guards or full guidance followed by the soft tail. The reference is a separate run from the Core-51 guided comparison. |
| [Motif-specific guidance](motifs.json) | Nine clinical axial cases, 21 D-peptide structures and the five temporal sulfoxide pairs. |
| [StereoCube-24](stereocube24_leaderboard.json) | Top-1, top-2, reciprocal rank and joint geometric validity. Bond-angle strain ranked the designated eutomer first in 15/24 series, including 13 with every isomer passing the five checks. |
| [MirrorBind-Aff](affinity.json) | Single-molecule pK and isolated chiral contribution on ChiralBench-150 and Temporal-140. |
| [FEP+](fep_plus.json) | Eight target series and 199 ligands. Compare centered results separately from raw pAff. The subset of 21 chiral ligands excludes the null-signal series, while the 57-ligand analysis includes it. |
| [Trunk-depth LoRA curve](trunk_depth_lora_curve.json) | Unguided default model and adaptations with 0, 16, 32 or 48 trainable Pairformer layers. The full adaptation includes the MSA module and input embedder. Rates are fractions averaged across complexes. RMSDs are medians in Å. |

Recompute the Core-51 vote with `python -m mirrorbind.chiraldrift`. To recover the strain curve directly from the archived pair measurements, run the following from the repository root.

```python
import json
from pathlib import Path
from statistics import median

data = json.loads(Path("results/window_shift_core51.json").read_text())
for arm, pairs in data["per_pair"].items():
    values = [r["dis_mmff"] for r in pairs.values()]
    print(arm, round(median(values), 1), "kcal/mol")
```
