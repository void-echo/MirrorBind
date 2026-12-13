# MirrorBind-Aff checkpoint

[mirrorbind_aff_weights_fp16.pt](mirrorbind_aff_weights_fp16.pt) contains five folds trained on 992 stereoisomer pairs across 301 targets. Each fold includes 270 trainable tensors, the MMFF imputation median and the strain calibration coefficients. The learned tensors cover the rank-8 adapters, pocket encoder and readout. The frozen Boltz-2 base modules come from the separate official `boltz2_aff.ckpt`.

Run this from the repository root to verify and inspect the release on CPU.

```python
from hashlib import sha256
from pathlib import Path
import torch

path = Path("weights/mirrorbind_aff_weights_fp16.pt")
assert sha256(path.read_bytes()).hexdigest() == "0eb1e7738a140a5af5f2327b2d149e309a42883ae6ca33de3985a7a174c9d128"
bundle = torch.load(path, map_location="cpu", weights_only=True)
assert len(bundle["folds"]) == 5
for fold in bundle["folds"]:
    state = fold["trainable_state_dict_fp16"]
    assert len(state) == 270
    assert all(t.isfinite().all() for t in state.values())
print(bundle["n_pairs"], bundle["n_targets"])
```

For a [complete prediction](../README.md#2-mirrorbind-aff), use `python -m mirrorbind.affinity`. To load the ensemble on an existing Boltz-2 affinity model, pass its two affinity modules to the strict loader.

```python
from mirrorbind.affinity import WEIGHTS, load_ensemble

def restore(base, device="cuda"):
    models, config, _ = load_ensemble(WEIGHTS, base.affinity_module1, base.affinity_module2, device)
    return models  # (model, MMFF median, calibration coefficients) per fold
```

The release omits one unused training loss coefficient from the configuration. Its serialization differs from the source archive (SHA-256 `3f8d029a67f854bb5453dd6cdf30f04ec56c93522ee9e447f8800f0c4aee69d6`). All 1,350 tensors were checked against the source for equal shape, dtype and values.
