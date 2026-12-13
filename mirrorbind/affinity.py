"""Predict pK and the chiral contribution for a single Boltz-2 complex."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from .features import build_allcenter_complex_graph
from .geometry import collate_geometry
from .model import (
    MirrorBindAff,
    collate_aff_inputs_batch,
    forward_affinity_module_batched,
    mw_correct_apv_tensor,
)

WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "mirrorbind_aff_weights_fp16.pt"


def load_ensemble(bundle_path: Path, base_aff1, base_aff2, device: str):
    """Restore the five trained folds in float32 on top of the frozen modules."""
    ck = torch.load(bundle_path, map_location="cpu", weights_only=True)
    ecfg = ck["cfg"]
    if len(ck["folds"]) != 5:
        raise ValueError("Expected five trained folds")
    models = []
    for fb in ck["folds"]:
        em = (
            MirrorBindAff(
                base_aff1,
                base_aff2,
                mode=ecfg["mode"],
                lora_r=int(ecfg["lora_r"]),
                lora_alpha=float(ecfg["lora_alpha"]),
                lora_dropout=0.0,
                lora_scope=ecfg.get("lora_scope", "top2"),
                hidden_dim=int(ecfg.get("hidden_dim", 24)),
                dropout=0.0,
                max_aux_scale=float(ecfg.get("max_aux_scale", 0.55)),
                use_pre_mlp_inj=bool(ecfg.get("use_pre_mlp_inj", True)),
                use_chiral_gate=bool(ecfg.get("use_chiral_gate", True)),
            )
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        sd = {k: v.float() for k, v in fb["trainable_state_dict_fp16"].items()}
        em.load_trainable_state_dict(sd)
        models.append((em, float(fb["mmff_med"]), list(fb["raw_to_hopt_coef"])))
    return models, ecfg, ck


@torch.no_grad()
def predict_e2e_exact_fp32(
    models,
    base_aff1,
    base_aff2,
    records: list[dict],
    aff_map: dict[str, dict],
    device: str,
    batch_size: int = 8,
    use_diast: bool = True,
    also_live_stock_fp32: bool = False,
) -> dict[str, dict]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    n = len(records)
    e2e_sum = np.zeros(n, dtype=np.float64)
    tr_sum = np.zeros(n, dtype=np.float64)
    chi_sum = np.zeros(n, dtype=np.float64)
    stk_cache = np.array(
        [float(aff_map[r["complex_id"]]["direct_s1_pAff"]) for r in records], dtype=np.float64
    )
    stk_live = np.zeros(n, dtype=np.float64)

    try:
        if also_live_stock_fp32:
            b1 = base_aff1.to(device=device, dtype=torch.float32).eval()
            b2 = base_aff2.to(device=device, dtype=torch.float32).eval()
            for i in range(0, n, batch_size):
                sub = records[i : i + batch_size]
                ab = collate_aff_inputs_batch(
                    [aff_map[r["complex_id"]] for r in sub], device, dtype=torch.float32
                )
                r1, _, _, _ = forward_affinity_module_batched(b1, ab, use_bf16_trunk=False)
                r2, _, _, _ = forward_affinity_module_batched(b2, ab, use_bf16_trunk=False)
                pk = 6.0 - mw_correct_apv_tensor(0.5 * (r1 + r2), ab["mw_val"])
                stk_live[i : i + len(sub)] = pk.float().cpu().numpy()
            b1.cpu()
            b2.cpu()

        for em, med, rc in models:
            for i in range(0, n, batch_size):
                sub = records[i : i + batch_size]
                gb = collate_geometry(
                    sub, device, mmff_fill_val=med, raw_to_hopt_coef=rc, use_diast_mmff=use_diast
                )
                ab = collate_aff_inputs_batch(
                    [aff_map[r["complex_id"]] for r in sub], device, dtype=torch.float32
                )
                out = em(ab, gb, use_bf16_trunk=False)
                e2e_sum[i : i + len(sub)] += out["pK_e2e"].float().cpu().numpy()
                tr_sum[i : i + len(sub)] += out["pK_trunk"].float().cpu().numpy()
                chi_sum[i : i + len(sub)] += out["f_chiral"].float().cpu().numpy()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    k = float(len(models))
    out_d = {}
    for i in range(n):
        row = {
            "pK_e2e": float(e2e_sum[i] / k),
            "pK_trunk": float(tr_sum[i] / k),
            "f_chiral": float(chi_sum[i] / k),
            "stock_s1": float(stk_cache[i]),
        }
        if also_live_stock_fp32:
            row["stock_live_fp32"] = float(stk_live[i])
        out_d[records[i]["complex_id"]] = row
    return out_d


def mw_correct_apv(raw_ens: float, mw_val: float, use_mw_corr: bool = True) -> float:
    if not use_mw_corr:
        return float(raw_ens)
    return float(1.03525938 * raw_ens - 0.59992683 * (mw_val**0.3) + 2.83288489)


def fold(yaml_path: Path, cache_dir: Path, out_dir: Path, seed: int):
    """Run a single default, potential-guided structure prediction and retain its confidence maps."""
    from rdkit import Chem

    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Manifest
    from boltz.data.write.writer import BoltzWriter
    from boltz.main import (
        Boltz2DiffusionParams,
        BoltzProcessedInput,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
        check_inputs,
        process_inputs,
    )
    from boltz.model.models.boltz2 import Boltz2
    from pytorch_lightning import Trainer, seed_everything

    out_dir.mkdir(parents=True, exist_ok=False)
    proc_dir = out_dir / "processed"
    seed_everything(seed)
    torch.set_float32_matmul_precision("highest")
    data_paths = check_inputs(yaml_path)
    ccd_path = cache_dir / "ccd.pkl"
    mol_dir = cache_dir / "mols"

    process_inputs(
        data=data_paths,
        out_dir=out_dir,
        ccd_path=ccd_path,
        mol_dir=mol_dir,
        use_msa_server=False,
        msa_server_url="https://api.colabfold.com",
        msa_pairing_strategy="greedy",
        boltz2=True,
        preprocessing_threads=1,
        max_msa_seqs=8192,
    )

    manifest = Manifest.load(proc_dir / "manifest.json")

    if len(manifest.records) != 1 or not manifest.records[0].affinity:
        raise ValueError("Expected one YAML complex with an affinity binder")
    filtered_manifest = manifest
    processed = BoltzProcessedInput(
        manifest=filtered_manifest,
        targets_dir=proc_dir / "structures",
        msa_dir=proc_dir / "msa",
        constraints_dir=(proc_dir / "constraints") if (proc_dir / "constraints").exists() else None,
        template_dir=(proc_dir / "templates") if (proc_dir / "templates").exists() else None,
        extra_mols_dir=(proc_dir / "mols") if (proc_dir / "mols").exists() else None,
    )

    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = 1.5
    pairformer_args = PairformerArgsV2()
    msa_args = MSAModuleArgs(
        subsample_msa=False,
        num_subsampled_msa=1024,
        use_paired_feature=True,
    )
    steering_args = BoltzSteeringParams()
    steering_args.fk_steering = True
    steering_args.physical_guidance_update = True

    predict_args = {
        "recycling_steps": 3,
        "sampling_steps": 200,
        "diffusion_samples": 1,
        "max_parallel_samples": 1,
        "write_confidence_summary": True,
        "write_full_pae": True,
        "write_full_pde": True,
    }

    pred_writer = BoltzWriter(
        data_dir=processed.targets_dir,
        output_dir=out_dir / "predictions",
        output_format="mmcif",
        boltz2=True,
        write_embeddings=False,
    )
    data_module = Boltz2InferenceDataModule(
        manifest=processed.manifest,
        target_dir=processed.targets_dir,
        msa_dir=processed.msa_dir,
        mol_dir=mol_dir,
        num_workers=0,
        constraints_dir=processed.constraints_dir,
        template_dir=processed.template_dir,
        extra_mols_dir=processed.extra_mols_dir,
        override_method=None,
    )
    model_module = Boltz2.load_from_checkpoint(
        cache_dir / "boltz2_conf.ckpt",
        strict=True,
        predict_args=predict_args,
        map_location="cpu",
        diffusion_process_args=asdict(diffusion_params),
        ema=False,
        use_kernels=False,
        pairformer_args=asdict(pairformer_args),
        msa_args=asdict(msa_args),
        steering_args=asdict(steering_args),
    )
    model_module.eval()

    trainer = Trainer(
        default_root_dir=out_dir,
        strategy="auto",
        logger=False,
        callbacks=[pred_writer],
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
    )
    trainer.predict(model_module, datamodule=data_module, return_predictions=False)
    return manifest.records[0]


def load_aff_model(cache_dir: Path):
    from boltz.main import (
        Boltz2DiffusionParams,
        BoltzSteeringParams,
        MSAModuleArgs,
        PairformerArgsV2,
    )
    from boltz.model.models.boltz2 import Boltz2

    dp = Boltz2DiffusionParams()
    dp.step_scale = 1.5
    pa = PairformerArgsV2()
    ma = MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1024, use_paired_feature=True)
    sa = BoltzSteeringParams()
    sa.fk_steering = False
    sa.physical_guidance_update = False
    sa.contact_guidance_update = False

    model = Boltz2.load_from_checkpoint(
        cache_dir / "boltz2_aff.ckpt",
        strict=True,
        predict_args={
            "recycling_steps": 5,
            "sampling_steps": 200,
            "diffusion_samples": 1,
            "max_parallel_samples": 1,
            "write_confidence_summary": False,
            "write_full_pae": False,
            "write_full_pde": False,
        },
        map_location="cpu",
        diffusion_process_args=asdict(dp),
        ema=False,
        pairformer_args=asdict(pa),
        msa_args=asdict(ma),
        steering_args=asdict(sa),
        affinity_mw_correction=True,
        use_kernels=False,
    )

    return model.eval().cuda()


def _read_head(module, feats, s_inputs, z, coords):
    """Capture the pair tensor and pooled embedding without changing Boltz source."""
    hidden = {}

    def capture(key):
        def save(module, inputs, output):
            hidden[key] = output.detach()

        return save

    handles = [
        module.pairformer_stack.register_forward_hook(capture("affinity_z_pair")),
        module.affinity_heads.affinity_out_mlp.register_forward_hook(capture("affinity_embed")),
    ]
    try:
        prediction = module(
            s_inputs=s_inputs, z=z, x_pred=coords, feats=feats, multiplicity=1, use_kernels=False
        )
    finally:
        for handle in handles:
            handle.remove()
    return extract_aff_module_outputs({**prediction, **hidden}, feats)


def extract_aff_module_outputs(out_dict: dict, feats: dict):
    g = out_dict.pop("affinity_embed")
    z_pair = out_dict.pop("affinity_z_pair")
    pad = feats["token_pad_mask"][0].bool()
    rec_mask = (feats["mol_type"][0] == 0) & pad
    lig_mask = feats["affinity_token_mask"][0].bool() & pad
    z0 = z_pair[0]
    lig_idx = torch.where(lig_mask)[0]
    rec_idx = torch.where(rec_mask)[0]
    if len(lig_idx) > 0 and len(rec_idx) > 0:
        z_lr = z0[lig_idx][:, rec_idx, :]
        z_rl = z0[rec_idx][:, lig_idx, :].transpose(0, 1)
        z_sym = 0.5 * (z_lr + z_rl)
        z_lig_cross = z_sym.mean(dim=1)
        z_lig_max = z_sym.amax(dim=1)
    else:
        dz = z0.shape[-1]
        z_lig_cross = torch.zeros((len(lig_idx), dz), device=z0.device, dtype=z0.dtype)
        z_lig_max = torch.zeros((len(lig_idx), dz), device=z0.device, dtype=z0.dtype)
    return {
        "g": g[0].detach().float().cpu().numpy().astype(np.float32),
        "z_lig_cross": z_lig_cross.detach().float().cpu().numpy().astype(np.float16),
        "z_lig_max": z_lig_max.detach().float().cpu().numpy().astype(np.float16),
        "pred_val": float(out_dict["affinity_pred_value"].detach().float().cpu().item()),
        "logits_bin": float(out_dict["affinity_logits_binary"].detach().float().cpu().item()),
    }


@torch.no_grad()
def extract_inputs(record, output: Path, cache_dir: Path, aff_model):
    """Recycle the affinity trunk on the original coordinates without a second diffusion pass."""
    from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
    from boltz.data.types import Manifest

    br = output
    recs = [record]
    num_workers = 0
    if not (br / "predictions" / record.id / f"pre_affinity_{record.id}.npz").is_file():
        raise FileNotFoundError("Missing Boltz structure output for affinity scoring")
    processed = br / "processed"
    dm = Boltz2InferenceDataModule(
        manifest=Manifest(records=recs),
        target_dir=br / "predictions",
        msa_dir=processed / "msa",
        mol_dir=cache_dir / "mols",
        num_workers=num_workers,
        constraints_dir=processed / "constraints" if (processed / "constraints").exists() else None,
        template_dir=processed / "templates" if (processed / "templates").exists() else None,
        extra_mols_dir=processed / "mols" if (processed / "mols").exists() else None,
        override_method="other",
        affinity=True,
    )
    dm.setup("predict")

    batch = next(iter(dm.predict_dataloader()))
    rec_id = batch["record"][0].id
    feats = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        s_inputs_trunk = aff_model.input_embedder(feats)
        s_init = aff_model.s_init(s_inputs_trunk)
        z_init = (
            aff_model.z_init_1(s_inputs_trunk)[:, :, None]
            + aff_model.z_init_2(s_inputs_trunk)[:, None, :]
        )
        z_init = z_init + aff_model.rel_pos(feats)
        z_init = z_init + aff_model.token_bonds(feats["token_bonds"].float())
        if aff_model.bond_type_feature:
            z_init = z_init + aff_model.token_bonds_type(feats["type_bonds"].long())
        z_init = z_init + aff_model.contact_conditioning(feats)

        s = torch.zeros_like(s_init)
        z = torch.zeros_like(z_init)
        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]

        for _ in range(6):  # recycling_steps=5 -> 6 passes
            s = s_init + aff_model.s_recycle(aff_model.s_norm(s))
            z = z_init + aff_model.z_recycle(aff_model.z_norm(z))
            if aff_model.use_templates:
                z = z + aff_model.template_module(z, feats, pair_mask, use_kernels=False)
            z = z + aff_model.msa_module(z, s_inputs_trunk, feats, use_kernels=False)
            s, z = aff_model.pairformer_module(s, z, mask=mask, pair_mask=pair_mask, use_kernels=False)

        pad = feats["token_pad_mask"][0].bool()
        rec_mask = (feats["mol_type"][0] == 0) & pad
        lig_mask = feats["affinity_token_mask"][0].bool() & pad
        cross_pair_mask = (
            lig_mask[:, None] * rec_mask[None, :]
            + rec_mask[:, None] * lig_mask[None, :]
            + lig_mask[:, None] * lig_mask[None, :]
        )
        z_affinity = z * cross_pair_mask[None, :, :, None]
        s_inputs_aff = aff_model.input_embedder(feats, affinity=True)

        s1_coords = feats["coords"]
        if s1_coords.ndim == 3:
            s1_coords = s1_coords[:, None, :, :]

        with torch.autocast("cuda", enabled=False):
            c1 = _read_head(aff_model.affinity_module1, feats, s_inputs_aff, z_affinity, s1_coords)
            c2 = _read_head(aff_model.affinity_module2, feats, s_inputs_aff, z_affinity, s1_coords)
        prob1 = float(1.0 / (1.0 + np.exp(-c1["logits_bin"])))
        prob2 = float(1.0 / (1.0 + np.exp(-c2["logits_bin"])))
        prob_ens = 0.5 * (prob1 + prob2)
        raw_ens = 0.5 * (c1["pred_val"] + c2["pred_val"])
        mw_raw = feats["affinity_mw"][0]
        mw_val = float(mw_raw.float().item()) if torch.is_tensor(mw_raw) else float(mw_raw)
        apv_mw = mw_correct_apv(raw_ens, mw_val, use_mw_corr=True)
        paff_s1 = float(6.0 - apv_mw)

        # Extract exact sparse bfloat16 AffinityModule cropped inputs
        valid_idx = torch.where(pad)[0]
        T = int(len(valid_idx))
        s_in_v = s_inputs_aff[0, valid_idx, :].to(torch.bfloat16).cpu()
        z_v = z_affinity[0][valid_idx][:, valid_idx, :]
        rec_v = torch.where(rec_mask[valid_idx])[0]
        lig_v = torch.where(lig_mask[valid_idx])[0]
        z_lr = z_v[lig_v[:, None], rec_v[None, :]].to(torch.bfloat16).cpu()
        z_rl = z_v[rec_v[:, None], lig_v[None, :]].to(torch.bfloat16).cpu()
        z_ll = z_v[lig_v[:, None], lig_v[None, :]].to(torch.bfloat16).cpu()
        x_repr = (
            torch.bmm(
                feats["token_to_rep_atom"].float(),
                s1_coords.reshape(1, -1, 3).float(),
            )[0, valid_idx]
            .float()
            .cpu()
        )

        aff_payload = {
            "complex_id": rec_id,
            "T": T,
            "s_inputs": s_in_v,
            "z_lr": z_lr,
            "z_rl": z_rl,
            "z_ll": z_ll,
            "x_pred_repr": x_repr,
            "rec_idx": rec_v.to(torch.int16).cpu(),
            "lig_idx": lig_v.to(torch.int16).cpu(),
            "mw_val": float(mw_val),
            "raw1": float(c1["pred_val"]),
            "raw2": float(c2["pred_val"]),
            "raw_ens": float(raw_ens),
            "logits1": float(c1["logits_bin"]),
            "logits2": float(c2["logits_bin"]),
            "apv_mw": float(apv_mw),
            "direct_s1_pAff": float(paff_s1),
            "direct_s1_prob": float(prob_ens),
        }

        tok_of_atom = feats["atom_to_token"][0].argmax(dim=-1)
        mask = lig_mask[tok_of_atom] & feats["atom_pad_mask"][0].bool()
        embeddings = dict(
            g1=c1["g"],
            g2=c2["g"],
            z1_lig_cross=c1["z_lig_cross"],
            z2_lig_cross=c2["z_lig_cross"],
            lig_coords_s1=s1_coords[0, 0][mask].float().cpu().numpy(),
            affinity_pred_value=apv_mw,
            affinity_probability_binary=prob_ens,
        )
    return aff_payload, embeddings


def predict(yaml_path: Path, cache: Path, output: Path, weights: Path = WEIGHTS, seed: int = 42):
    """Fold and score a protein with one SMILES ligand. Use a fresh output directory."""
    from boltz.main import download_boltz2

    spec = yaml.safe_load(yaml_path.read_text())
    ligands = [item["ligand"] for item in spec["sequences"] if "ligand" in item]
    if len(ligands) != 1 or not ligands[0].get("smiles"):
        raise ValueError("Supply one SMILES ligand")
    ligand = ligands[0]
    if not any(p.get("affinity", {}).get("binder") == ligand["id"] for p in spec.get("properties", [])):
        raise ValueError("Set properties.affinity.binder to the ligand chain")
    cache.mkdir(parents=True, exist_ok=True)
    download_boltz2(cache)
    rec = fold(yaml_path, cache, output, seed)
    base = load_aff_model(cache)
    payload, embeddings = extract_inputs(rec, output, cache, base)
    graph = build_allcenter_complex_graph(
        rec.id, ligand["smiles"], output / "predictions" / rec.id, embeddings, lig_chain=ligand["id"]
    )
    first, second = base.affinity_module1.cpu(), base.affinity_module2.cpu()
    del base
    ensemble, _, _ = load_ensemble(weights, first, second, "cuda")
    return predict_e2e_exact_fp32(ensemble, first, second, [graph], {rec.id: payload}, "cuda")[rec.id]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yaml", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--cache", type=Path, default=Path(".boltz"))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    scores = predict(args.yaml, args.cache, args.out, args.weights, args.seed)
    report = json.dumps(scores, allow_nan=False, indent=2)
    (args.out / "mirrorbind_aff.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
