"""MirrorBind-Aff model and batched Boltz-2 affinity computations."""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import AllCenterSE3PocketEncoder


def mw_correct_apv_tensor(raw_ens: torch.Tensor, mw_val: torch.Tensor) -> torch.Tensor:
    return 1.03525938 * raw_ens - 0.59992683 * torch.pow(mw_val.clamp(min=1.0), 0.3) + 2.83288489


class ChiralGatedLoRALinear(nn.Module):
    """
    Zero-initialized rank-r LoRA wrapper around any `nn.Linear` inside Boltz-2's `AffinityModule`.
    Gated per sample by `gate_chiral in {0.0, 1.0}` so:
      - At initialization (`lora_B == 0`): identical to frozen default `boltz2_aff.ckpt`.
      - On achiral ligands (`gate_chiral == 0`): exact `0.000000` perturbation
      - Strictly elementwise on the feature dimension -> token-permutation equivariant
    """

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.scale = float(alpha) / float(max(1, r))
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self._gate: Optional[torch.Tensor] = None

    def set_gate(self, gate: Optional[torch.Tensor]):
        self._gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # Fast exact zero short-circuit when entire batch is achiral
        if self._gate is not None and not torch.is_grad_enabled():
            if float(self._gate.abs().max().item()) == 0.0:
                return base_out
        delta = (
            F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            * self.scale
        )
        if self._gate is not None:
            g = self._gate.to(dtype=delta.dtype, device=delta.device)
            B = g.shape[0]
            if delta.shape[0] != B:
                # Boltz-2 TriangleAttention flattens (B, T, ...) -> (B*T, ...) in exact row-major order
                assert delta.shape[0] % B == 0, f"Gate mismatch: delta.shape={tuple(delta.shape)}, B={B}"
                g = g.repeat_interleave(delta.shape[0] // B, dim=0)
            while g.ndim < delta.ndim:
                g = g.unsqueeze(-1)
            delta = delta * g
        return base_out + delta


def inject_chiral_lora(
    module: nn.Module,
    r: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_scope: str = "all",
) -> list[ChiralGatedLoRALinear]:
    """
    Replace target `nn.Linear` submodules inside an `AffinityModule` with `ChiralGatedLoRALinear`.
    Freezes all base parameters first.
    target_scope:
      - 'all':        z_linear, s_to_z_prod, pairwise_conditioner, pairformer_stack, affinity_heads
      - 'pairformer': pairformer_stack + affinity_heads
      - 'top2':       top 2 layers of pairformer_stack + affinity_heads (exact frozen-prefix caching)
      - 'heads_only': affinity_heads ONLY (ablation: frozen pairformer trunk)
    """
    for p in module.parameters():
        p.requires_grad_(False)

    n_pf_layers = len(module.pairformer_stack.layers) if hasattr(module, "pairformer_stack") else 0
    top2_start = max(0, n_pf_layers - 2)
    lora_layers: list[ChiralGatedLoRALinear] = []

    def should_wrap(full_name: str, mod: nn.Module) -> bool:
        if not isinstance(mod, nn.Linear):
            return False
        # Skip binary score/logits heads (we train affinity_pred_value)
        if "to_affinity_pred_score" in full_name or "to_affinity_logits_binary" in full_name:
            return False
        if target_scope == "heads_only":
            return full_name.startswith("affinity_heads.")
        if target_scope == "top2":
            if full_name.startswith("affinity_heads."):
                return True
            if full_name.startswith("pairformer_stack.layers."):
                parts = full_name.split(".")
                if len(parts) >= 3 and parts[2].isdigit():
                    return int(parts[2]) >= top2_start
            return False
        if target_scope == "pairformer":
            return full_name.startswith("pairformer_stack.") or full_name.startswith("affinity_heads.")
        # 'all'
        return True

    def recurse(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if should_wrap(full, child):
                wrapped = ChiralGatedLoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                setattr(parent, name, wrapped)
                lora_layers.append(wrapped)
            else:
                recurse(child, full)

    recurse(module)
    return lora_layers


def collate_aff_inputs_batch(
    aff_items: list[dict], device: str, dtype: torch.dtype = torch.bfloat16
) -> dict:
    """
    Collate sparse cached `AffinityModule` cropped inputs into a padded dense batch:
      - `s_inputs`:     (B, T_max, 384)
      - `z_affinity`:   (B, T_max, T_max, 128)  [exact zeros outside cross_pair_mask]
      - `x_pred_repr`:  (B, T_max, 3)
      - `pad_mask`:     (B, T_max)
      - `rec_mask`:     (B, T_max)
      - `lig_mask`:     (B, T_max)
      - `mw_val`:       (B,)
      - `stock_pAff`:   (B,)
    """
    B = len(aff_items)
    T_max = max(int(it["T"]) for it in aff_items)
    ds = int(aff_items[0]["s_inputs"].shape[-1])
    dz = int(aff_items[0]["z_lr"].shape[-1])

    s_inputs = torch.zeros((B, T_max, ds), dtype=dtype)
    z_aff = torch.zeros((B, T_max, T_max, dz), dtype=dtype)
    x_repr = torch.zeros((B, T_max, 3), dtype=torch.float32)
    pad_mask = torch.zeros((B, T_max), dtype=torch.float32)
    rec_mask = torch.zeros((B, T_max), dtype=torch.float32)
    lig_mask = torch.zeros((B, T_max), dtype=torch.float32)
    mw_val = torch.empty(B, dtype=torch.float32)
    stock_pAff = torch.empty(B, dtype=torch.float32)

    for i, it in enumerate(aff_items):
        T = int(it["T"])
        s_inputs[i, :T] = it["s_inputs"].to(dtype)
        x_repr[i, :T] = it["x_pred_repr"].float()
        pad_mask[i, :T] = 1.0

        r_idx = it["rec_idx"].long()
        l_idx = it["lig_idx"].long()
        rec_mask[i, r_idx] = 1.0
        lig_mask[i, l_idx] = 1.0

        z_aff[i, l_idx[:, None], r_idx[None, :]] = it["z_lr"].to(dtype)
        z_aff[i, r_idx[:, None], l_idx[None, :]] = it["z_rl"].to(dtype)
        z_aff[i, l_idx[:, None], l_idx[None, :]] = it["z_ll"].to(dtype)

        mw_val[i] = float(it["mw_val"])
        stock_pAff[i] = float(it["direct_s1_pAff"])

    return {
        "s_inputs": s_inputs.to(device, non_blocking=True),
        "z_affinity": z_aff.to(device, non_blocking=True),
        "x_pred_repr": x_repr.to(device, non_blocking=True),
        "pad_mask": pad_mask.to(device, non_blocking=True),
        "rec_mask": rec_mask.to(device, non_blocking=True),
        "lig_mask": lig_mask.to(device, non_blocking=True),
        "mw_val": mw_val.to(device, non_blocking=True),
        "stock_pAff": stock_pAff.to(device, non_blocking=True),
    }


@torch.no_grad()
def compute_affinity_prefix_batched(
    aff_mod: nn.Module,
    aff_batch: dict,
    n_prefix_layers: int,
    use_bf16_trunk: bool = True,
) -> torch.Tensor:
    """
    Exact frozen-prefix forward pass of `AffinityModule` through `z_linear`, `s_to_z_prod`,
    `distogram`, `pairwise_conditioner`, and the first `n_prefix_layers` of `pairformer_stack`.
    Returns dense `z_prefix` (B, T, T, 128) in bfloat16 for exact zero-approximation training
    acceleration when `lora_scope == 'top2'`.
    """
    s_in = aff_batch["s_inputs"]
    z_in = aff_batch["z_affinity"]
    x_repr = aff_batch["x_pred_repr"]
    rec_m = aff_batch["rec_mask"]
    lig_m = aff_batch["lig_mask"]
    cross_pair_mask = (
        lig_m[:, :, None] * rec_m[:, None, :]
        + rec_m[:, :, None] * lig_m[:, None, :]
        + lig_m[:, :, None] * lig_m[:, None, :]
    )
    amp_enabled = use_bf16_trunk and (s_in.device.type == "cuda") and (s_in.dtype != torch.float64)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        z = aff_mod.z_linear(aff_mod.z_norm(z_in))
        z = (
            z
            + aff_mod.s_to_z_prod_in1(s_in)[:, :, None, :]
            + aff_mod.s_to_z_prod_in2(s_in)[:, None, :, :]
        )
        d = torch.cdist(x_repr, x_repr)
        distogram = (d.unsqueeze(-1) > aff_mod.boundaries.to(d.dtype)).sum(dim=-1).long()
        distogram = aff_mod.dist_bin_pairwise_embed(distogram)
        z = z + aff_mod.pairwise_conditioner(z_trunk=z, token_rel_pos_feats=distogram)
        pm_z = cross_pair_mask.to(z.dtype)
        for li in range(n_prefix_layers):
            z = aff_mod.pairformer_stack.layers[li](z, pm_z, None, False)
    return z.to(torch.bfloat16)


def forward_affinity_module_batched(
    aff_mod: nn.Module,
    aff_batch: dict,
    coord_transform=None,
    use_bf16_trunk: bool = True,
    pre_mlp_delta_h: Optional[torch.Tensor] = None,
    z_prefix: Optional[torch.Tensor] = None,
    start_layer: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact batched differentiable forward pass of Boltz-2's `AffinityModule` (`affinity.py`),
    returning:
      - `pred_val_trunk`: (B,) raw affinity_pred_value BEFORE any pre-MLP chiral injection
      - `pred_val_inj`:   (B,) raw affinity_pred_value AFTER pre-MLP chiral injection (== trunk if None)
      - `h_embed`:        (B, 384) post-`affinity_out_mlp` embedding
      - `z_lig_mean`:     (B, 128) mean ligand-receptor cross-pair representation (token-perm-inv)
    """
    pad_m = aff_batch["pad_mask"]
    rec_m = aff_batch["rec_mask"]
    lig_m = aff_batch["lig_mask"]
    B, T = pad_m.shape

    cross_pair_mask = (
        lig_m[:, :, None] * rec_m[:, None, :]
        + rec_m[:, :, None] * lig_m[:, None, :]
        + lig_m[:, :, None] * lig_m[:, None, :]
    )  # (B, T, T)

    ref_dtype = z_prefix.dtype if z_prefix is not None else aff_batch["s_inputs"].dtype
    amp_enabled = use_bf16_trunk and (pad_m.device.type == "cuda") and (ref_dtype != torch.float64)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        if z_prefix is not None:
            z = z_prefix
        else:
            s_in = aff_batch["s_inputs"]
            z_in = aff_batch["z_affinity"]
            x_repr = aff_batch["x_pred_repr"]
            if coord_transform is not None:
                x_repr = coord_transform(x_repr)
            z = aff_mod.z_linear(aff_mod.z_norm(z_in))
            z = (
                z
                + aff_mod.s_to_z_prod_in1(s_in)[:, :, None, :]
                + aff_mod.s_to_z_prod_in2(s_in)[:, None, :, :]
            )
            # Pairwise distance distogram (exact O(3)/SO(3)-invariant & token-permutation-equivariant)
            d = torch.cdist(x_repr, x_repr)
            distogram = (d.unsqueeze(-1) > aff_mod.boundaries.to(d.dtype)).sum(dim=-1).long()
            distogram = aff_mod.dist_bin_pairwise_embed(distogram)
            z = z + aff_mod.pairwise_conditioner(z_trunk=z, token_rel_pos_feats=distogram)

        # Ensure gradient checkpointing works cleanly even if pairformer-only LoRA is used
        if aff_mod.training and not z.requires_grad:
            z = z.detach().requires_grad_(True)

        # Run PairformerNoSeq stack with chunk_size_tri_attn=None (fast for cropped T<=250
        # AND guarantees exact (B*T, ...) layout for per-sample chiral-gated LoRA)
        pm_z = cross_pair_mask.to(z.dtype)
        pstack = aff_mod.pairformer_stack
        for layer in pstack.layers[start_layer:]:
            if pstack.activation_checkpointing and pstack.training:
                z = torch.utils.checkpoint.checkpoint(layer, z, pm_z, None, False, use_reentrant=False)
            else:
                z = layer(z, pm_z, None, False)

    # Readout in exact full precision (matching Boltz2.forward autocast(enabled=False))
    out_dtype = torch.float64 if ref_dtype == torch.float64 else torch.float32
    z_f = z.to(out_dtype)
    eye = torch.eye(T, device=z_f.device, dtype=out_dtype).unsqueeze(0)
    cpm_nodiag = (cross_pair_mask.to(out_dtype) * (1.0 - eye)).unsqueeze(-1)  # (B, T, T, 1)
    g = torch.sum(z_f * cpm_nodiag, dim=(1, 2)) / (torch.sum(cpm_nodiag, dim=(1, 2)) + 1e-7)

    # Token-permutation-invariant ligand-receptor cross-pair mean embedding (B, 128)
    lr_mask = (lig_m[:, :, None] * rec_m[:, None, :]).to(out_dtype).unsqueeze(-1)
    z_sym = 0.5 * (z_f + z_f.transpose(1, 2))
    z_lig_mean = torch.sum(z_sym * lr_mask, dim=(1, 2)) / (torch.sum(lr_mask, dim=(1, 2)) + 1e-7)

    heads = aff_mod.affinity_heads
    h = heads.affinity_out_mlp(g)
    pred_trunk = heads.to_affinity_pred_value(h).reshape(B)
    if pre_mlp_delta_h is not None:
        pred_inj = heads.to_affinity_pred_value(h + pre_mlp_delta_h.to(h.dtype)).reshape(B)
    else:
        pred_inj = pred_trunk
    return pred_trunk, pred_inj, h, z_lig_mean


class MirrorBindAff(nn.Module):
    """
    Couple both Boltz-2 affinity modules with chiral-gated LoRA, pocket geometry and strain.
    """

    def __init__(
        self,
        aff_module1: nn.Module,
        aff_module2: nn.Module,
        mode: str = "e2e_coupled",
        lora_r: int = 16,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        lora_scope: str = "all",
        hidden_dim: int = 24,
        dropout: float = 0.25,
        max_aux_scale: float = 0.55,
        use_pre_mlp_inj: bool = True,
        use_chiral_gate: bool = True,
    ):
        super().__init__()
        assert mode in ("trunk_lora_only", "e2e_heads_only", "e2e_coupled")
        self.mode = mode
        self.use_pre_mlp_inj = use_pre_mlp_inj and (mode != "trunk_lora_only")
        self.use_chiral_gate = use_chiral_gate
        self.max_aux_scale = max_aux_scale

        # Deep-copy pretrained Boltz-2 AffinityModule weights so each fold starts cleanly from boltz2_aff.ckpt
        self.aff1 = copy.deepcopy(aff_module1)
        self.aff2 = copy.deepcopy(aff_module2)
        self.aff1.return_embeddings = False
        self.aff2.return_embeddings = False

        # Enable activation checkpointing on both PairformerNoSeq stacks for low VRAM,
        # and disable stochastic trunk dropout (0.25 -> 0.0) so stereoisomer pairs (A, B)
        # suffer zero Monte Carlo dropout variance during pairwise trunk-denoising training
        self.aff1.pairformer_stack.activation_checkpointing = True
        self.aff2.pairformer_stack.activation_checkpointing = True
        for layer in list(self.aff1.pairformer_stack.layers) + list(self.aff2.pairformer_stack.layers):
            layer.dropout = 0.0

        scope = "heads_only" if mode == "e2e_heads_only" else lora_scope
        self.lora_layers: list[ChiralGatedLoRALinear] = []
        self.lora_layers.extend(
            inject_chiral_lora(
                self.aff1, r=lora_r, alpha=lora_alpha, dropout=lora_dropout, target_scope=scope
            )
        )
        self.lora_layers.extend(
            inject_chiral_lora(
                self.aff2, r=lora_r, alpha=lora_alpha, dropout=lora_dropout, target_scope=scope
            )
        )

        if mode != "trunk_lora_only":
            self.geom_encoder = AllCenterSE3PocketEncoder(
                mode="full", hidden_dim=hidden_dim, n_rbf=12, dropout=dropout
            )
            g_out = self.geom_encoder.geom_out_dim
            strain_dim = self.geom_encoder.strain_dim  # 12

            # Pre-MLP chiral injection directly into AffinityHeads' 384-d embeddings (zero-init)
            if self.use_pre_mlp_inj:
                inj_in = g_out + strain_dim + 6
                self.inj_norm = nn.LayerNorm(inj_in)
                self.inj_proj = nn.Sequential(
                    nn.Linear(inj_in, 64),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                )
                self.inj_to_h1 = nn.Linear(64, 384)
                self.inj_to_h2 = nn.Linear(64, 384)
                nn.init.zeros_(self.inj_to_h1.weight)
                nn.init.zeros_(self.inj_to_h1.bias)
                nn.init.zeros_(self.inj_to_h2.weight)
                nn.init.zeros_(self.inj_to_h2.bias)

            # Live trunk-coupled monotonic physical strain + SE(3) residual head
            self.g_proj = nn.Sequential(nn.Linear(768, 4, bias=False), nn.Tanh())
            self.zm_proj = nn.Sequential(nn.Linear(256, 4, bias=False), nn.Tanh())

            init_strain = [
                -2.0,
                -2.2,
                -2.2,
                -1.8,
                -2.2,
                -2.2,
                -2.4,
                -2.4,
                -3.0,
                -2.0,
                -1.8,
                -1.5,
                -3.0,
                -3.0,
            ]
            self.mono_raw_w = nn.Parameter(torch.tensor(init_strain, dtype=torch.float32))
            self.phys_ctx_net = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 1))
            nn.init.zeros_(self.phys_ctx_net[-1].weight)
            nn.init.zeros_(self.phys_ctx_net[-1].bias)

            aux_in = g_out + 8 + 4
            self.aux_norm = nn.LayerNorm(aux_in)
            self.aux_head = nn.Sequential(
                nn.Linear(aux_in, hidden_dim),
                nn.SiLU(),
                nn.Dropout(max(dropout, 0.30)),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.normal_(self.aux_head[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.aux_head[-1].bias)
            self.aux_scale_logit = nn.Parameter(torch.tensor(-0.4))

    def _set_lora_gate(self, gate: torch.Tensor):
        for layer in self.lora_layers:
            layer.set_gate(gate)

    def _pool_center_context(self, geom_batch: dict):
        cm_f = geom_batch["center_mask"].to(geom_batch["centers_ideal"].dtype)
        denom = cm_f.sum(dim=1).clamp(min=1.0)
        bur_mean = (geom_batch["centers_ideal"][:, :, 8] * cm_f).sum(dim=1) / denom
        poc_mean = (geom_batch["centers_ideal"][:, :, 9] * cm_f).sum(dim=1) / denom
        sasa_mean = (geom_batch["centers_conf"][:, :, 2] * cm_f).sum(dim=1) / denom
        ipae_max = (geom_batch["centers_conf"][:, :, 0] * cm_f).amax(dim=1)
        plddt_min = (
            geom_batch["centers_conf"][:, :, 1].masked_fill(~geom_batch["center_mask"], 1.0).amin(dim=1)
        )
        return (
            torch.stack([bur_mean, sasa_mean, poc_mean], dim=-1),
            torch.stack(
                [
                    geom_batch["conf_vec"][:, 0].clamp(0.0, 1.0),
                    geom_batch["conf_vec"][:, 1].clamp(0.0, 1.0),
                    (ipae_max / 10.0).clamp(0.0, 2.0),
                    plddt_min.clamp(0.0, 1.0),
                ],
                dim=-1,
            ),
        )

    def lora_parameters(self):
        params = []
        for layer in self.lora_layers:
            params.extend([layer.lora_A, layer.lora_B])
        return params

    def extract_trainable_state_dict(self) -> dict:
        """Compact checkpoint containing ONLY trainable parameters (LoRA + SE(3)/hopt head, ~3 MB)."""
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd: dict):
        own_trainable = {k: p for k, p in self.named_parameters() if p.requires_grad}
        missing = sorted(set(own_trainable.keys()) - set(sd.keys()))
        unexpected = sorted(set(sd.keys()) - set(own_trainable.keys()))
        if missing or unexpected:
            raise RuntimeError(
                f"Trainable state_dict key mismatch: missing={missing[:5]} ({len(missing)}), "
                f"unexpected={unexpected[:5]} ({len(unexpected)})"
            )
        for k, v in sd.items():
            if v.shape != own_trainable[k].shape:
                raise ValueError(f"Invalid shape for {k}")
            own_trainable[k].data.copy_(v.to(own_trainable[k].device, dtype=own_trainable[k].dtype))

    def forward(
        self,
        aff_batch: dict,
        geom_batch: dict,
        coord_transform=None,
        use_bf16_trunk: bool = True,
    ) -> dict[str, torch.Tensor]:
        gate_chiral = (
            geom_batch["is_chiral"] if self.use_chiral_gate else torch.ones_like(geom_batch["is_chiral"])
        )
        # Store detached gate so activation_checkpointing backward recomputation sees exact gate
        self._set_lora_gate(gate_chiral.detach())

        delta_h1, delta_h2 = None, None
        geom_feat, phys_sc, conf_def, act_gate = None, None, None, None
        bur_ctx, conf_summary = None, None

        if self.mode != "trunk_lora_only":
            geom_feat, (phys_sc, conf_def), act_gate = self.geom_encoder(
                geom_batch, coord_transform=coord_transform
            )
            bur_ctx, conf_summary = self._pool_center_context(geom_batch)
            if self.use_pre_mlp_inj:
                inj_in = self.inj_norm(torch.cat([geom_feat, phys_sc, conf_def, conf_summary], dim=-1))
                inj_h = self.inj_proj(inj_in)
                gc = gate_chiral.unsqueeze(-1)
                delta_h1 = gc * self.inj_to_h1(inj_h)
                delta_h2 = gc * self.inj_to_h2(inj_h)

        raw1_tr, raw1_inj, h1, z1_lm = forward_affinity_module_batched(
            self.aff1,
            aff_batch,
            coord_transform=coord_transform,
            use_bf16_trunk=use_bf16_trunk,
            pre_mlp_delta_h=delta_h1,
            z_prefix=aff_batch.get("z1_prefix", None),
            start_layer=int(aff_batch.get("start_layer1", 0)),
        )
        raw2_tr, raw2_inj, h2, z2_lm = forward_affinity_module_batched(
            self.aff2,
            aff_batch,
            coord_transform=coord_transform,
            use_bf16_trunk=use_bf16_trunk,
            pre_mlp_delta_h=delta_h2,
            z_prefix=aff_batch.get("z2_prefix", None),
            start_layer=int(aff_batch.get("start_layer2", 0)),
        )

        mw = aff_batch["mw_val"].to(raw1_tr.dtype)
        pK_trunk = 6.0 - mw_correct_apv_tensor(0.5 * (raw1_tr + raw2_tr), mw)
        pK_aff_inj = 6.0 - mw_correct_apv_tensor(0.5 * (raw1_inj + raw2_inj), mw)

        if self.mode == "trunk_lora_only":
            return {
                "pK_e2e": pK_trunk,
                "pK_trunk": pK_trunk,
                "pK_aff_inj": pK_trunk,
                "f_chiral": pK_trunk - aff_batch["stock_pAff"].to(pK_trunk.dtype),
                "f_phys": torch.zeros_like(pK_trunk),
            }

        # Live trunk-coupled physical strain + SE(3) readout
        g_ft = torch.cat([h1, h2], dim=-1)
        z_lm_ft = torch.cat([z1_lm, z2_lm], dim=-1)
        h_g = self.g_proj(F.normalize(g_ft, dim=-1))
        h_zm = self.zm_proj(F.normalize(z_lm_ft, dim=-1))
        z_ctx = torch.cat([h_g, h_zm], dim=-1)

        is_multi = (geom_batch["n_chiral"] > 1.5).to(z_ctx.dtype).unsqueeze(-1)
        ctx_in = torch.cat([bur_ctx, conf_summary, is_multi], dim=-1)
        ctx_mod = 0.60 + 0.85 * torch.sigmoid(self.phys_ctx_net(ctx_in)).squeeze(-1)

        mono_feats = torch.cat([phys_sc, conf_def], dim=-1)
        w_pos = F.softplus(self.mono_raw_w)
        strain_penalty = -ctx_mod * (mono_feats @ w_pos)

        eff_gate = torch.tanh(0.9 * act_gate + 0.35 * conf_def[:, 0] + 0.25 * conf_def[:, 1])
        aux_in = self.aux_norm(torch.cat([geom_feat, z_ctx, conf_summary], dim=-1))
        aux_scale = self.max_aux_scale * torch.sigmoid(self.aux_scale_logit)
        se3_aux = 1.6 * torch.tanh(self.aux_head(aux_in).squeeze(-1) / 1.6) * aux_scale
        f_phys = gate_chiral * (strain_penalty + eff_gate * se3_aux)

        pK_e2e = pK_aff_inj + f_phys
        f_chiral = (pK_aff_inj - pK_trunk) + f_phys
        return {
            "pK_e2e": pK_e2e,
            "pK_trunk": pK_trunk,
            "pK_aff_inj": pK_aff_inj,
            "f_chiral": f_chiral,
            "f_phys": f_phys,
        }
