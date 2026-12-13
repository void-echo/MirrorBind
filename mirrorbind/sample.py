"""Run PlasticReseat on a local Boltz YAML or Protenix v1 JSON input."""

import argparse
from pathlib import Path

VARIANTS = {
    "PlasticReseat": "plastic_reseat",
    "PlasticReseat-Sulfoxide": "plastic_reseat_sulfoxide",
    "PlasticReseat-Axial": "plastic_reseat_axial",
    "PlasticReseat-D-Rama": "plastic_reseat_d_rama",
}


def run_boltz(args):
    from boltz.main import cli

    from . import boltz

    if args.window:
        from .windows import potential_factory

        boltz.dv2.get_potentials = potential_factory(args.window)
    else:
        boltz.install_patch(VARIANTS[args.variant], crn_seed=args.seed)
    cli.main(
        args=[
            "predict",
            str(args.input),
            "--out_dir",
            str(args.out),
            "--cache",
            str(args.cache),
            "--accelerator",
            "gpu",
            "--devices",
            "1",
            "--recycling_steps",
            "3",
            "--sampling_steps",
            "200",
            "--diffusion_samples",
            "1",
            "--seed",
            str(args.seed),
            "--num_workers",
            "2",
            "--preprocessing-threads",
            "2",
            "--output_format",
            "mmcif",
            "--no_kernels",
            "--use_potentials",
        ],
        standalone_mode=False,
    )


def run_protenix(args):
    from runner.batch_inference import inference_jsons

    from . import protenix

    protenix.install_patch("plastic_reseat", per_complex_seed=args.seed)
    # Request native TFG geometry features for the replacement diffusion sampler.
    inference_jsons(
        json_file=str(args.input),
        out_dir=str(args.out),
        use_msa=args.use_msa,
        seeds=[args.seed],
        n_cycle=10,
        n_step=200,
        n_sample=1,
        dtype="bf16",
        model_name="protenix_base_default_v1.0.0",
        trimul_kernel=args.kernel,
        triatt_kernel=args.kernel,
        use_template=False,
        use_rna_msa=False,
        need_atom_confidence=False,
        use_tfg_guidance=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--backend", choices=("boltz", "protenix"), default="boltz")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--variant", choices=VARIANTS, default="PlasticReseat")
    mode.add_argument(
        "--window",
        choices=(
            "guards_only",
            "window_pre_anchor",
            "window_bifurcation",
            "window_late",
            "plastic_reseat_ref",
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache", type=Path, default=Path(".boltz"), help="Boltz cache")
    p.add_argument(
        "--kernel", choices=("torch", "cuequivariance"), default="torch", help="Protenix kernel"
    )
    p.add_argument("--use-msa", action="store_true", help="Enable Protenix MSA processing")
    args = p.parse_args()
    if args.backend == "protenix":
        if args.variant != "PlasticReseat" or args.window:
            p.error("The motif-specific variants and window ablations use Boltz-2.")
        run_protenix(args)
    else:
        run_boltz(args)


if __name__ == "__main__":
    main()
