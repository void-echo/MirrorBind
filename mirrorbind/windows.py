"""Fixed 200-step Boltz-2 ablation schedules, using the unmodified sampling loop."""

from boltz.model.potentials.schedules import (
    ExponentialInterpolation,
    ParameterSchedule,
    PiecewiseStepFunction,
)

from .boltz import (
    ChiralAtomPotential,
    ConnectionsPotential,
    PlanarBondPotential,
    SmoothL2PoseBustersPotential,
    SmoothL2VDWOverlapPotential,
    StereoBondPotential,
    SymmetricChainCOMPotential,
)

ARMS = ("guards_only", "window_pre_anchor", "window_bifurcation", "window_late", "plastic_reseat_ref")


def potential_factory(arm):
    class ExactStepWindowSchedule(ParameterSchedule):
        """Exact integer-step schedule over s in [0, 199] (steering_t = 1 - s / 200)."""

        def __init__(
            self,
            strong_lo: int,
            strong_hi: int,
            val_strong: float,
            soft_lo: int,
            soft_hi: int,
            val_soft: float,
            val_off: float = 0.0,
            n_steps: int = 200,
        ):
            self.strong_lo = strong_lo
            self.strong_hi = strong_hi
            self.val_strong = float(val_strong)
            self.soft_lo = soft_lo
            self.soft_hi = soft_hi
            self.val_soft = float(val_soft)
            self.val_off = float(val_off)
            self.n_steps = int(n_steps)

        def compute(self, t):
            s = int(round((1.0 - float(t)) * self.n_steps))
            if self.strong_lo <= s <= self.strong_hi:
                return self.val_strong
            if self.soft_lo <= s <= self.soft_hi:
                return self.val_soft
            return self.val_off

    # Build arm-specific chiral schedule and unit-test all 200 steps before inference
    if arm == "guards_only":
        w_sched = ExactStepWindowSchedule(-1, -1, 0.0, -1, -1, 0.0, 0.0)
        r_sched = ExactStepWindowSchedule(-1, -1, 0.0, -1, -1, 0.0, 0.0)
        b_sched = ExactStepWindowSchedule(-1, -1, 0.56, -1, -1, 0.35, 0.56)
        exp_strong, exp_soft = 0, 0
    elif arm == "window_pre_anchor":
        w_sched = ExactStepWindowSchedule(105, 139, 0.18, 175, 199, 0.05, 0.0)
        r_sched = ExactStepWindowSchedule(105, 139, 2.0, 175, 199, 0.5, 0.0)
        b_sched = ExactStepWindowSchedule(105, 139, 0.56, 175, 199, 0.35, 0.56)
        exp_strong, exp_soft = 35, 25
    elif arm == "window_bifurcation":
        w_sched = ExactStepWindowSchedule(140, 174, 0.18, 175, 199, 0.05, 0.0)
        r_sched = ExactStepWindowSchedule(140, 174, 2.0, 175, 199, 0.5, 0.0)
        b_sched = ExactStepWindowSchedule(140, 174, 0.56, 175, 199, 0.35, 0.56)
        exp_strong, exp_soft = 35, 25
    elif arm == "window_late":
        w_sched = ExactStepWindowSchedule(165, 199, 0.18, -1, -1, 0.0, 0.0)
        r_sched = ExactStepWindowSchedule(165, 199, 2.0, -1, -1, 0.0, 0.0)
        b_sched = ExactStepWindowSchedule(165, 199, 0.56, -1, -1, 0.35, 0.56)
        exp_strong, exp_soft = 35, 0
    elif arm == "plastic_reseat_ref":
        w_sched = ExactStepWindowSchedule(0, 174, 0.18, 175, 199, 0.05, 0.0)
        r_sched = ExactStepWindowSchedule(0, 174, 2.0, 175, 199, 0.5, 0.0)
        b_sched = ExactStepWindowSchedule(0, 174, 0.56, 175, 199, 0.35, 0.56)
        exp_strong, exp_soft = 175, 25
    else:
        raise ValueError(arm)

    # Assert exact step counts across s=0..199
    n_strong = sum(abs(w_sched.compute(1.0 - s / 200.0) - 0.18) < 1e-9 for s in range(200))
    n_soft = sum(abs(w_sched.compute(1.0 - s / 200.0) - 0.05) < 1e-9 for s in range(200))
    assert n_strong == exp_strong and n_soft == exp_soft, f"{arm}: got strong={n_strong}, soft={n_soft}"

    def build_arm_potentials(steering_args=None, boltz2=True):
        pots = [
            SymmetricChainCOMPotential(
                parameters={
                    "guidance_interval": 4,
                    "guidance_weight": 0.5,
                    "resampling_weight": 0.5,
                    "buffer": ExponentialInterpolation(start=1.0, end=5.0, alpha=-2.0),
                }
            ),
            SmoothL2VDWOverlapPotential(
                parameters={
                    "guidance_interval": 2,
                    "guidance_weight": PiecewiseStepFunction(thresholds=[0.50], values=[0.15, 0.0]),
                    "resampling_weight": PiecewiseStepFunction(thresholds=[0.50], values=[1.0, 0.0]),
                    "buffer": 0.15,
                }
            ),
            ConnectionsPotential(
                parameters={
                    "guidance_interval": 1,
                    "guidance_weight": 0.15,
                    "resampling_weight": 1.0,
                    "buffer": 2.0,
                }
            ),
            SmoothL2PoseBustersPotential(
                parameters={
                    "guidance_interval": 1,
                    "guidance_weight": PiecewiseStepFunction(thresholds=[0.13], values=[0.22, 0.16]),
                    "resampling_weight": 2.0,
                    "bond_buffer": 0.02,
                    "angle_buffer": 0.02,
                    "clash_buffer": 0.05,
                }
            ),
            StereoBondPotential(
                parameters={
                    "guidance_interval": 1,
                    "guidance_weight": 0.05,
                    "resampling_weight": 1.0,
                    "buffer": 0.52360,
                }
            ),
            PlanarBondPotential(
                parameters={
                    "guidance_interval": 1,
                    "guidance_weight": 0.05,
                    "resampling_weight": 1.0,
                    "buffer": 0.26180,
                }
            ),
        ]
        if arm != "guards_only":
            pots.append(
                ChiralAtomPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": w_sched,
                        "resampling_weight": r_sched,
                        "buffer": b_sched,
                    }
                )
            )
        return pots

    return build_arm_potentials
