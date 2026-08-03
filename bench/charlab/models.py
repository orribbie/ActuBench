"""Static per-model data that must live in code (command scaling is safety-
critical: a wrong t_max mis-scales every torque command).

Values from the vendor manuals (section 1 + 4.1.2).
Per-test knobs (amplitudes, durations, PSU current limits) live in the YAML
configs; hard ceilings live here and in configs/models/*.yaml -- the runner
takes the MINIMUM of the two.
"""
from dataclasses import dataclass

TWO_PI = 6.283185307179586


@dataclass(frozen=True)
class Scaling:
    p_max: float   # rad      (type-1/2 position field: +/- p_max)
    v_max: float   # rad/s    (velocity field)
    t_max: float   # Nm       (torque field)
    kp_max: float  # type-1 Kp field full-scale
    kd_max: float  # type-1 Kd field full-scale


@dataclass(frozen=True)
class ModelSpec:
    name: str
    scaling: Scaling
    torque_rated: float      # Nm (continuous w/ vendor heatsink)
    torque_peak: float       # Nm
    i_rated_apk: float       # rated phase current, A peak
    i_max_apk: float         # max phase current, A peak
    kt_out: float            # Nm/Arms, output side (manual; T1 refines)
    no_load_speed: float     # rad/s @48V
    gear: float              # reduction
    winding_limit_c: float   # firmware protection temperature


MODELS = {
    "el05": ModelSpec(
        name="el05",
        # !! t_max ambiguity: frame table says +/-6 Nm, vendor sample code says
        # +/-5.5 Nm. 6.0 is used here; T0/T1 resolves it. If measurement says
        # 5.5, change THIS value and re-run any EL05 test that commanded torque.
        scaling=Scaling(p_max=4 * 3.141592653589793, v_max=50.0, t_max=6.0,
                        kp_max=500.0, kd_max=5.0),
        torque_rated=1.8, torque_peak=6.0,
        i_rated_apk=2.6, i_max_apk=11.0, kt_out=0.94,
        no_load_speed=430 * TWO_PI / 60,  # 45.0 rad/s
        gear=9.0, winding_limit_c=135.0,
    ),
    "rs06": ModelSpec(
        name="rs06",
        scaling=Scaling(p_max=4 * 3.141592653589793, v_max=50.0, t_max=36.0,
                        kp_max=5000.0, kd_max=100.0),
        torque_rated=11.0, torque_peak=36.0,
        i_rated_apk=14.3, i_max_apk=57.0, kt_out=1.09,
        no_load_speed=480 * TWO_PI / 60,  # 50.3 rad/s
        gear=9.0, winding_limit_c=145.0,
    ),
    "rs03": ModelSpec(
        name="rs03",
        scaling=Scaling(p_max=4 * 3.141592653589793, v_max=20.0, t_max=60.0,
                        kp_max=5000.0, kd_max=100.0),
        torque_rated=20.0, torque_peak=60.0,
        i_rated_apk=13.0, i_max_apk=43.0,
        kt_out=2.36,  # !! manual-internal inconsistency (rated t/i implies 2.18); T1 resolves
        no_load_speed=200 * TWO_PI / 60,  # 20.9 rad/s
        gear=9.0, winding_limit_c=145.0,
    ),
}
