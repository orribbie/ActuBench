"""actubench -- actuator models for quasi-direct-drive motors, identified on a pendulum bench.

Modules: config (per-motor JSON), data (raw logs -> arrays), model (variants, parameter space,
params files), sim (batched simulator), compat (BAM-compat simulator), objective (batched /
multi-process evaluation), synth (synthetic logs for tests), and the command-line entry points
fit / evaluate / export / datainfo / bench. See README.md and MODEL.md.
"""
__version__ = "0.1.0"
