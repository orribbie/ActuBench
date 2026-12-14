"""actubench <command> ...

  demo       try the whole procedure on a pretend motor, no hardware needed

  new        start a motor: config, data folder, driver template
  plan       choose weights, arm lengths and damping, and see the loads they cause
  record     record the motions, or a slow sweep, through a driver
  import     bring in recordings made with your own software
  scale      work out the torque scale and encoder zero from slow sweeps
  check      look for wrong signs, wrong units and missing data
  identify   choose the friction model, fit it, test it, write a report

  fit        one fit with the settings you choose
  evaluate   detailed scores for one model
  export     values for MuJoCo and other simulators
  info       list the recordings and how they are grouped

Add --help after a command for details. Start with docs/your-actuator.md.
"""

import importlib
import sys

COMMANDS = dict(demo="demo", new="new", plan="plan", record="record", scale="scale", check="check", identify="identify",
                fit="fit", evaluate="evaluate", export="export", info="datainfo", **{"import": "importer"})


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return 0
    if argv[0] not in COMMANDS:
        print(f"unknown command '{argv[0]}'\n\n{__doc__.strip()}", file=sys.stderr)
        return 2
    try:
        importlib.import_module(f"actubench.{COMMANDS[argv[0]]}").main(argv[1:])
    except FileNotFoundError as e:
        if "logs in" not in str(e):
            raise
        print(f"no recordings in {str(e).split('logs in ')[1]}\nMake some with `actubench record`, or bring your own "
              "with `actubench import`.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
