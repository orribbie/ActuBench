# Released models

| File | Motor | Variant | Fitted on |
|---|---|---|---|
| `rs03.json` | Robstride RS03 | A5 | 117 recordings, 100 mm arm, 0 to 2.29 kg |
| `rs06.json` | Robstride RS06 | A6 | 164 recordings, 100 and 200 mm arms, 0 to 2.29 kg |
| `el05.json` | Robstride EL05 (EduLite 05) | A7 | 79 recordings, 75 mm arm, 0 to 0.584 kg |

`heldout/` holds the fits used for the results table. Each was fitted without the recordings it is
scored on, so use the three files above for simulation. The variants are defined in
[docs/model.md](../docs/model.md).

## In MuJoCo

| MuJoCo setting | Value |
|---|---|
| joint `armature` | `armature` |
| joint `damping` | `b` |
| joint `frictionloss` | `Fc`, plus the load term if the joint carries a steady load |
| position actuator `kp`, `kv` | your gains × torque scale (RS03 1.171, RS06 1.245, EL05 1.239). **Scale both.** |
| `forcerange` | the manufacturer's peak torque. Only one EL05 recording reached the drive's limit, so it isn't measured. |

MuJoCo's `frictionloss` is a single constant, so it can't express breakaway friction or friction that
grows with load. For those, compute the limit yourself with `actubench.actuator.Actuator` and apply it
through `qfrc_applied`, with `frictionloss` set to 0.

`actubench export --params models/rs03.json` writes a note with every value filled in.

## Parameters to leave behind

Some values describe the bench, not the motor:

- `delta[...]` is the encoder zero error of each arm mounting.
- `s[...]` is a length correction for one early RS06 arm. Its fitted value (0.81) absorbs other errors
  from that session and is not a real length.
- `foff` scales RS06 friction while torque is off. A robot under power never uses it.

Don't convert the drive's reported torque with the torque scale either. The reading is only meaningful
when the joint is nearly still.
