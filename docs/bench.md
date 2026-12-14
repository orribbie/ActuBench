# The bench

The motor is bolted to the edge of a table with its axis horizontal. A printed arm hangs from the output
flange, and a weight plate is clamped to the tip with an M6 bolt. Angle 0 is the arm hanging straight down.

## Safety

**Read this before running anything in `bench/`. These scripts swing several kilograms.**

- **An abort drops the load.** When a limit trips, or you press Ctrl-C, the recorder cuts torque and the
  arm falls.
- **The end of a run can jerk.** The recorder drives the arm home with full damping, even if it is still moving.
- Bolt the bracket to the table. A clamp is not enough for the heavier plates.
- Keep everyone out of the swing plane, and keep a hand near the power switch.
- Set a current limit on the power supply. A falling arm pushes energy back into it, so use a battery or a
  supply that tolerates that.
- The scripts in this folder were tidied up for this repository after the data was recorded. They load and
  parse correctly but haven't been run on a motor since, so start with no plate attached.

## Parts

- Motor: Robstride RS03, RS06 or EL05
- Bracket and arm: [`hardware/`](../hardware) (100, 150 and 200 mm arms; 75, 110 and 150 mm for EL05)
- Plates: 0.25 to 5 lb. Weigh everything that moves with the plate, including bolt, nuts and washers.
- CAN: SocketCAN, or the Robstride USB adapter (`--iface robstride_adapter --channel /dev/ttyUSB0`)

The later RS06 recordings used a lighter arm of a different design that isn't included. Every recording
stores its arm's length and effective mass, so this doesn't affect the fits.

## Recording one load

From `bench/`, with `pip install -e "..[bench]"`:

```bash
# 1. Set the encoder zero. Do this once per arm mounting, with a heavy plate on.
python zero_pendulum.py --model rs06 --id 1 --mass 2.29 --arm-mass 0.0184 --length 0.10

# 2. Record the four motions at five gains (20 recordings).
python all_record.py --model rs06 --id 1 --mass 0.927 --arm-mass 0.0184 --length 0.10 \
    --tip-inertia 0.00074 --kd 0.62 --logdir ../data/rs06
```

- `--arm-mass` is the *effective* arm mass: `2 × arm weight × distance to its centre of mass ÷ length`.
- `--tip-inertia` is the plate's own inertia: `0.5 × mass × (outer radius² + inner radius²)`.
- `--kd` should grow with inertia. `kd = 2ζ√(40·J)` works, with ζ around 0.25 for RS06 and 0.4 for RS03.
  EL05 was recorded at a fixed kd of 0.3.

## Loads on the printed parts

Two printed weight mounts broke during this project: one with two 5 lb plates on a 100 mm arm, one with a single
5 lb plate at 150 mm. After that, every run was planned from a load estimate:

- force on the plate: `m·(g + ω²L)` at the bottom of the swing, where ω is the arm speed
- bending at the arm's root: about `L·m·(g·sin(q) + α·L)`, where α is the angular acceleration

The limits used were 70 N and 6 N·m. The fast chirp is by far the hardest on the hardware, because the
force grows with speed squared. It was skipped for the heavier plates on the 200 mm arm.
