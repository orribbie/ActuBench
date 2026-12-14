# The bench

The motor is bolted to the edge of a table with its axis horizontal. A printed arm hangs from the output
flange, and a weight plate is clamped to the tip with an M6 bolt. Angle 0 is the arm hanging straight down.

## Safety

**Read this before recording anything. The recorder swings several kilograms.**

- **An abort drops the load.** When a limit trips, or you press Ctrl-C, the recorder cuts torque and the
  arm falls.
- **The end of a run can jerk.** The recorder drives the arm home with full damping, even if it is still moving.
- Bolt the bracket to the table. A clamp is not enough for the heavier plates.
- Keep everyone out of the swing plane, and keep a hand near the power switch.
- Set a current limit on the power supply. A falling arm pushes energy back into it, so use a battery or a
  supply that tolerates that.
- **The recorder is new.** On a simulated Robstride it sends exactly the same commands as the script that made
  the recordings here, but it hasn't run on a real motor yet. Start with no plate attached.

## Parts

- A motor with a drive that fits [these requirements](your-actuator.md#will-it-work-with-my-motor)
- Bracket and arm. [`hardware/`](../hardware) has ours for RS03, RS06 and EL05 (100, 150 and 200 mm arms; 75, 110 and 150 mm for EL05)
- Plates: 0.25 to 5 lb. Weigh everything that moves with the plate, including bolt, nuts and washers.
- For Robstride: SocketCAN, or the USB adapter (`--driver-arg iface=robstride_adapter --driver-arg channel=/dev/ttyUSB0`)

The later RS06 recordings used a lighter arm of a different design that isn't included. Every recording
stores its arm's length and effective mass, so this doesn't affect the fits.

## Measuring the load

- `--mass` is everything that moves with the plate: plate, bolt, nuts and washers.
- `--arm-mass` is the *effective* arm mass: `2 × arm weight × distance to its centre of mass ÷ length`. Balance the arm on
  an edge to find its centre of mass.
- `--tip-inertia` is the plate's own inertia: `0.5 × mass × (outer radius² + inner radius²)`.
- `--kd` should grow with inertia. `actubench plan` suggests `kd = 2ζ√(40·J)` with ζ = 0.3. We used about 0.25 for RS06, 0.4
  for RS03, and a fixed kd of 0.3 for EL05.

## Robstride example

```bash
actubench record --motor rs06 --driver robstride --driver-arg model=rs06 --driver-arg id=1 \
    --mass 0.927 --arm-mass 0.0184 --length 0.10 --tip-inertia 0.00074 --kd 0.62
```

`bench/zero_pendulum.py` stores the zero inside a Robstride motor, so `--zero` isn't needed afterwards.

## Loads on the printed parts

Two printed weight mounts broke during this project: one with two 5 lb plates on a 100 mm arm, one with a single
5 lb plate at 150 mm. After that, every run was planned from a load estimate:

- force on the plate: `m·(g + ω²L)` at the bottom of the swing, where ω is the arm speed
- bending at the arm's root: about `L·m·(g·sin(q) + α·L)`, where α is the angular acceleration

The limits used were 70 N and 6 N·m. The fast chirp is by far the hardest on the hardware, because the
force grows with speed squared. It was skipped for the heavier plates on the 200 mm arm.
