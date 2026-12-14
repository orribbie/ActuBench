# Contributing

## Add your motor

Models of other actuators are very welcome, including ones where the result was "plain friction is enough". Open a pull
request with:

- `configs/<motor>.json` and `models/<motor>.json`
- `data/<motor>/`, with the recordings gzipped (`gzip data/<motor>/*.json`)
- `out/<motor>/identify/report.md` copied to `docs/motors/<motor>.md`
- your driver in `actubench/drivers/`, if it's for a new brand

In the description, say how many units you tested, how you weighed the load, and anything odd you noticed. One unit is fine,
just say so.

## Change the code

```bash
pip install -e ".[plots]"
python tests/run_all.py --quick     # under a minute
python tests/run_all.py             # also refits known models, a few minutes
```

To try another friction effect, add a flag in `actubench/model.py`, use it in `actubench/sim.py`, and list it in
`actubench/identify.py`. Keep it only if it lowers the error on recordings left out of the fit.

Recorder changes need a test on the simulated motor, and please say in the pull request whether you ran them on a real one.
