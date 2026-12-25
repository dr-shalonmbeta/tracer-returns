# tracer-returns

Fits one or two parallel flow paths to tracer concentrations measured at a production well, and tests whether the second path is justified.

## What it does

- Convolves an advection-dispersion transit-time density with any injection history
- Converts between concentration and mass using a time-varying production rate
- Treats readings below the detection limit as censored, not as zero
- Compares models by AIC, BIC and prediction of withheld sampling periods

## Example output

Synthetic data with two known paths:

```
16 of 60 readings below detection

1 path(s): AIC 92.5  BIC 100.8  held-out loglik -317.6
  fraction 0.562  mean transit 90.9 d  Peclet 1.8

2 path(s): AIC -150.1  BIC -135.4  held-out loglik 19.0
  fraction 0.251  mean transit 30.0 d  Peclet 20.2
  fraction 0.347  mean transit 120.5 d  Peclet 15.4

truth: [(0.25, 30.0, 20.0), (0.35, 120.0, 15.0)]
```

## Limits

- Withholding a period that contains a whole peak removes the evidence for that path, so held-out scores depend on block length.
- Paths share no mass exchange, and noise is Gaussian with constant variance.
- All data here are synthetic. No field data are included.

## Install and run

```bash
python -m pip install -e ".[dev]"
pytest
python examples/one_or_two_paths.py
```

## Licence

MIT
