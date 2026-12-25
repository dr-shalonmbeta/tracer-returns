"""Does a second flow path earn its extra parameters? Synthetic data only."""
import numpy as np

import tracer_returns as tr


def synthetic(paths, seed=0, noise=0.04, limit=0.1):
    t = np.arange(0, 301.0)
    injection = np.where(t < 2, 2e4, 0.0)                      # g/day
    production = 100 + 10 * np.sin(2 * np.pi * t / 90)         # m3/day
    index = np.arange(3, 300, 5)
    clean = tr.predict(t, paths, injection, production)[index]
    reading = clean + np.random.default_rng(seed).normal(0, noise, index.size)
    return dict(t=t, index=index, observed=reading, censored=reading < limit,
                injection_rate=injection, production_rate=production, detection_limit=limit)


if __name__ == "__main__":
    truth = [(0.25, 30.0, 20.0), (0.35, 120.0, 15.0)]
    data = synthetic(truth)
    print(f"{data['censored'].sum()} of {data['index'].size} readings below detection")
    for n in (1, 2):
        r = tr.fit(**data, n_paths=n)
        cv = tr.block_cross_validate(**data, n_paths=n)
        print(f"\n{n} path(s): AIC {r.aic:.1f}  BIC {r.bic:.1f}  held-out loglik {cv.sum():.1f}")
        for f, tau, pe in r.paths:
            print(f"  fraction {f:.3f}  mean transit {tau:.1f} d  Peclet {pe:.1f}")
    print("\ntruth:", truth)
