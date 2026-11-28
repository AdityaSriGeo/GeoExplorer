# Hierarchical inversion: petrophysics + patch-size parameter + noise level

`Hierarchical_Inversion.m` also estimates:
- the relaxation frequency **fc** of the patchy-saturation model (set by patch size, permeability and viscosity), and
- the **noise level** sigma.

**Sampler:** Metropolis-within-Gibbs.
1. Petrophysics and log fc are updated together with HMC, because fc and Sw are strongly correlated.
2. sigma² is drawn exactly from its inverse-gamma conditional.

**Prior on fc:** centred at 20 Hz, deliberately away from the true 40 Hz used to make the data.

## Checks on the example well

| Quantity | True | Posterior median | 90% interval |
|---|---|---|---|
| fc | 40 Hz | 31 Hz | 22–44 Hz (prior 4–104 Hz) |
| Noise std | 0.0020 | 0.0020 | 0.0019–0.0021 |
| Gas sand Sw | 0.27 | 0.36 | 0.22–0.51 |
| Fizz-gas sand Sw | 0.90 | 0.88 | 0.80–0.93 |

- **Coverage:** Sw away from the bounds has 0.95 coverage.
- **Mixing:** the ESS of fc is 82 in 1100 iterations. An earlier version that updated fc on its own gave an ESS of 3 and an interval that missed the truth, which is why fc is now updated jointly.
- **Interpretation:** the data move fc from the prior towards the truth, but one well constrains it only moderately.

Run time is about 10 minutes.
