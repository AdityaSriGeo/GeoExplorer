# Hamiltonian Monte Carlo (HMC) inversion

`HMC_Inversion.m` samples the posterior of porosity, clay and water saturation with HMC (Duane et al. 1987; Neal 2011).

- **Gradient:** exact, from the adjoint `FAVOGradient` in `../FAVO_Inversion`. It matches finite differences to 1e-6 and costs about two forward runs.
- **Mass matrix:** the Gauss-Newton Hessian at the MAP (as in Fichtner et al. 2019).
- **Steps:** a random number of leapfrog steps in [20, 40]; the step size adapts during burn-in only.

Run in MATLAB from this folder: `HMC_Inversion` (about 3 minutes).

## Checks on the example well

| | HMC (2000 iterations) | Random-walk Metropolis (120,000 iterations) |
|---|---|---|
| Median effective sample size | 128 of 1400 | 20 of 10,000 |
| Minimum effective sample size | 13 | 6 |
| Gas sand Sw (true 0.27) | 0.33 | – |
| Fizz-gas sand Sw (true 0.90) | 0.79 | – |
| Brine sand Sw (true 1.00) | 0.95 | – |
| P(Sw < 0.5) gas / fizz / brine | 0.99 / 0.00 / 0.00 | – |

Trajectories of 8–16 steps gave a median ESS of only 44, so the default uses 20–40.

These numbers were obtained with the earlier Sw prior (mean 0.7). Coverage, in the zone where Sw is not at its bound, should now be checked with the current default prior.
