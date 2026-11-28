# Adaptive ES-MDA (Le, Emerick & Reynolds 2016)

`AdaptiveESMDA_Inversion.m` compares three methods, starting from the same prior ensemble of 500 members:

- **ES-MDA:** fixed number of assimilations (Na = 4), with alpha = 4.
- **ES-MDA-RS:** restricted step. Alpha is doubled until no parameter changes by more than 2 prior standard deviations.
- **ES-MDA-RLM:** regularising Levenberg-Marquardt criterion, with rho = 0.5.

Both adaptive methods end when sum(1/alpha) = 1.

## Checks on the example well

| | ES-MDA | ES-MDA-RS | ES-MDA-RLM |
|---|---|---|---|
| Steps | 4 | 7 | 9 |
| First alpha | 4 | 20,800 | 650 |
| Normalised member misfit | 2.09 | 2.65 | 1.63 |
| Gas sand Sw (true 0.27) | 0.33 | 0.32 | 0.34 |
| Fizz-gas sand Sw (true 0.90) | 0.85 | 0.85 | 0.85 |
| Sw coverage (away from bounds) | 0.93 | 0.95 | 0.95 |

The adaptive methods choose very large early inflation factors and then relax, as in Le et al. (2016), Figure 4.

**Conclusion:** on this mildly non-linear problem, all three give the same answer. Adaptive damping matters for strongly non-linear problems, such as history matching in the original paper.

Run time is under 1 minute.
