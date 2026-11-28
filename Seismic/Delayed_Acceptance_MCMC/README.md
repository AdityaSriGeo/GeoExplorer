# Delayed-acceptance MCMC

`DAMCMC_Inversion.m` implements two-stage (delayed-acceptance) Metropolis-Hastings (Christen & Fox 2005).

1. **Screen:** a cheap coarse model tests each proposal.
2. **Check:** only proposals that pass are run through FAVOForward and accepted with a corrected ratio, so the chain samples the **exact** FAVO posterior.

| `coarseModel` | Coarse model |
|---|---|
| `'linearised'` (default) | First-order Taylor expansion of FAVOForward at the MAP: one matrix-vector product |
| `'AVO'` | AVOForward plus the constant FAVO−AVO offset at the MAP (Cui et al. 2011) |

The script also runs plain random-walk Metropolis for the same wall-clock time and reports the speed-up in effective samples per second.

## Result on the example well: no speed-up

| Coarse model | Step tuned to | Stage-2 acceptance | Speed-up vs plain RW |
|---|---|---|---|
| AVO | overall acceptance | 0.40 | 0.5× |
| AVO | stage-1 pass rate | 0.06 | 0.6× |
| Linearised | overall acceptance | 0.36 | 0.7× |
| Linearised | stage-1 pass rate | 0.05 | 0.9× |

Delayed acceptance pays off only when the coarse posterior closely tracks the fine one. Here it doesn't, for two reasons:

- **AVO** lacks the frequency dependence on Sw.
- **The linearisation** misses the non-Gaussian shape of the Sw posterior in logit space.

Most proposals that pass the screen are then rejected, and per-iteration overheads remain. The FAVO model is also only about 6× more expensive than AVO.

The sampler is still exact. Its posterior agrees with the other methods (gas sand Sw 0.38, fizz-gas 0.89, brine 0.99). It becomes worthwhile when the fine model is much more expensive than the coarse one, for example with `../Reflectivity_Method` as the fine model.
