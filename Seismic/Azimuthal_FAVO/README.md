# Azimuthal FAVO forward model (fractured HTI reservoirs)

`AzimuthalFAVO_Demo.m` computes frequency-dependent azimuthal PP reflectivity for a shale over a fractured sand, with brine- or gas-filled fractures.

| File | Model |
|---|---|
| `FractureWeakness.m` | Linear-slip normal and tangential weaknesses ΔN, ΔT. Dry values from Hudson crack theory. High-frequency ΔN from isolated fluid-filled cracks (Hudson 1981). Single relaxation to the relaxed (low-frequency) ΔN at frequency fc. |
| `LinearSlipHTI.m` | HTI medium from background + fractures (Schoenberg & Sayers 1995); anisotropy parameters from Bakulin et al. (2000) |
| `RugerHTI.m` | Rüger (1998) linearised HTI PP reflection coefficient R(θ, azimuth) |

The background rock comes from `../FAVO_Inversion/RockPhysicsModel.m`.

**Honest scope:** the relaxation from the relaxed to the unrelaxed ΔN is phenomenological. It has the structure of the Chapman (2003) fracture–pore squirt-flow model, but not its full formula. The relaxed value `dNlow` is a user parameter (default 0.9 × dry). Gassmann-consistent anisotropic theory (e.g. Gurevich 2003) gives its exact value.

## Checks (printed by the script)

- **Isotropic limit:** agrees with Aki-Richards to first order (difference ≤ 1e-3 for R up to 0.11).
- **Azimuthal symmetry:** R(30°) = R(−30°) = R(150°) exactly.
- **Physics:**
  - Dry ΔN = 0.29 for crack density 0.05, as Hudson theory predicts.
  - Brine stiffens the fractures at high frequency (ΔN from 0.26 to 0.003), so the azimuthal amplitude variation at 30° drops by about 25% from 5 to 150 Hz.
  - Gas-filled fractures stay compliant (high-frequency ΔN 0.032) and their azimuthal response changes less (about 16%).
