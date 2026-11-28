# DAS processing framework (MATLAB and Python)

Methods for borehole distributed acoustic sensing (DAS) in geothermal wells: microseismic monitoring of an EGS stimulation and zero-offset VSP. The MATLAB and Python versions match function for function. Both run on synthetic data with a known answer, and every step prints a check against the truth.

| | MATLAB (`MATLAB/`) | Python (`Python/`) |
|---|---|---|
| Methods | `DASTools.m` (static methods) | `das_tools.py` |
| Synthetic data | `MakeSyntheticMicroseismicDAS.m`, `MakeSyntheticVSPDAS.m` | `synthetic.py` |
| Microseismic workflow | `DAS_Microseismic_Demo.m` (about 1 min) | `microseismic_demo.py` |
| VSP workflow | `DAS_VSP_Demo.m` (a few seconds) | `vsp_demo.py` |
| Needs | base MATLAB | numpy (matplotlib for figures), `pip install -r requirements.txt` |

Data are matrices of channels × time samples of axial **strain rate**.

## Methods

| Step | Method | Function (MATLAB / Python) |
|---|---|---|
| Pre-processing | Dead/noisy channels from robust log-RMS, linear interpolation | `FixBadChannels` / `fix_bad_channels` |
| | Common-mode noise removal (median over channels) | `CommonMode` / `common_mode` |
| | Zero-phase band-pass (frequency domain, cosine tapers) | `Bandpass` / `bandpass` |
| | f-k fan filter on apparent velocity, removes tube waves | `FKFilter` / `fk_filter` |
| Conversion | Strain rate → strain (time integration) | `StrainRateToStrain` |
| | Strain rate → particle velocity (spatial integration, ∂v_z/∂z = strain rate) | `StrainRateToVelocity` |
| Detection | STA/LTA + network coincidence trigger with per-channel hold | `STALTA`, `Coincidence` |
| | Semblance along hyperbolic moveouts (Porras et al. 2024); also gives a first location | `SemblanceScan`, `StackAlong` |
| | Template matching (multichannel normalised cross-correlation) | `TemplateMatch` |
| Picking | AIC onset (Maeda 1985) refined to the envelope peak | `AICPick`, `PickPhase`, `Envelope` |
| Location | Grid search for distance from the well and depth, L1 misfit, origin time eliminated, Laplace posterior and 90% intervals | `LocateGrid` |
| Magnitude | Relative magnitude from geometry-corrected P amplitudes (cos²θ/R); template amplitude ratio | `LogAmplitude` |
| VSP | First breaks | `FirstBreaks` |
| | Interval velocity: robust sliding regression of first breaks | `IntervalVelocity` |
| | Interval velocity: sub-sample cross-correlation delays | `XCorrDelays` |
| | f-k up/down wavefield separation | `UpDownSeparation` |

## Synthetic data

**Microseismic:**
- **Geometry:** vertical fibre 0–998 m, 2 m channels, 10 m gauge length, 2 kHz sampling.
- **Medium and events:** granite with Vp 5800 m/s and Vs 3400 m/s; six events with magnitudes from −1.8 to −0.2.
- **DAS physics:** DAS records the gauge strain rate [v_z(z+L/2) − v_z(z−L/2)]/L. This gives the cos²θ (P) and sinθcosθ (S) directivity of a straight fibre.
- **Noise:**
  - random noise and common-mode noise with 60 Hz hum;
  - a tube wave at 1450 m/s with its reflection from the bottom of the well;
  - 3 dead and 3 noisy channels.
- **Repeater:** event 4 repeats event 1 at 1.3 magnitude units smaller. Its signal-to-noise ratio is below 1 on every channel.

**VSP:** a layered model with alluvium (2000 and 3000 m/s) over granite (5500 m/s) starting at 600 m. It has a direct wave with transmission losses and the primary reflection from the granite top.

## Results (MATLAB run)

**Microseismic:**
- **Bad channels:** all 6 found, with no false flags.
- **f-k filter:** 99.86% of the tube-wave energy removed and 99.8% of the signal energy kept. The noise left after processing is 0.32 of the random-noise level.
- **Strain rate → velocity:** correlation 0.993 with the true gauge-averaged particle velocity (noise-free data); amplitude ratio 1.02.
- **Detection:**

  | Detector | Events found (of 6) | False |
  |---|---|---|
  | STA/LTA + coincidence | 6 | 1 |
  | Semblance | 5 | 0 |
  | Template matching | finds the repeater (event 4) | 0 |

  - **STA/LTA:** the false trigger falls at 1.26 s, when the tube wave enters at the top of the fibre.
  - **Semblance:** misses only the repeater, which is below the noise on every channel.
  - **Template matching:** finds the repeater with mean correlation 0.12 against a threshold of 0.06. Its amplitude ratio gives dM = −1.28 (true −1.30).
- **Location:** within 1 m of the truth for all 5 located events.
  - This is because the inversion uses the true velocity model. With velocities 2% too low, event 1 moves by 7 m, while its 90% interval stays 1 m wide.
  - On real data, velocity-model uncertainty dominates and must be added to the pick-noise intervals.
- **Relative magnitude:** within 0.05 magnitude units of the truth for all events.

**VSP:**
- **First breaks:** RMS error 0.4 ms.
- **Interval velocity:** within 0.2% of the truth in all three layers, by both methods.
- **Reflection coefficient of the granite top:** −0.340 from the separated wavefields (true −0.348).
- **f-k separation:** leaves 7% leakage below the reflector, mostly from where the fibre ends.

## Limitations

- **Homogeneous medium:** the microseismic location assumes straight rays (granite). Layered media need a ray tracer or an eikonal solver in `LocateGrid`.
- **Single well:** one vertical fibre resolves distance and depth, but not azimuth. That needs a second well or surface stations.
- **Absolute magnitude:** this needs the DAS instrument response, for example by calibration against co-located geophones (Boullenger et al. 2025, in `Papers/`). The relative magnitudes here need no calibration.
- **Gauge length:** strain is averaged over 10 m, so features shorter than one gauge length are smoothed. Nothing here inverts the gauge-length response.
- **Python version:** it mirrors the MATLAB code but has not been run here, because this machine has no Python. Run `python microseismic_demo.py` and `python vsp_demo.py` and compare with the numbers above; the random noise differs, so expect small differences.
