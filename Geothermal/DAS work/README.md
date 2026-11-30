# Distributed fibre-optic sensing for geothermal wells (MATLAB and Python)

Methods for distributed acoustic sensing (DAS) and distributed temperature/strain sensing (DTS, Brillouin) in geothermal wells:
- **Interrogator physics:** how the instrument turns light scattered back along the fibre (Rayleigh backscatter) into strain.
- **Fibre response:** how the fibre responds to seismic waves, and how to choose the gauge length.
- **Microseismic monitoring** of EGS stimulation, in vertical and deviated wells.
- **Vertical seismic profiles (VSP).**
- **Flow monitoring** in production wells.
- **Temperature interpretation:** feed zones, warm-back, hot slug.

The methods follow Hartog (2017), *An Introduction to Distributed Optical Fibre Sensors* (CRC Press), and the papers in `Papers/`.

**How it is checked:**
- **Same results in both languages:** the MATLAB and Python versions match function for function, and both have been run.
- **Known answers:** every demo runs on synthetic data with a known answer and prints a check against the truth at each step.
- **Model-error tests:** where an inversion uses the same model that generated its data, the demo also reruns it with a deliberately wrong model parameter, so the sensitivity is visible.

| Module | MATLAB (`MATLAB/`) | Python (`Python/`) | Demo (MATLAB / Python) | Run time |
|---|---|---|---|---|
| Microseismic and VSP basics | `DASTools.m` | `das_tools.py` | `DAS_Microseismic_Demo.m`, `DAS_VSP_Demo.m` / `microseismic_demo.py`, `vsp_demo.py` | 1 min, 5 s |
| Interrogator (raw backscatter → strain) | `DASInterrogator.m` | `interrogator.py` | `DAS_Interrogator_Demo.m` / `interrogator_demo.py` | 20 s |
| Fibre response, gauge length, VSP products | `DASResponse.m` | `response.py` | `DAS_Response_VSP_Demo.m` / `response_vsp_demo.py` | 30 s |
| Location with any well trajectory | `DASLocation3D.m` | `location3d.py` | `DAS_DeviatedWell_Location_Demo.m` / `deviated_well_demo.py` | 35 s / 1.5 min |
| Flow in production wells | `DASFlow.m` | `flow.py` | `DAS_Flow_Demo.m` / `flow_demo.py` | 30 s / 1.3 min |
| Temperature and strain sensing | `FibreDTS.m` | `dts.py` | `DTS_Geothermal_Demo.m` / `dts_demo.py` | 5 s / 15 s |
| Synthetic data (basics) | `MakeSyntheticMicroseismicDAS.m`, `MakeSyntheticVSPDAS.m` | `synthetic.py` | | |

- **MATLAB:** needs base MATLAB only.
- **Python:** needs numpy and scipy (and matplotlib for figures); install them with `pip install -r requirements.txt`.
- **Data layout:** DAS data are matrices of channels × time samples of axial **strain rate**, unless a function says otherwise.

## Methods

| Step | Method | MATLAB / Python | Book |
|---|---|---|---|
| **Interrogator** | Discrete-scatterer model of coherent Rayleigh backscatter (fading, frequency dependence) | `Backscatter` / `backscatter` | §3.1.4, §6.1.3 |
| | Gauge-length differential phase, Itoh phase unwrapping → strain and strain rate | `GaugeProduct`, `DemodStrain` | §6.3.2, §6.3.5, Eq 9.1 |
| | Frequency-diversity aggregation (strongest / amplitude-weighted / median) | `Aggregate` | §6.5.1 |
| | 3×3-coupler phase recovery with self-calibration of offsets, gains and angles | `Coupler3x3Phase`, `Coupler3x3Calibrate` | §6.3.4 |
| | Design limits: pulse rate, Nyquist, largest strain rate that unwraps | `Limits` | §6.1.2, §6.5.4 |
| **Pre-processing** | Dead/noisy channels, common-mode removal, band-pass, f-k fan filter | `FixBadChannels`, `CommonMode`, `Bandpass`, `FKFilter` | |
| | Strain rate → strain; strain rate → particle velocity (∂v_z/∂z = strain rate) | `StrainRateToStrain`, `StrainRateToVelocity` | |
| **Fibre response** | Gauge-length and pulse-length wavenumber filters, first notch vs speed and angle | `GaugeFilter`, `FirstNotch` | §9.1.3.3–9.1.3.7 |
| | Signal vs wavelet broadening as a function of gauge length / wavelength; gauge length that varies with depth | `GaugeTradeoff`, `OptimumGauge` | §9.1.3.3 |
| | Helically wound cable response to P and SV waves | `HelicalResponse` | §9.1.3.4, §9.1.6 |
| **Detection** | STA/LTA with a network trigger measured against the noise background | `STALTA`, `Coincidence` | |
| | Semblance along hyperbolic moveouts (Porras et al. 2024) | `SemblanceScan`, `StackAlong` | |
| | Multichannel template matching | `TemplateMatch` | |
| **Picking, location** | AIC onset refined to the envelope peak | `AICPick`, `PickPhase` | |
| | Grid search for a vertical well (distance, depth) with a Laplace posterior | `LocateGrid` | |
| | 3-D grid search for any trajectory; posterior odds of the mirror-image location | `DASLocation3D` | §9.5.2 |
| **Magnitude** | Relative magnitude from geometry-corrected amplitudes; from template amplitude ratios | `LogAmplitude` | |
| **VSP** | First breaks; interval velocity (robust regression, cross-correlation) | `FirstBreaks`, `IntervalVelocity`, `XCorrDelays` | |
| | f-k up/down separation; layered-model primaries; corridor stack | `UpDownSeparation`, `LayeredVSP`, `CorridorStack` | §9.1.2.1, §9.1.3.6 |
| **Flow** | Tube-wave Doppler: up- and down-going speeds give flow speed and sound speed | `TubeWaveSpeeds`, `Doppler` | §9.5.1.3 |
| | Gas fraction from tube-wave speed (White tube wave + Wood mixture rule) | `TubeWaveSpeed`, `GasFraction` | §9.5.1.3 |
| | Frequency-band energy | `BandEnergy` | §9.5.1.1–2 |
| | Low-frequency DAS (reference-channel common mode, decimation, integration) and thermal-front tracking | `LowFrequency`, `ThermalStrainCoeff`, `FrontVelocity` | §9.5.1.5 |
| **DTS** | Raman anti-Stokes/Stokes ratio: single-ended and double-ended (loss-free) temperature | `RamanTraces`, `SingleEnded`, `DoubleEnded` | §4.1.2, §4.5.1 |
| | Production temperature profile (Ramey-type exchange + mixing at feed zones) and feed-zone inversion | `ProductionProfile`, `InvertInflow` | §7.8.4, §7.8.8 |
| | Warm-back: radial conduction model and injectivity inversion | `WarmBackTable`, `WarmBackInvert` | §7.8.6 |
| | Hot-slug tracking → injection profile | `SlugVelocity` | §7.8.6 |
| | Brillouin strain/temperature separation with error propagation | `BrillouinSeparate` | §5.1.4.1 |

## Results

The numbers below are from the MATLAB runs; the Python runs agree within the noise of their random draws.

### Interrogator (`DAS_Interrogator_Demo`)
- **Simulated record:** a 600 m fibre with a 39 ns pulse (4 m), a 10 m gauge and 5000 shots/s. It contains a P wave with a 20 nanostrain peak and two vibrating patches.
- **Fading:** backscatter power is exponential, as for Rayleigh speckle. 9.0% of positions are below 0.1 × the mean (law: 9.5%).
- **Frequency decorrelation:** intensity correlation between probe frequencies follows sinc²(Δν·τp), Eq. 6.13:
  - 0.80 against a law of 0.81;
  - 0.40 against 0.41;
  - 0.00 at Δν = 1/τp.
- **Demodulation:** strain error is 0.6 nanostrain rms, 2.9% of the P-wave peak.
- **Unwrapping limit:** at 0.6 × the predicted maximum strain rate π·fR/(k·LG) the error is 6%; at 1.5 × the error is 95% and unwrapping fails, as predicted.
- **Frequency diversity** (three frequencies 100 MHz apart): the 99th-percentile strain error drops from 4.5–8.1 nanostrain with one frequency to 1.05 nanostrain.
  - 17–20 faded channels (error more than 5× the median) per single frequency; none after aggregation.
  - Phases must be combined, not shot-to-shot increments: combining increments makes noise grow as a random walk.
- **Linearity:** the departure from linear response is 9.8%, 4.5%, 1.7% and 0.8% of the range for gauge length / pulse length = 1, 2, 5 and 10. The book says linearity improves with this ratio.
- **3×3 coupler** with angles of 0/−114/127° and unequal gains:
  - assuming nominal 120° angles gives a phase error of 0.061 rad;
  - self-calibration recovers the angles exactly and reaches the 0.011 rad noise floor.

### Fibre response and VSP (`DAS_Response_VSP_Demo`)
- **Gauge filter:** numerical gauge differencing equals sinc(k·LG) to four decimals. First notch = V/LG; for example 145 Hz for a tube wave with a 10 m gauge.
- **Trade-off for a Ricker strain wavelet:**
  - the signal is largest at LG = 0.45 wavelength;
  - the wavelet is more than 10% wider from 0.35 wavelength;
  - the book's Fig. 9.8 gives an optimum of 0.4–0.8, with broadening trivial below 0.3.
- **Helical cable:** at a wrap angle of 54.7° the fibre senses only volumetric strain, so the P response is 1/3 from every direction and the SV response is zero. A straight fibre is blind to waves arriving side-on.
- **Gauge length varying with depth,** from simulated raw backscatter. Measured SNR gain over a fixed 4 m gauge against the predicted gain:

  | Layer | Gauge used | Measured gain | Predicted |
  |---|---|---|---|
  | 2000 m/s | 12 m | 2.2 | 2.3 |
  | 3000 m/s | 18 m | 3.4 | 3.3 |
  | 5500 m/s | 32 m | 5.9 | 5.9 |

- **Polarity:** relative to the down-going wave, DAS strain shows up-going waves with the opposite polarity to a geophone. Converting to particle velocity restores the geophone sign.
- **Corridor stack** (four layers; 40 noise realisations):

  | Reflector | Two-way time (true) | From stack | R true | R from stack |
  |---|---|---|---|---|
  | 250 m | 250.0 ms | 249.5 ms | −0.253 | −0.237 ± 0.005 |
  | 600 m | 483.3 ms | 483.0 ms | −0.348 | −0.332 ± 0.006 |
  | 1150 m (152 m below the fibre) | 683.3 ms | 685 ms | +0.172 | +0.16 ± 0.08 |

  - **The deep reflector's spread:** velocity obtained by integrating along the fibre carries noise that is correlated between channels, so averaging over the corridor reduces it less than independent noise.

### Microseismic location with deviated wells (`DAS_DeviatedWell_Location_Demo`)
- **Vertical fibre:** distance and depth are within 1 m, but azimuth is undetermined. Rotating the source about the well leaves the misfit at exactly 0.
- **L-shaped well, lateral in one vertical plane:** the location fits to 1–4 m, but the mirror image across the well's plane fits equally well (posterior odds 1.0). In the run, 3 of 5 events landed on the mirror side.
- **Turning lateral (1°/30 m):** all 5 events are within 0–5.5 m, with 90% intervals of 1–6 m. The mirror image is rejected (odds below 1e-300).

### Flow in a geothermal production well (`DAS_Flow_Demo`)
Three feed zones; brine flashing (0.3% gas) above 300 m; 20 s of DAS data.

| Interval | Flow true | Doppler | Low-frequency DAS front |
|---|---|---|---|
| 0–300 m | 2.39 m/s | 2.42 | 2.39 ± 0.09 |
| 300–450 m | 2.39 | 2.33 | 2.40 |
| 450–700 m | 1.59 | 1.59 | 1.59 |
| 700–850 m | 0.64 | 0.62 | 0.64 |
| Feed-zone inflow (m³/s), true 0.020 / 0.030 / 0.025 | | 0.019 / 0.031 / 0.025 | 0.020 / 0.030 / 0.025 |

- **Sound speed:** 1366 and 799 m/s, recovered to within 1 m/s.
- **Gas fraction:** 0.30% recovered (true 0.30%), and 0 below the flashing depth.
- **Band energy:** locates the feed zones to within 2 m. Their shares come out at 26.5/40.5/33.0% against 26.7/40.0/33.3%. This assumes noise rms ∝ flow (book §9.5.1.1), which must be calibrated for a real well.
- **Low-frequency DAS front:** the temperature change is recovered as −2.01 K (true −2.0).
- **Doppler precision:** on clean test data the bias is ≤ 0.03 m/s and the scatter per 120 m window is 0.03–0.19 m/s. The flow signal is a lag difference of only about 10 µs, so the estimator needs:
  - **separation first:** up- and down-going waves must be separated before correlating, otherwise each biases the other's peak by about 0.2 m/s;
  - **finer lags:** 8× sub-sample interpolation of the cross-correlation;
  - **no aliasing:** the data must not be spatially aliased (f < c/2dz).

### Temperature and strain sensing (`DTS_Geothermal_Demo`)
- **Raman DTS** in a 1500 m well, with 1.5 dB/km of hydrogen darkening below 1000 m:
  - single-ended is 44 °C off at the bottom (14.6 °C rms);
  - double-ended has a bias of −0.02 °C and an rms error of 0.25 °C (noise only).
- **Feed zones from the flowing profile:** 2.00/3.00/2.50 kg/s recovered.
  - **Same-model caveat:** this uses the same model as the data.
  - **Heat-exchange factor wrong by ±30%:** rates are off by up to 0.4 kg/s.
  - **Geotherm 5 °C/km wrong:** the deepest zone reads 0.36 instead of 2.0 kg/s. **An accurate static temperature log is essential.**
- **Warm-back** (12 h injection test, 7 days of recovery): zone shares of 60/30/10% are recovered.
  - **Diffusivity wrong by ±25%:** the shares are unchanged to within 0.2%, although the cooled radii scale with diffusivity.
  - **Rock outside the zones:** it recovers 91% in 48 h, while the zone that took 60% recovers 1%.
- **Hot slug:** flow below each zone is 0.0200/0.0080/0.0020 m³/s, giving injection shares of 59.9/30.1/10.0% (true 60/30/10).
- **Brillouin separation:**
  - the predicted standard deviations (30 microstrain, 0.95 K) match those measured (30.1, 0.95);
  - a 400 microstrain casing deformation is found at 899 m.
  - Without the intensity measurement, 1 K of warming would read as 23 microstrain.

### Microseismic and VSP basics (`DAS_Microseismic_Demo`, `DAS_VSP_Demo`)
- **Pre-processing:** all 6 bad channels found. The f-k filter removes 99.86% of the tube-wave energy and keeps 99.8% of the signal.
- **Detection** (events found out of 6):

  | Detector | Found | False | Note |
  |---|---|---|---|
  | STA/LTA | 5 | 0 | |
  | Semblance | 5 | 0 | |
  | Template matching | the repeater | 0 | dM −1.28 (true −1.30) |

  - The repeater has a signal-to-noise ratio below 1 on every channel.
  - The STA/LTA trigger compares the fraction of triggered channels with its noise background. Noise alone keeps about 18% of channels "on" once their triggers are held, so a fixed 20% threshold fired almost at random.
- **Location and magnitude:** location within 1 m with the true velocities (7 m with velocities 2% too low); relative magnitude within 0.05.
- **VSP:**
  - first-break error: 0.4 ms rms;
  - interval velocity: within 0.2% of the truth;
  - reflection coefficient of the granite top: −0.340 (true −0.348).

## Limitations

- **Synthetic data only:** the physics is simplified on purpose.
  - homogeneous media and straight rays for microseismic location;
  - plane waves at normal incidence for the VSP;
  - no dispersion, and no heat loss of the slug or front, for flow tracking;
  - radial (not fracture-planar) cooling for warm-back.
- **Same-model inversions:** inversions that share a model with the data only show that the code is consistent. The model-error tests above show the realistic sensitivity.
- **Absolute magnitude:** this needs the DAS instrument response, for example by calibration against geophones (Boullenger et al. 2025, in `Papers/`).
- **Flow from band energy:** the noise-rms-to-flow law is empirical and well-specific.
- **Gas fraction:** the White tube-wave formula assumes an open hole in an elastic formation. Casing and cement change the formula.
- **Low-frequency DAS:** the conversion of 9.3 microstrain per K uses dn/dT = 1e-5 /K (book §6.7.2) and assumes the cable is free to expand. Coupling to the casing changes it.
- **Gauge length:** the gauge-length trade-off and the corridor stack assume a Ricker wavelet.
