function cfg = DefaultConfig()
% DEFAULTCONFIG  All settings of the AVO / FAVO petrophysical inversion.
%   cfg = DefaultConfig() returns the defaults. The inversion scripts
%   (ESMDA_Inversion, MCMC_Inversion) start from it and can override any
%   field, e.g. cfg.forwardModel = 'AVO'.

here = fileparts(mfilename('fullpath'));

% --- forward model used by the inversion ---
cfg.forwardModel = 'FAVO';                % 'FAVO' (FAVOForward) | 'AVO' (AVOForward)

% --- data ---
cfg.dataSource = 'synthetic';             % 'synthetic' | 'file'
%   'synthetic': the Phi, Clay, Sw logs of dataFile are run through
%                RockPhysicsModel + FAVOForward (the "true" physics, always
%                dispersive if rp.fluidModel = 'patchy') and noise is added.
%   'file'     : uses Snear, Smid, Sfar of dataFile as observed data.
cfg.dataFile = fullfile(here, 'data', 'synthetic_well.mat');   % made by MakeSyntheticWell.m
%   required fields: Time, TimeSeis, Phi, Clay (and Snear, Smid, Sfar for 'file');
%   optional: Sw, Vp, Vs, Rho (comparison), Zones (per-zone summary)
cfg.theta    = [15, 30, 45];              % angles of Snear, Smid, Sfar (deg)
cfg.noiseStd = 0.002;                     % std of noise on the traces (added in 'synthetic', used in the likelihood)
cfg.seed     = 2026;                      % random seed

% --- wavelet (zero-phase Ricker) ---
cfg.waveletFreq = 45;                     % Hz
cfg.ntw         = 64;                     % samples

% --- frequency settings ---
cfg.f0     = 45;                          % reference frequency: AVO velocities, Vp(f0), Dp (Hz)
cfg.fBands = 25:5:65;                     % spectral-decomposition band centres (Hz)
cfg.sigmaF = 7;                           % Gaussian band std (Hz)

% --- rock physics (RockPhysicsModel) ---
rp.dryModel   = 'stiff';                  % 'soft' | 'stiff' sand
rp.fluidModel = 'patchy';                 % 'patchy' (White / Dutta-Ode type) | 'uniform' (Gassmann-Wood)
rp.Kq = 36;    rp.Gq = 45;  rp.Rhoq = 2.65;   % quartz: K, G (GPa), density (g/cc)
rp.Kc = 21;    rp.Gc = 7;   rp.Rhoc = 2.58;   % clay
rp.Kb = 2.25;  rp.Rhob = 1.0;                 % brine
rp.Kg = 0.1;   rp.Rhog = 0.2;                 % gas
rp.phic  = 0.4;                           % critical porosity
rp.coord = 7;                             % coordination number
rp.P     = 0.02;                          % effective pressure (GPa)
rp.fc    = 40;                            % 'patchy': relaxation frequency (Hz)
cfg.rp = rp;

% --- unknowns and their bounds (inverted in logit space) ---
cfg.bnd = [0.01, 0.39;                    % porosity (below critical porosity)
           0.001, 0.999;                  % clay volume
           0.001, 0.999];                 % water saturation

% --- prior ---
cfg.phiClayPrior = 'well';                % 'well': logs +/- std | 'background': smoothed logs
cfg.stdPhi  = 0.02;  cfg.stdClay  = 0.05;  cfg.corrLenWell = 2;    % 'well' (std, correlation in samples)
cfg.stdPhiBg = 0.05; cfg.stdClayBg = 0.15; cfg.corrLenBg  = 5;    % 'background'
cfg.swPriorMean = 0.97;                   % broad Sw prior: mean. Most rock is water-bearing, so
cfg.swPriorStdLogit = 3;                  %   the prior centres near Sw = 1 with a wide logit std that
                                          %   still covers gas (Sw 0.2-0.3 is about 1.5 std away).
                                          %   A prior centred at 0.7 made Sw = 1 a 3.6-std event and
                                          %   biased the brine and fizz-gas sands low.
cfg.corrLenSw = 5;                        %   time correlation (samples)
end
