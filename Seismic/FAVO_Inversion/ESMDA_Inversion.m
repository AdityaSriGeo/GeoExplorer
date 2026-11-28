%% Petrophysical AVO / FAVO inversion with ES-MDA
% Estimates porosity, clay volume and water saturation at every time sample
% from pre-stack angle stacks with the Ensemble Smoother with Multiple Data
% Assimilation (Emerick & Reynolds 2013; Liu & Grana 2018).
%
% The forward model is chosen with cfg.forwardModel:
%   'FAVO' - FAVOForward: frequency-dependent AVO; velocities from the
%            rock-physics model at every frequency (velocity dispersion).
%   'AVO'  - AVOForward: conventional AVO; velocities at f0 only.
% Both use RockPhysicsModel (soft/stiff sand + Gassmann, uniform or patchy
% saturation). All settings are in DefaultConfig; override them below.
%
% Files: DefaultConfig, ProblemSetup, RockPhysicsModel, FAVOForward,
% AVOForward, SeismicSetup, SpectralDecomposition, ElasticAttributes,
% InvUtils, ReportResults. Base MATLAB only.

clear; close all; clc

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';               % 'FAVO' | 'AVO'
% e.g. cfg.rp.dryModel = 'soft';  cfg.rp.fluidModel = 'uniform';  cfg.dataSource = 'file';

% --- ES-MDA settings ---
nEns   = 500;                            % ensemble size
nAssim = 4;                              % number of data assimilations (alpha = nAssim)

%% Problem: data, forward model, prior
rng(cfg.seed);
P = ProblemSetup(cfg);

%% Linearised reference: Gauss-Newton MAP
xMap = InvUtils.GaussNewtonMAP(P.mprior, P.Lm, P.dObs, P.varErr, P.fwd, 6);

%% ES-MDA
tic
Models = P.mprior + P.Lm*randn(P.nPar, nEns);          % prior ensemble (logit space)
Dpred = zeros(numel(P.dObs), nEns);
for i = 1:nEns, Dpred(:, i) = P.fwd(Models(:, i)); end
alpha = nAssim;                                         % sum(1/alpha) = 1
for j = 1:nAssim
    Models = ESMDAUpdate(Models, P.dObs, Dpred, alpha, P.varErr);
    for i = 1:nEns, Dpred(:, i) = P.fwd(Models(:, i)); end
    fprintf('ES-MDA assimilation %d/%d: data RMS misfit (ensemble mean) = %.3e (noise %.1e)\n', ...
        j, nAssim, rms(P.dObs - mean(Dpred, 2)), cfg.noiseStd);
end
fprintf('ES-MDA: %.1f s\n', toc);

%% Results
Results = ReportResults(P, Models, 'ES-MDA', xMap);

%% ======================================================================
function Mpost = ESMDAUpdate(M, dObs, Dpred, alpha, varErr)
% One ES-MDA analysis step (Emerick & Reynolds 2013).
% M: model ensemble (nPar x nEns); Dpred: predicted data (nData x nEns);
% alpha: inflation of the data-error covariance; varErr: error variances.
nEns = size(M, 2);
Dpert = dObs + sqrt(alpha*varErr).*randn(numel(dObs), nEns);   % d_j ~ N(dObs, alpha*Cd)
dM = (M - mean(M, 2))/sqrt(nEns - 1);
dD = (Dpred - mean(Dpred, 2))/sqrt(nEns - 1);
Cdd = dD*dD' + diag(alpha*varErr);
Mpost = M + dM*(dD'*(Cdd \ (Dpert - Dpred)));                   % K = Cmd (Cdd + alpha Cd)^-1
end
