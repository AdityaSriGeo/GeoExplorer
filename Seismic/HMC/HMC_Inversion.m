%% Hamiltonian Monte Carlo (HMC) inversion for porosity, clay and Sw
% Samples the posterior of the petrophysical FAVO (or AVO) inversion with
% HMC (Duane et al. 1987; Neal 2011), using the exact adjoint gradient
% FAVOGradient. In geophysics HMC has been used for tomography (Fichtner
% et al. 2019) and AVA inversion (Aleardi & Salusti 2020); here it drives
% a rock-physics FAVO inversion.
%
%   Potential energy  U(z) = 0.5*sum((dObs - d(x))^2 / varErr) + 0.5*z'*z,
%                     x = mprior + Lm*z (whitened logit coordinates)
%   Mass matrix       M = Gauss-Newton Hessian at the MAP (the inverse of
%                     the linearised posterior covariance), as in
%                     Fichtner et al. (2019)
%   Integrator        leapfrog; the step size adapts during burn-in towards
%                     an acceptance rate of targetAcc; the number of steps is
%                     random in [nLeapMin, nLeapMax] to avoid periodic
%                     trajectories (Mackenzie 1989)
%
% Uses the core modules in ../FAVO_Inversion (DefaultConfig, ProblemSetup,
% FAVOGradient, InvUtils, ReportResults). Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';               % the adjoint gradient is for FAVOForward

% --- HMC settings ---
nIter     = 2000;                        % HMC iterations
nBurn     = 600;                         % burn-in (step-size adaptation only here)
nLeapMin  = 20;  nLeapMax = 40;          % leapfrog steps per iteration (longer trajectories
                                         % gave median ESS about 130 vs 44 with 8-16 steps)
epsilon   = 0.15;                        % initial step size
targetAcc = 0.8;                         % target acceptance rate

%% Problem and linearised posterior
rng(cfg.seed);
P = ProblemSetup(cfg);
[xMap, ~, zMap, Hz] = InvUtils.GaussNewtonMAP(P.mprior, P.Lm, P.dObs, P.varErr, P.fwd, 6);
Hz = (Hz + Hz')/2;
Lmass = chol(Hz, 'lower');               % M = Hz
Minv  = inv(Hz);  Minv = (Minv + Minv')/2;

UG = @(z) PotentialAndGradient(z, P);

%% HMC
z = zMap;  [U, g] = UG(z);
nz = numel(z);
Samples = zeros(P.nPar, nIter - nBurn);
Utrace = zeros(nIter, 1);  accept = false(nIter, 1);
tic
for it = 1:nIter
    nLeap = randi([nLeapMin, nLeapMax]);
    [z, accept(it), U, g] = InvUtils.HMCStep(z, U, g, UG, Lmass, Minv, epsilon, nLeap);
    Utrace(it) = U;
    if it <= nBurn
        % step-size adaptation towards targetAcc (only during burn-in)
        epsilon = epsilon*exp(0.05*(double(accept(it)) - targetAcc));
        if mod(it, 100) == 0
            fprintf('burn-in %4d/%d: acceptance (last 100) %.2f, step %.3f\n', it, nBurn, mean(accept(it-99:it)), epsilon);
        end
    else
        Samples(:, it - nBurn) = P.mprior + P.Lm*z;
    end
end
tHMC = toc;
fprintf('HMC: %d iterations in %.1f s, acceptance after burn-in %.2f, step %.3f\n', ...
    nIter, tHMC, mean(accept(nBurn+1:end)), epsilon);

%% Results
Results = ReportResults(P, Samples, 'HMC', xMap);
ess = InvUtils.EffectiveSampleSize(Samples);
fprintf('Effective sample size (of %d): min %.0f, median %.0f; median ESS per second %.1f\n', ...
    size(Samples, 2), min(ess), median(ess), median(ess)/tHMC);

figure('Name', 'HMC diagnostics', 'Color', 'w');
subplot(1, 2, 1);  plot(Utrace, 'k');  xline(nBurn, 'r--', 'end of burn-in');
xlabel('iteration');  ylabel('potential energy U');  grid on;  axis tight
subplot(1, 2, 2);  histogram(ess, 30);  xlabel('effective sample size per parameter');  ylabel('count');  grid on

%% ======================================================================
function [U, g] = PotentialAndGradient(z, P)
% U = data misfit + 0.5*z'*z and its gradient in whitened coordinates
x = P.mprior + P.Lm*z;
[gx, ~, misfit] = FAVOGradient(x, P.dObs, P.varErr, P.op, P.bnd);
U = misfit + 0.5*(z'*z);
g = P.Lm'*gx + z;
end
