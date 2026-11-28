%% Hierarchical Bayesian FAVO inversion: petrophysics + fc + noise level
% Besides porosity, clay and Sw, this inversion also estimates
%   fc    - the relaxation frequency of the patchy-saturation model, which
%           in White-type models is set by patch size, permeability and
%           fluid viscosity (all unknown in practice)
%   sigma - the noise standard deviation of the data
% It tests whether the data can constrain the dispersion mechanism itself,
% rather than assuming it.
%
% Sampler: Metropolis-within-Gibbs with two blocks
%   1. [petrophysics, log fc] | sigma : one HMC transition on the joint
%      vector. fc and Sw are strongly correlated (both set the amount of
%      dispersion), so they are moved together. The petrophysics gradient
%      comes from FAVOGradient and the fc gradient from a central finite
%      difference. The mass matrix is the Gauss-Newton Hessian of the joint
%      problem, which contains the fc-Sw correlation.
%   2. sigma^2 | petrophysics, fc : exact draw from the inverse-gamma
%      conditional (conjugate prior).
% (Updating fc alone by random-walk Metropolis mixed very poorly: effective
% sample size about 3 in 1100 iterations.)
% The prior on fc is deliberately centred away from the true value used to
% make the synthetic data, so the result shows what the data say.
%
% Uses the core modules in ../FAVO_Inversion. Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';
fcTrue    = cfg.rp.fc;                   % used to make the synthetic data (40 Hz)
sigmaTrue = cfg.noiseStd;

% --- hyper-priors ---
fcPriorMedian = 20;                      % Hz (deliberately not the true value)
fcPriorLogStd = 1.0;                     % log-normal std (one std = a factor of e)
sigmaGuess    = 0.004;                   % weak inverse-gamma prior on sigma^2, centred here
igShape       = 2;                       % inverse-gamma shape a0

% --- sampler settings ---
nIter = 1500;  nBurn = 400;
nLeapMin = 20;  nLeapMax = 40;  epsilon = 0.06;  targetAcc = 0.8;

%% Problem (data are made with fcTrue and sigmaTrue)
rng(cfg.seed);
P = ProblemSetup(cfg);
N = numel(P.dObs);  nx = P.nPar;

% joint model y = [x; log fc], prior y ~ N(yprior, Ly*Ly')
yprior = [P.mprior; log(fcPriorMedian)];
Ly = blkdiag(P.Lm, fcPriorLogStd);
fwdY = @(y) FAVOOfLogit(y(1:nx), P, SetFc(P.op, exp(y(end))));

% starting point and mass matrix: joint Gauss-Newton MAP at the sigma guess
sigma = sigmaGuess;
[yMap, ~, w, Hw] = InvUtils.GaussNewtonMAP(yprior, Ly, P.dObs, sigma^2*ones(N, 1), fwdY, 6);
Hw = (Hw + Hw')/2;
fprintf('Joint Gauss-Newton MAP: fc = %.1f Hz\n', exp(yMap(end)));

%% Metropolis-within-Gibbs
b0 = (igShape - 1)*sigmaGuess^2;         % inverse-gamma scale (mode near sigmaGuess^2)
nKeep = nIter - nBurn;
Samples = zeros(nx, nKeep);  fcS = zeros(nIter, 1);  sigS = zeros(nIter, 1);
acc = false(nIter, 1);
tic
for it = 1:nIter
    % 1. [petrophysics, log fc] | sigma (HMC on the whitened joint vector w)
    varErr = sigma^2*ones(N, 1);
    UG = @(ww) Potential(ww, P, yprior, Ly, varErr);
    [U, g] = UG(w);
    s2 = (sigmaGuess/sigma)^2;                        % rescale the data part of the mass matrix
    Ms = (Hw - eye(size(Hw)))*s2 + eye(size(Hw));  Ms = (Ms + Ms')/2;
    [w, acc(it)] = InvUtils.HMCStep(w, U, g, UG, chol(Ms, 'lower'), inv(Ms), epsilon, randi([nLeapMin, nLeapMax]));
    y = yprior + Ly*w;  fc = exp(y(end));

    % 2. sigma^2 | petrophysics, fc (inverse-gamma, exact)
    r2 = sum((P.dObs - fwdY(y)).^2);
    sigma = sqrt(1/GammaRand(igShape + N/2, 1/(b0 + 0.5*r2)));

    fcS(it) = fc;  sigS(it) = sigma;
    if it <= nBurn
        epsilon = epsilon*exp(0.05*(double(acc(it)) - targetAcc));
        if mod(it, 100) == 0
            fprintf('burn-in %4d/%d: HMC acc %.2f, step %.3f, fc %.1f Hz, sigma %.4f\n', it, nBurn, ...
                mean(acc(it-99:it)), epsilon, fc, sigma);
        end
    else
        Samples(:, it - nBurn) = y(1:nx);
    end
end
fprintf('Hierarchical sampler: %d iterations in %.1f s; HMC acceptance %.2f\n', nIter, toc, mean(acc(nBurn+1:end)));

%% Results
fcPost = fcS(nBurn+1:end);  sigPost = sigS(nBurn+1:end);
fprintf('\nRelaxation frequency fc: true %.0f Hz; prior median %.0f Hz (P5-P95 %.0f-%.0f); posterior median %.1f Hz (P5-P95 %.1f-%.1f)\n', ...
    fcTrue, fcPriorMedian, fcPriorMedian*exp(-1.645*fcPriorLogStd), fcPriorMedian*exp(1.645*fcPriorLogStd), ...
    median(fcPost), prctile(fcPost, 5), prctile(fcPost, 95));
fprintf('Noise std: true %.4f; posterior median %.4f (P5-P95 %.4f-%.4f)\n', ...
    sigmaTrue, median(sigPost), prctile(sigPost, 5), prctile(sigPost, 95));
fprintf('ESS of fc: %.0f of %d; ESS of sigma: %.0f\n', InvUtils.EffectiveSampleSize(fcPost'), numel(fcPost), ...
    InvUtils.EffectiveSampleSize(sigPost'));

% report the petrophysics with the posterior-median fc
P.cfg.rp.fc = median(fcPost);  P.op = SetFc(P.op, median(fcPost));
P.fwd = @(x) FAVOOfLogit(x, P, P.op);
Results = ReportResults(P, Samples, 'Hierarchical HMC', yMap(1:nx));

figure('Name', 'Hyper-parameters', 'Color', 'w');
subplot(2, 2, 1);  plot(fcS, 'k');  yline(fcTrue, 'r--', 'true');  xline(nBurn, 'b:');
ylabel('f_c (Hz)');  xlabel('iteration');  grid on
subplot(2, 2, 2);  histogram(fcPost, 30, 'Normalization', 'pdf');  hold on
ff = linspace(1, 150, 400);
plot(ff, exp(-0.5*((log(ff) - log(fcPriorMedian))/fcPriorLogStd).^2)./(ff*fcPriorLogStd*sqrt(2*pi)), 'b', 'LineWidth', 1.5);
xline(fcTrue, 'r--', 'true');  xlabel('f_c (Hz)');  legend('posterior', 'prior');  grid on
subplot(2, 2, 3);  plot(sigS, 'k');  yline(sigmaTrue, 'r--', 'true');  xline(nBurn, 'b:');
ylabel('\sigma');  xlabel('iteration');  grid on
subplot(2, 2, 4);  histogram(sigPost, 30);  xline(sigmaTrue, 'r--', 'true');  xlabel('\sigma');  grid on

%% ======================================================================
function op = SetFc(op, fc)
op.rp.fc = fc;
end

function d = FAVOOfLogit(x, P, op)
[phi, clay, sw] = InvUtils.Unpack(x, P.bnd);
d = FAVOForward(phi, clay, sw, op);
end

function [U, g] = Potential(w, P, yprior, Ly, varErr)
% joint potential in whitened coordinates w (y = yprior + Ly*w)
nx = P.nPar;
y = yprior + Ly*w;
op = SetFc(P.op, exp(y(end)));
[gx, ~, misfit] = FAVOGradient(y(1:nx), P.dObs, varErr, op, P.bnd);
% d(misfit)/d(log fc) by a central difference
h = 1e-3;
mf = @(lfc) 0.5*sum((P.dObs - FAVOOfLogit(y(1:nx), P, SetFc(P.op, exp(lfc)))).^2./varErr);
gfc = (mf(y(end) + h) - mf(y(end) - h))/(2*h);
U = misfit + 0.5*(w'*w);
g = Ly'*[gx; gfc] + w;
end

function x = GammaRand(shape, scale)
% Gamma(shape, scale) random number (Marsaglia & Tsang 2000), shape >= 1
d = shape - 1/3;  c = 1/sqrt(9*d);
while true
    v = -1;
    while v <= 0, n = randn;  v = 1 + c*n; end
    v = v^3;  u = rand;
    if log(u) < 0.5*n^2 + d - d*v + d*log(v), x = d*v*scale;  return; end
end
end
