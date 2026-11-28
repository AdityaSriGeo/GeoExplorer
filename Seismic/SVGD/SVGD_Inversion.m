%% Stein variational gradient descent (SVGD) inversion
% SVGD (Liu & Wang 2016) moves a set of particles deterministically so that
% they approximate the posterior. Each particle follows the kernel-weighted
% gradient of the log posterior (attraction to high probability) plus a
% repulsive kernel term (spread):
%   phi(u_i) = 1/n sum_j [ k(u_j,u_i) grad log p(u_j) + grad_{u_j} k(u_j,u_i) ]
% with an RBF kernel and the median bandwidth heuristic. SVGD has been used
% for seismic tomography and FWI (Zhang & Curtis 2020).
%
% Here the particles live in coordinates u, z = zMap + Lc*u, where Lc*Lc' is
% the linearised (Laplace) posterior covariance, so the target is roughly
% standard normal. This pre-conditioning matters in about 450 dimensions.
% Particles start as draws from the Laplace approximation, and SVGD then
% corrects them towards the non-Gaussian posterior. Gradients come from
% FAVOGradient.
%
% Known limitation: with few particles in high dimension, SVGD tends to
% underestimate the variance. The script reports the particle spread
% against the Laplace spread so this can be checked.
%
% Uses the core modules in ../FAVO_Inversion. Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';

nPart   = 100;                           % number of particles
nSteps  = 300;                           % SVGD iterations
stepLR  = 0.05;                          % AdaGrad learning rate
alphaAG = 0.9;                           % AdaGrad memory

%% Problem and Laplace approximation
rng(cfg.seed);
P = ProblemSetup(cfg);
[xMap, ~, zMap, Hz] = InvUtils.GaussNewtonMAP(P.mprior, P.Lm, P.dObs, P.varErr, P.fwd, 6);
Cz = inv((Hz + Hz')/2);  Lc = chol((Cz + Cz')/2, 'lower');
nz = numel(zMap);

U0 = randn(nz, nPart);                   % particles in u (Laplace draws)
toX = @(U) P.mprior + P.Lm*(zMap + Lc*U);

%% SVGD
U = U0;  hist = zeros(nz, nPart);  logpTrace = zeros(nSteps, 1);
tic
for s = 1:nSteps
    G = zeros(nz, nPart);  lp = zeros(1, nPart);
    for i = 1:nPart
        z = zMap + Lc*U(:, i);  x = P.mprior + P.Lm*z;
        [gx, ~, misfit] = FAVOGradient(x, P.dObs, P.varErr, P.op, P.bnd);
        gz = -(P.Lm'*gx + z);                    % grad log p in z
        G(:, i) = Lc'*gz;                         % grad log p in u
        lp(i) = -misfit - 0.5*(z'*z);
    end
    % RBF kernel with the median heuristic
    sq = sum(U.^2, 1);  D2 = max(sq' + sq - 2*(U'*U), 0);
    h = median(D2(:))/log(nPart + 1);
    K = exp(-D2/h);
    phi = (G*K + (2/h)*(U.*sum(K, 1) - U*K))/nPart;   % driving + repulsive terms
    % AdaGrad step
    hist = alphaAG*hist + (1 - alphaAG)*phi.^2;
    if s == 1, hist = phi.^2; end
    U = U + stepLR*phi./(1e-6 + sqrt(hist));
    logpTrace(s) = mean(lp);
    if mod(s, 50) == 0
        fprintf('SVGD step %3d/%d: mean log posterior %.1f, mean |phi| %.3f, particle spread (rms u) %.2f\n', ...
            s, nSteps, mean(lp), mean(abs(phi(:))), sqrt(mean(U(:).^2)));
    end
end
fprintf('SVGD: %d particles x %d steps in %.1f s\n', nPart, nSteps, toc);

%% Results
X = toX(U);  X0 = toX(U0);
sdSVGD = std(X, 0, 2);  sdLap = std(X0, 0, 2);
fprintf('Particle std / Laplace std (logit space): median %.2f (P5-P95 %.2f-%.2f)\n', ...
    median(sdSVGD./sdLap), prctile(sdSVGD./sdLap, 5), prctile(sdSVGD./sdLap, 95));
ReportResults(P, X0, 'Laplace (start)', xMap);  close all
Results = ReportResults(P, X, 'SVGD', xMap);

figure('Name', 'SVGD convergence', 'Color', 'w');
plot(logpTrace, 'k', 'LineWidth', 1.5);  xlabel('SVGD step');  ylabel('mean log posterior of particles');  grid on
