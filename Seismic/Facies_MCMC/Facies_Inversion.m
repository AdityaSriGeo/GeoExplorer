%% Facies-conditioned FAVO inversion (mixed discrete-continuous MCMC)
% Jointly samples a facies at every time sample (shale, brine sand,
% fizz-gas sand, commercial gas sand) and the petrophysical properties
% (porosity, clay, Sw), so the result gives probabilities such as
% "probability of commercial gas" directly.
%
% Prior (no well logs used):
%   facies     - vertical Markov chain with transition matrix T (Eidsvik et
%                al. 2004; Grana et al. 2017)
%   properties - given the facies, independent Gaussians in logit space with
%                facies-dependent means and standard deviations (table below)
% Sampler (Gibbs with two blocks):
%   1. properties | facies, data : one HMC transition (FAVOGradient); the
%      potential is data misfit + facies-dependent prior
%   2. facies | properties       : exact draw of the whole facies column by
%      forward-filtering backward-sampling (hidden Markov model); the data
%      do not depend on the facies directly, only through the properties
%
% Uses the core modules in ../FAVO_Inversion. Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';

% --- facies model: name, porosity mean/std, clay mean/std, Sw mean, logit-Sw std ---
F = {
    'Shale',          0.16, 0.03,  0.65, 0.10,  0.99, 1.0
    'Brine sand',     0.29, 0.03,  0.08, 0.04,  0.99, 1.0
    'Fizz-gas sand',  0.29, 0.03,  0.08, 0.04,  0.88, 0.5
    'Gas sand',       0.29, 0.03,  0.08, 0.04,  0.30, 0.6};
nF = size(F, 1);
% downward transition matrix (rows: from, columns: to)
T = [0.90  0.0333 0.0333 0.0334
     0.08  0.90   0.01   0.01
     0.08  0.01   0.90   0.01
     0.08  0.01   0.01   0.90];
p0 = [0.5 0.2 0.15 0.15];                % facies probabilities at the top

% --- sampler settings ---
nIter = 2000;  nBurn = 500;
nLeapMin = 10;  nLeapMax = 20;  epsilon = 0.1;  targetAcc = 0.8;

%% Problem
rng(cfg.seed);
P = ProblemSetup(cfg);
nm = P.nm;  bnd = P.bnd;

% facies-dependent prior in logit space
muF = zeros(3, nF);  sdF = zeros(3, nF);
for k = 1:nF
    v = [F{k, 2}, F{k, 4}, F{k, 6}];
    for j = 1:3, muF(j, k) = InvUtils.ToLogit(v(j), bnd(j, :)); end
    sdF(1, k) = F{k, 3}*InvUtils.LogitSlope(F{k, 2}, bnd(1, :));
    sdF(2, k) = F{k, 5}*InvUtils.LogitSlope(F{k, 4}, bnd(2, :));
    sdF(3, k) = F{k, 7};
end

% start: Gauss-Newton MAP of the standard problem, facies from it
[x, ~] = InvUtils.GaussNewtonMAP(P.mprior, P.Lm, P.dObs, P.varErr, P.fwd, 6);
fac = SampleFacies(x, muF, sdF, T, p0, nm);
% fixed mass matrix: Gauss-Newton Hessian in x with an average facies prior
J = InvUtils.FDJacobian(P.fwd, x, P.fwd(x));
[mu0, sd0] = PriorOf(fac, muF, sdF, nm);
Hx = J'*(J./P.varErr) + diag(1./sd0.^2);  Hx = (Hx + Hx')/2;
Lmass = chol(Hx, 'lower');  Minv = inv(Hx);  Minv = (Minv + Minv')/2;

%% Gibbs sampler
nKeep = nIter - nBurn;
Samples = zeros(P.nPar, nKeep);  FacS = zeros(nm, nKeep, 'uint8');
acc = false(nIter, 1);
tic
for it = 1:nIter
    % 1. properties | facies (HMC)
    [mu, sd] = PriorOf(fac, muF, sdF, nm);
    UG = @(xx) Potential(xx, P, mu, sd);
    [U, g] = UG(x);
    [x, acc(it)] = InvUtils.HMCStep(x, U, g, UG, Lmass, Minv, epsilon, randi([nLeapMin, nLeapMax]));
    % 2. facies | properties (forward-filtering backward-sampling)
    fac = SampleFacies(x, muF, sdF, T, p0, nm);
    if it <= nBurn
        epsilon = epsilon*exp(0.05*(double(acc(it)) - targetAcc));
        if mod(it, 100) == 0, fprintf('burn-in %4d/%d: HMC acceptance %.2f, step %.3f\n', it, nBurn, mean(acc(it-99:it)), epsilon); end
    else
        Samples(:, it - nBurn) = x;  FacS(:, it - nBurn) = fac;
    end
end
fprintf('Facies MCMC: %d iterations in %.1f s, HMC acceptance %.2f\n', nIter, toc, mean(acc(nBurn+1:end)));

%% Results: facies probabilities
Pf = zeros(nm, nF);
for k = 1:nF, Pf(:, k) = mean(FacS == k, 2); end
[~, mapF] = max(Pf, [], 2);
fprintf('\nFacies probabilities per zone (zone average of the per-sample probabilities):\n');
fprintf('    %-14s', 'zone');  fprintf(' %14s', F{:, 1});  fprintf('   most probable\n');
trueF = zeros(nm, 1);
for zi = 1:numel(P.Zones)
    idx = P.Zones(zi).top:P.Zones(zi).base;
    kz = find(strcmpi(F(:, 1), P.Zones(zi).name));  trueF(idx) = kz;
    fprintf('    %-14s', P.Zones(zi).name);  fprintf(' %14.2f', mean(Pf(idx, :), 1));
    [~, kb] = max(mean(Pf(idx, :), 1));  fprintf('   %s\n', F{kb, 1});
end
if all(trueF > 0)
    fprintf('Samples classified correctly (most probable facies): %.0f%%\n', 100*mean(mapF == trueF));
    for k = 1:nF
        fprintf('  true %-14s -> classified as: ', F{k, 1});
        fprintf('%s %.0f%%  ', F{1, 1}(1:5), 100*mean(mapF(trueF == k) == 1));
        for k2 = 2:nF, fprintf('%s %.0f%%  ', F{k2, 1}(1:min(5, end)), 100*mean(mapF(trueF == k) == k2)); end
        fprintf('\n');
    end
end

% petrophysics (the "prior mean" line shows the facies-mixture prior)
P.mprior = reshape(muF*p0', 3, 1);  P.mprior = kron(P.mprior, ones(nm, 1));
Results = ReportResults(P, Samples, 'Facies MCMC', []);

figure('Name', 'Facies probabilities', 'Color', 'w');
subplot(1, 2, 1);
area(P.Time, Pf);  view(90, 90);  xlim([P.Time(1), P.Time(end)]);  ylim([0 1]);
legend(F(:, 1), 'Location', 'southoutside');  ylabel('probability');  xlabel('Time (s)');  title('Posterior facies probabilities')
subplot(1, 2, 2);
imagesc(1, P.Time, trueF);  colormap(gca, lines(nF));  clim([0.5, nF + 0.5]);
title('True facies');  set(gca, 'XTick', []);  ylabel('Time (s)')

%% ======================================================================
function [mu, sd] = PriorOf(fac, muF, sdF, nm)
% logit-space prior mean and std of [phi; clay; sw] given the facies column
mu = [muF(1, fac)'; muF(2, fac)'; muF(3, fac)'];
sd = [sdF(1, fac)'; sdF(2, fac)'; sdF(3, fac)'];
mu = reshape(mu, 3*nm, 1);  sd = reshape(sd, 3*nm, 1);
end

function [U, g] = Potential(x, P, mu, sd)
[gx, ~, misfit] = FAVOGradient(x, P.dObs, P.varErr, P.op, P.bnd);
r = (x - mu)./sd;
U = misfit + 0.5*(r'*r);
g = gx + r./sd;
end

function fac = SampleFacies(x, muF, sdF, T, p0, nm)
% forward-filtering backward-sampling of the facies Markov chain
nF = size(muF, 2);
X3 = [x(1:nm), x(nm+1:2*nm), x(2*nm+1:3*nm)];                 % nm x 3
logE = zeros(nm, nF);
for k = 1:nF
    logE(:, k) = -0.5*sum(((X3 - muF(:, k)')./sdF(:, k)').^2, 2) - sum(log(sdF(:, k)));
end
E = exp(logE - max(logE, [], 2));
A = zeros(nm, nF);
a = p0.*E(1, :);  A(1, :) = a/sum(a);
for i = 2:nm
    a = (A(i-1, :)*T).*E(i, :);  A(i, :) = a/sum(a);
end
fac = zeros(nm, 1);
fac(nm) = find(rand < cumsum(A(nm, :)), 1);
for i = nm-1:-1:1
    w = A(i, :).*T(:, fac(i+1))';
    fac(i) = find(rand < cumsum(w/sum(w)), 1);
end
end
