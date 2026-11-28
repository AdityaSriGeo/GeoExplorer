%% Petrophysical AVO / FAVO inversion with MCMC (adaptive Metropolis)
% Estimates porosity, clay volume and water saturation at every time sample
% from pre-stack angle stacks by sampling the posterior with Markov chain
% Monte Carlo.
%
% The forward model is chosen with cfg.forwardModel:
%   'FAVO' - FAVOForward: frequency-dependent AVO; velocities from the
%            rock-physics model at every frequency (velocity dispersion).
%   'AVO'  - AVOForward: conventional AVO; velocities at f0 only.
% Both use RockPhysicsModel (soft/stiff sand + Gassmann, uniform or patchy
% saturation). All settings are in DefaultConfig; override them below.
%
% Sampler: random-walk Metropolis in whitened logit coordinates
% x = mprior + Lm*z, z ~ N(0, I). The chain starts at the Gauss-Newton MAP,
% and proposals use the linearised posterior covariance (the mass-matrix
% idea of Fichtner et al. 2019 and Aleardi & Salusti 2020). During burn-in
% the proposal scale adapts towards the target acceptance rate, and
% optionally the covariance too (adaptCov; Haario et al. 2001). After
% burn-in the chain is a standard Metropolis chain.
%
% Files: DefaultConfig, ProblemSetup, RockPhysicsModel, FAVOForward,
% AVOForward, SeismicSetup, SpectralDecomposition, ElasticAttributes,
% InvUtils, ReportResults. Base MATLAB only.

clear; close all; clc

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';               % 'FAVO' | 'AVO'
% e.g. cfg.rp.dryModel = 'soft';  cfg.rp.fluidModel = 'uniform';  cfg.dataSource = 'file';

% --- MCMC settings ---
nIter      = 120000;                     % total iterations (FAVO: about 1.5 ms each)
nBurn      = 20000;                      % burn-in (adaptation only here)
thin       = 10;                         % keep every thin-th sample
adaptEvery = 500;                        % adaptation interval during burn-in
adaptGain  = 3;                          % scale <- scale*exp(adaptGain*(acceptance - targetAcc))
targetAcc  = 0.234;                      % target acceptance rate
adaptCov   = false;                      % also adapt the covariance from burn-in samples
% With ~300 unknowns and a non-linear rock-physics model, random-walk
% Metropolis mixes slowly: in tests the effective sample size was about
% 20-25 per parameter for 120000 iterations (enough for means and rough
% P5-P95, not for tails). Increase nIter for production runs; a
% gradient-based sampler (HMC; Fichtner et al. 2019, Aleardi & Salusti 2020) mixes better.

%% Problem: data, forward model, prior
rng(cfg.seed);
P = ProblemSetup(cfg);

%% Linearised posterior: starting point and proposal shape
[xMap, ~, zMap, Hz] = InvUtils.GaussNewtonMAP(P.mprior, P.Lm, P.dObs, P.varErr, P.fwd, 6);
Cz0 = inv(Hz);  Cz0 = (Cz0 + Cz0')/2;

%% MCMC
logPost = @(z, d) -0.5*sum((P.dObs - d).^2./P.varErr) - 0.5*(z'*z);
nz = numel(zMap);
scale = 2.38^2/nz;                                   % optimal random-walk scaling
Lprop = chol(scale*Cz0 + 1e-12*eye(nz), 'lower');

z = zMap;  x = P.mprior + P.Lm*z;  lp = logPost(z, P.fwd(x));
nKeep = floor((nIter - nBurn)/thin);
Samples = zeros(P.nPar, nKeep);
burnZ = zeros(nz, floor(nBurn/thin));
lpTrace = zeros(nIter, 1);  accept = false(nIter, 1);
nAccWin = 0;  kb = 0;  ks = 0;
tic
for it = 1:nIter
    zc = z + Lprop*randn(nz, 1);
    xc = P.mprior + P.Lm*zc;
    lpc = logPost(zc, P.fwd(xc));
    if log(rand) < lpc - lp
        z = zc;  x = xc;  lp = lpc;  accept(it) = true;  nAccWin = nAccWin + 1;
    end
    lpTrace(it) = lp;
    if it <= nBurn
        if mod(it, thin) == 0, kb = kb + 1;  burnZ(:, kb) = z; end
        if mod(it, adaptEvery) == 0
            acc = nAccWin/adaptEvery;  nAccWin = 0;
            scale = scale*exp(adaptGain*(acc - targetAcc));
            hist = burnZ(:, max(1, kb - floor(10000/thin)):kb);
            w = adaptCov*min(1, size(hist, 2)/(5*nz));
            C = (1 - w)*Cz0 + w*cov(hist');
            Lprop = chol(scale*((C + C')/2) + 1e-12*eye(nz), 'lower');
            fprintf('burn-in %6d/%d: acceptance %.2f, scale x%.2f\n', it, nBurn, acc, scale/(2.38^2/nz));
        end
    elseif mod(it - nBurn, thin) == 0
        ks = ks + 1;  Samples(:, ks) = x;
    end
end
fprintf('MCMC: %d iterations in %.1f s, acceptance after burn-in %.3f\n', nIter, toc, mean(accept(nBurn+1:end)));

%% Results
Results = ReportResults(P, Samples, 'MCMC', xMap);

% convergence diagnostics
ess = EffectiveSampleSize(Samples);
fprintf('Effective sample size (of %d kept): min %.0f, median %.0f\n', nKeep, min(ess), median(ess));
pGas = mean(Results.Sw < 0.5, 2);                   % probability of Sw < 0.5
[~, iMid] = max(pGas);
figure('Name', 'MCMC diagnostics', 'Color', 'w');
subplot(2, 2, 1);
plot(lpTrace, 'k');  xline(nBurn, 'r--', 'end of burn-in');
ylabel('log posterior');  xlabel('iteration');  grid on;  axis tight
subplot(2, 2, 2);
plot(Results.Sw(iMid, :), 'b');  grid on;  axis tight
ylabel(sprintf('S_w at %.3f s', P.Time(iMid)));  xlabel(sprintf('kept sample (every %d-th)', thin));
subplot(2, 2, 3);
histogram(ess, 30);  xlabel('effective sample size per parameter');  ylabel('count');  grid on
subplot(2, 2, 4);
plot(pGas, P.Time, 'b', 'LineWidth', 2);  set(gca, 'YDir', 'reverse');  grid on;  box on
xlim([0 1]);  xlabel('P(S_w < 0.5)');  ylabel('Time (s)');

%% ======================================================================
function ess = EffectiveSampleSize(X)
% effective sample size of each row of X (Geyer initial positive sequence)
[np, n] = size(X);
ess = zeros(np, 1);
Xc = X - mean(X, 2);
nf = 2^nextpow2(2*n);
F = fft(Xc, nf, 2);
ac = real(ifft(F.*conj(F), [], 2));
ac = ac(:, 1:n)./max(ac(:, 1), eps);
for i = 1:np
    s = 0;
    for k = 1:2:n-1                      % pairs (lag 0 + lag 1), (lag 2 + lag 3), ...
        pairSum = ac(i, k) + ac(i, k+1);
        if pairSum < 0, break; end
        s = s + pairSum;
    end
    ess(i) = n/max(1, -1 + 2*s);
end
end
