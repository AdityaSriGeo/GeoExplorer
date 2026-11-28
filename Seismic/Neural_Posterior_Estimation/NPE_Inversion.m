%% Neural posterior estimation (amortised simulation-based inference)
% A neural network learns the posterior of water saturation directly from
% simulated data (Papamakarios & Murray 2016; Cranmer et al. 2020). Once
% trained, it returns the posterior for any new data set in milliseconds,
% with no inversion run: inference is "amortised" over many traces.
%
%   1. Simulate: draw models from the prior, run FAVOForward, add noise.
%   2. Train: a multilayer perceptron maps the data to a Gaussian posterior
%      (mean and log-variance) of
%        - logit(Sw) at every time sample, and
%        - the zone-average Sw of every zone (if the data file has Zones),
%      by minimising the Gaussian negative log-likelihood.
%   3. Check: on held-out simulations the 90% intervals should contain the
%      truth about 90% of the time (calibration).
%   4. Apply: evaluate the network on the observed data.
% The network, its training (Adam) and back-propagation are written in
% plain MATLAB (no Deep Learning Toolbox).
%
% Limitation: the per-sample output is a set of independent Gaussian
% marginals, so correlations between samples are not represented. That is
% why zone averages are learned as separate outputs.
%
% Uses the core modules in ../FAVO_Inversion. Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';

nTrain  = 20000;  nVal = 2000;           % simulations
nHidden = [256, 256];                    % hidden layer widths
nEpochs = 60;  batch = 256;  lr = 1e-3;  % Adam training

%% Problem
rng(cfg.seed);
P = ProblemSetup(cfg);
nm = P.nm;  nZ = numel(P.Zones);

%% 1. Simulate training and validation sets from the prior
nSim = nTrain + nVal;
Xd = zeros(numel(P.dObs), nSim);  Y = zeros(nm + nZ, nSim);
tic
for k = 1:nSim
    x = P.mprior + P.Lm*randn(P.nPar, 1);
    Xd(:, k) = P.fwd(x) + cfg.noiseStd*randn(numel(P.dObs), 1);
    [~, ~, sw] = InvUtils.Unpack(x, P.bnd);
    Y(1:nm, k) = x(2*nm+1:3*nm);                             % logit(Sw) per sample
    for zi = 1:nZ
        Y(nm + zi, k) = mean(sw(P.Zones(zi).top:P.Zones(zi).base));  % zone-average Sw
    end
end
fprintf('Simulated %d data sets in %.1f s\n', nSim, toc);

% normalise inputs and targets
muX = mean(Xd(:, 1:nTrain), 2);  sdX = std(Xd(:, 1:nTrain), 0, 2) + 1e-8;
muY = mean(Y(:, 1:nTrain), 2);   sdY = std(Y(:, 1:nTrain), 0, 2) + 1e-8;
Xn = (Xd - muX)./sdX;  Yn = (Y - muY)./sdY;
Xtr = Xn(:, 1:nTrain);  Ytr = Yn(:, 1:nTrain);
Xva = Xn(:, nTrain+1:end);  Yva = Yn(:, nTrain+1:end);

%% 2. Train the network (Gaussian negative log-likelihood, Adam)
nOut = size(Y, 1);
sizes = [size(Xn, 1), nHidden, 2*nOut];
net = InitNet(sizes);
adam = InitAdam(net);
tic
for ep = 1:nEpochs
    perm = randperm(nTrain);
    for b = 1:floor(nTrain/batch)
        idx = perm((b-1)*batch+1:b*batch);
        [~, grads] = LossAndGrad(net, Xtr(:, idx), Ytr(:, idx));
        [net, adam] = AdamStep(net, grads, adam, lr);
    end
    if mod(ep, 10) == 0
        fprintf('epoch %3d: training NLL %.3f, validation NLL %.3f\n', ep, ...
            LossAndGrad(net, Xtr(:, 1:2000), Ytr(:, 1:2000)), LossAndGrad(net, Xva, Yva));
    end
end
fprintf('Training: %.1f s\n', toc);

%% 3. Calibration on held-out simulations
[mu, lv] = Predict(net, Xva);
z90 = 1.645;
inside = abs(Yva - mu) <= z90*exp(0.5*lv);
fprintf('Held-out calibration: coverage of the 90%% intervals, per-sample logit(Sw) %.2f, zone averages %.2f (ideal 0.90)\n', ...
    mean(inside(1:nm, :), 'all'), mean(inside(nm+1:end, :), 'all'));
rmseNet = sqrt(mean(((mu - Yva).*sdY).^2, 2));  rmsePrior = std(Y(:, nTrain+1:end), 0, 2);
fprintf('Held-out RMS error of zone-average Sw: network %.3f vs prior %.3f\n', ...
    mean(rmseNet(nm+1:end)), mean(rmsePrior(nm+1:end)));

%% 4. Apply to the observed data
tic
[muO, lvO] = Predict(net, (P.dObs - muX)./sdX);
fprintf('Posterior for the observed data in %.1f ms\n', 1e3*toc);
mO = muO.*sdY + muY;  sO = exp(0.5*lvO).*sdY;
SwMean = InvUtils.FromLogit(mO(1:nm), P.bnd(3, :));
SwLo = InvUtils.FromLogit(mO(1:nm) - z90*sO(1:nm), P.bnd(3, :));
SwHi = InvUtils.FromLogit(mO(1:nm) + z90*sO(1:nm), P.bnd(3, :));
if P.hasSw
    tIn = P.SwLog >= SwLo & P.SwLog <= SwHi;
    b = P.bnd(3, :);  interior = P.SwLog < b(2) - 0.01*(b(2) - b(1));
    fprintf('[NPE] Sw RMS error %.3f, correlation %.2f; coverage of the log by the 90%% interval: all %.2f, away from bounds %.2f\n', ...
        rms(SwMean - P.SwLog), InvUtils.Corr(SwMean, P.SwLog), mean(tIn), mean(tIn(interior)));
end
if nZ > 0
    fprintf('[NPE] zone-average water saturation (learned directly):\n');
    fprintf('    %-14s %7s %10s %16s %10s\n', 'zone', 'true Sw', 'post mean', 'P5-P95', 'P(Sw<0.5)');
    for zi = 1:nZ
        m = mO(nm + zi);  s = sO(nm + zi);
        trueSw = NaN;  if P.hasSw, trueSw = mean(P.SwLog(P.Zones(zi).top:P.Zones(zi).base)); end
        fprintf('    %-14s %7.2f %10.2f %7.2f - %5.2f %10.2f\n', P.Zones(zi).name, trueSw, m, ...
            m - z90*s, m + z90*s, 0.5*erfc((m - 0.5)/(s*sqrt(2))));
    end
end

figure('Name', 'Neural posterior estimate of Sw', 'Color', 'w');
fill([SwLo; flipud(SwHi)], [P.Time; flipud(P.Time)], [0.8 0.7 1], 'EdgeColor', 'none');  hold on
if P.hasSw, plot(P.SwLog, P.Time, 'k', 'LineWidth', 1.5); end
plot(SwMean, P.Time, 'Color', [0.4 0 0.6], 'LineWidth', 2);
set(gca, 'YDir', 'reverse');  axis tight;  grid on;  box on
xlabel('Water saturation');  ylabel('Time (s)');  legend({'P5-P95', 'Log', 'NPE mean'}, 'Location', 'best');

%% ======================================================================
%  Multilayer perceptron with tanh hidden layers, Gaussian output
%  ======================================================================
function net = InitNet(sizes)
for l = 1:numel(sizes) - 1
    net.W{l} = randn(sizes(l+1), sizes(l))*sqrt(1/sizes(l));
    net.b{l} = zeros(sizes(l+1), 1);
end
end

function [mu, lv, cache] = Forward(net, X)
nL = numel(net.W);  A = X;  cache.A = {X};
for l = 1:nL
    Zl = net.W{l}*A + net.b{l};
    if l < nL, A = tanh(Zl); else, A = Zl; end
    cache.A{l+1} = A;
end
nOut = size(A, 1)/2;
mu = A(1:nOut, :);
lv = max(min(A(nOut+1:end, :), 6), -10);       % clamp the log-variance
end

function [mu, lv] = Predict(net, X)
[mu, lv] = Forward(net, X);
end

function [L, grads] = LossAndGrad(net, X, Y)
[mu, lv, c] = Forward(net, X);
n = size(X, 2);
iv = exp(-lv);
L = 0.5*mean(sum(lv + (Y - mu).^2.*iv, 1));    % Gaussian NLL (constant dropped)
if nargout < 2, return; end
dmu = -(Y - mu).*iv/n;
dlv = 0.5*(1 - (Y - mu).^2.*iv)/n;
dA = [dmu; dlv];
nL = numel(net.W);
for l = nL:-1:1
    if l < nL, dZ = dA.*(1 - c.A{l+1}.^2); else, dZ = dA; end
    grads.W{l} = dZ*c.A{l}';
    grads.b{l} = sum(dZ, 2);
    dA = net.W{l}'*dZ;
end
end

function adam = InitAdam(net)
for l = 1:numel(net.W)
    adam.mW{l} = 0*net.W{l};  adam.vW{l} = 0*net.W{l};
    adam.mb{l} = 0*net.b{l};  adam.vb{l} = 0*net.b{l};
end
adam.t = 0;
end

function [net, adam] = AdamStep(net, g, adam, lr)
b1 = 0.9;  b2 = 0.999;  ep = 1e-8;  adam.t = adam.t + 1;  t = adam.t;
for l = 1:numel(net.W)
    adam.mW{l} = b1*adam.mW{l} + (1-b1)*g.W{l};  adam.vW{l} = b2*adam.vW{l} + (1-b2)*g.W{l}.^2;
    adam.mb{l} = b1*adam.mb{l} + (1-b1)*g.b{l};  adam.vb{l} = b2*adam.vb{l} + (1-b2)*g.b{l}.^2;
    net.W{l} = net.W{l} - lr*(adam.mW{l}/(1-b1^t))./(sqrt(adam.vW{l}/(1-b2^t)) + ep);
    net.b{l} = net.b{l} - lr*(adam.mb{l}/(1-b1^t))./(sqrt(adam.vb{l}/(1-b2^t)) + ep);
end
end
