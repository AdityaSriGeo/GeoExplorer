%% Delayed-acceptance MCMC: a cheap model screens proposals for FAVO
% Two-stage Metropolis-Hastings (Christen & Fox 2005). Each proposal is
% first tested with a cheap coarse model. Only proposals that pass are
% evaluated with the expensive FAVO model (FAVOForward, about 1.4 ms) and
% accepted or rejected with a corrected ratio, so the chain samples the
% exact FAVO posterior:
%   stage 1: a1 = min(1, pi_c(z') / pi_c(z))
%   stage 2: a2 = min(1, [pi_f(z') pi_c(z)] / [pi_f(z) pi_c(z')])
% pi_c is the posterior with the coarse model and pi_f with the fine model.
% Coarse model options (coarseModel):
%   'linearised' - first-order Taylor expansion of FAVOForward at the MAP
%                  (Christen & Fox 2005); one matrix-vector product
%   'AVO'        - AVOForward plus a constant model-error offset (the
%                  FAVO - AVO difference at the MAP; Cui et al. 2011)
%
% For comparison, plain random-walk Metropolis is run with the same
% proposal for the same wall-clock time, and the effective sample sizes
% per second are compared.
%
% Uses the core modules in ../FAVO_Inversion. Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';               % fine model

% --- coarse model for stage 1 ---
coarseModel = 'linearised';              % 'linearised': Taylor expansion of FAVO at the MAP (about 0.05 ms)
                                         % 'AVO': AVOForward + constant offset (about 0.2 ms). AVO lacks the
                                         % frequency dependence on Sw, so it is a poor screen for FAVO: in
                                         % tests only about 6% of the proposals it passed survived stage 2,
                                         % and DA was slower than plain random-walk Metropolis.

% --- sampler settings ---
nIter      = 150000;                     % delayed-acceptance iterations
nBurn      = 20000;                      % burn-in (scale adaptation only here)
thin       = 10;
adaptEvery = 500;  adaptGain = 3;
adaptTo    = 'stage1';                   % 'stage1': tune the step to the coarse (AVO) pass rate
                                         % 'overall': tune it to the overall acceptance, as plain RW
targetAcc  = 0.234;                      % target rate for the chosen statistic
runPlainRW = true;                       % also run plain random-walk Metropolis for the same time

%% Problem, fine and coarse models
rng(cfg.seed);
P = ProblemSetup(cfg);
fine = P.fwd;
[xMap, ~, zMap, Hz] = InvUtils.GaussNewtonMAP(P.mprior, P.Lm, P.dObs, P.varErr, fine, 6);
dMap = fine(xMap);
switch coarseModel
    case 'linearised'
        % first-order Taylor expansion of FAVOForward at the MAP (Christen & Fox 2005)
        J = InvUtils.FDJacobian(fine, xMap, dMap);
        coarse = @(x) dMap + J*(x - xMap);
    case 'AVO'
        % AVOForward with a constant model-error correction (Cui et al. 2011)
        offset = dMap - AVOOfLogit(xMap, P);
        coarse = @(x) AVOOfLogit(x, P) + offset;
        fprintf('FAVO - AVO difference at the MAP: rms %.2e (noise %.1e)\n', rms(offset), cfg.noiseStd);
end

Cz0 = inv(Hz);  Cz0 = (Cz0 + Cz0')/2;
logLik = @(d) -0.5*sum((P.dObs - d).^2./P.varErr);
nz = numel(zMap);

%% Delayed-acceptance chain
scale = 2.38^2/nz;  L0 = chol(Cz0, 'lower');
Lprop = sqrt(scale)*L0;  LxProp = P.Lm*Lprop;   % proposal in z and the same step in x
z = zMap;  x = P.mprior + P.Lm*z;
lpf = logLik(fine(x)) - 0.5*(z'*z);
lpc = logLik(coarse(x)) - 0.5*(z'*z);
nKeep = floor((nIter - nBurn)/thin);
Samples = zeros(P.nPar, nKeep);  ks = 0;
nStage1 = 0;  nFine = 0;  nAcc = 0;  nWin = 0;
tic
for it = 1:nIter
    r = randn(nz, 1);
    zc = z + Lprop*r;  xc = x + LxProp*r;
    lpcC = logLik(coarse(xc)) - 0.5*(zc'*zc);
    if log(rand) < lpcC - lpc                     % stage 1 (coarse)
        nStage1 = nStage1 + 1;
        if strcmp(adaptTo, 'stage1'), nWin = nWin + 1; end
        lpfC = logLik(fine(xc)) - 0.5*(zc'*zc);  nFine = nFine + 1;
        if log(rand) < (lpfC - lpf) - (lpcC - lpc) % stage 2 (fine, corrected)
            z = zc;  x = xc;  lpf = lpfC;  lpc = lpcC;
            nAcc = nAcc + 1;
            if strcmp(adaptTo, 'overall'), nWin = nWin + 1; end
        end
    end
    if it <= nBurn
        if mod(it, adaptEvery) == 0
            scale = scale*exp(adaptGain*(nWin/adaptEvery - targetAcc));  nWin = 0;
            Lprop = sqrt(scale)*L0;  LxProp = P.Lm*Lprop;
        end
        if it == nBurn, nStage1 = 0;  nFine = 0;  nAcc = 0; end
    elseif mod(it - nBurn, thin) == 0
        ks = ks + 1;  Samples(:, ks) = x;
    end
end
tDA = toc;
nPost = nIter - nBurn;
fprintf(['Delayed acceptance: %d iterations in %.1f s. After burn-in: stage-1 pass rate %.2f, ' ...
    'overall acceptance %.2f, stage-2 acceptance %.2f, fine-model runs %.0f%% of iterations\n'], ...
    nIter, tDA, nStage1/nPost, nAcc/nPost, nAcc/max(nFine, 1), 100*nFine/nPost);

%% Results
Results = ReportResults(P, Samples, 'DA-MCMC', xMap);
essDA = InvUtils.EffectiveSampleSize(Samples);
fprintf('DA-MCMC: ESS median %.0f, min %.0f; median ESS per second %.2f\n', median(essDA), min(essDA), median(essDA)/tDA);

%% Plain random-walk Metropolis for the same wall-clock time
if runPlainRW
    rng(cfg.seed + 1);
    % plain RW: same proposal shape, its own step adapted to 0.234 acceptance during its burn-in
    sRW = 2.38^2/nz;  LpRW = sqrt(sRW)*L0;  LxRW = P.Lm*LpRW;
    z = zMap;  x = P.mprior + P.Lm*z;  lpf = logLik(fine(x)) - 0.5*(z'*z);
    RW = zeros(P.nPar, ceil(nIter/thin));  nRW = 0;  it = 0;  aw = 0;  tic
    while toc < tDA
        it = it + 1;
        r = randn(nz, 1);  zc = z + LpRW*r;  xc = x + LxRW*r;
        lpfC = logLik(fine(xc)) - 0.5*(zc'*zc);
        if log(rand) < lpfC - lpf, z = zc;  x = xc;  lpf = lpfC;  aw = aw + 1; end
        if it <= nBurn
            if mod(it, adaptEvery) == 0
                sRW = sRW*exp(adaptGain*(aw/adaptEvery - 0.234));  aw = 0;
                LpRW = sqrt(sRW)*L0;  LxRW = P.Lm*LpRW;
            end
        elseif mod(it - nBurn, thin) == 0
            nRW = nRW + 1;  RW(:, nRW) = x;
        end
    end
    RW = RW(:, 1:nRW);
    essRW = InvUtils.EffectiveSampleSize(RW);
    fprintf('Plain RW in the same %.0f s: %d iterations, ESS median %.0f, min %.0f; median ESS per second %.2f\n', ...
        tDA, it, median(essRW), min(essRW), median(essRW)/tDA);
    fprintf('Speed-up of delayed acceptance (median ESS per second): %.1fx\n', median(essDA)/max(median(essRW), eps));
end

%% ======================================================================
function d = AVOOfLogit(x, P)
[phi, clay, sw] = InvUtils.Unpack(x, P.bnd);
d = AVOForward(phi, clay, sw, P.op);
end
