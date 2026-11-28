%% Adaptive ES-MDA (Le, Emerick & Reynolds 2016) vs. standard ES-MDA
% Standard ES-MDA fixes the number of assimilations Na and the inflation
% factors alpha in advance (here alpha = Na). Le et al. (2016) choose
% alpha adaptively at every step, which damps the early, over-correcting
% updates:
%   ES-MDA-RS  (restricted step): start from alpha = 0.25 * mean normalised
%              data misfit and double alpha until no parameter of any member
%              changes by more than 2 prior standard deviations.
%   ES-MDA-RLM (regularising Levenberg-Marquardt; Hanke 1997, Iglesias &
%              Dawson 2013): double alpha until, for every member,
%              rho^2 |Cd^-1/2 (d_uc - d)|^2 <= alpha^2 |Cd^-1/2 (Cdd + alpha Cd)^-1 (d_uc - d)|^2.
% Both stop when sum(1/alpha) = 1 (the last alpha is raised to make it
% exact), which keeps the correct sampling of the linear-Gaussian case.
% All three methods start from the same prior ensemble.
%
% Uses the core modules in ../FAVO_Inversion. Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));

cfg = DefaultConfig();
cfg.forwardModel = 'FAVO';               % 'FAVO' | 'AVO'

nEns     = 500;                          % ensemble size
nAssim   = 4;                            % standard ES-MDA: Na (alpha = Na)
maxSteps = 30;                           % safety limit for the adaptive methods
rho      = 0.5;                          % ES-MDA-RLM parameter (0 < rho < 1)
maxDev   = 2;                            % ES-MDA-RS: max change in prior standard deviations

%% Problem and a common prior ensemble
rng(cfg.seed);
P = ProblemSetup(cfg);
M0 = P.mprior + P.Lm*randn(P.nPar, nEns);
D0 = zeros(numel(P.dObs), nEns);
for i = 1:nEns, D0(:, i) = P.fwd(M0(:, i)); end
sigPrior = sqrt(sum(P.Lm.^2, 2));        % prior std of every parameter (logit space)
xTrue = [InvUtils.ToLogit(P.PhiLog, P.bnd(1, :)); InvUtils.ToLogit(P.ClayLog, P.bnd(2, :)); InvUtils.ToLogit(P.SwLog, P.bnd(3, :))];

methods = {'ES-MDA', 'ES-MDA-RS', 'ES-MDA-RLM'};
Out = struct();
for k = 1:numel(methods)
    rng(cfg.seed + k);
    M = M0;  D = D0;  beta = 0;  alphas = [];
    while beta < 1 - 1e-12 && numel(alphas) < maxSteps
        switch methods{k}
            case 'ES-MDA'
                alpha = nAssim;
            otherwise                    % initial guess from the normalised data misfit (Le et al. eq. 7-8)
                ON = mean(sum((D - P.dObs).^2./P.varErr, 1))/(2*numel(P.dObs));
                alpha = max(0.25*ON, 1e-3);
        end
        while true
            final = beta + 1/alpha >= 1 - 1e-12;
            if final, alpha = 1/(1 - beta); end
            Duc = P.dObs + sqrt(alpha*P.varErr).*randn(numel(P.dObs), nEns);   % perturbed data
            [Mnew, X] = Analysis(M, D, Duc, alpha, P.varErr);
            ok = true;
            switch methods{k}
                case 'ES-MDA-RS'
                    ok = all(abs(Mnew - M) <= maxDev*sigPrior, 'all');
                case 'ES-MDA-RLM'
                    lhs = rho^2*sum((Duc - D).^2./P.varErr, 1);
                    rhs = alpha^2*sum(X.^2.*P.varErr, 1);                % |Cd^-1/2 (Cdd + aCd)^-1 r|^2
                    ok = all(lhs <= rhs);
            end
            if ok || alpha > 1e12, break; end
            alpha = 2*alpha;                                              % damp more and redo
        end
        M = Mnew;  beta = beta + 1/alpha;  alphas(end+1) = alpha; %#ok<SAGROW>
        for i = 1:nEns, D(:, i) = P.fwd(M(:, i)); end
    end
    Out.(strrep(methods{k}, '-', '_')) = M;
    % diagnostics
    [~, ~, Sw] = InvUtils.Unpack(M, P.bnd);
    rough = mean(mean(abs(diff(Sw, 2)), 1));                              % roughness of members
    Rm = mean(abs(M - xTrue)./sigPrior, 'all');                           % Le et al. eq. 40 (logit space)
    fprintf('\n===== %s: %d steps, alphas %s\n', methods{k}, numel(alphas), mat2str(round(alphas, 3, 'significant')));
    fprintf('  data misfit of members: mean normalised %.2f (1 = noise level); ensemble-mean data RMS %.2e\n', ...
        mean(sum((D - P.dObs).^2./P.varErr, 1))/numel(P.dObs), rms(P.dObs - mean(D, 2)));
    fprintf('  member roughness of Sw (mean |2nd difference|) %.3f (true log %.3f); distance to truth R = %.2f prior std\n', ...
        rough, mean(abs(diff(P.SwLog, 2))), Rm);
    ReportResults(P, M, methods{k});
    if k < numel(methods), close all; end
end

%% ======================================================================
function [Mnew, X] = Analysis(M, D, Duc, alpha, varErr)
% ES analysis step with given perturbed data; X = (Cdd + alpha*Cd)^-1 (Duc - D)
nEns = size(M, 2);
dM = (M - mean(M, 2))/sqrt(nEns - 1);
dD = (D - mean(D, 2))/sqrt(nEns - 1);
X = (dD*dD' + diag(alpha*varErr)) \ (Duc - D);
Mnew = M + dM*(dD'*X);
end
