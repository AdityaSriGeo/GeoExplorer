function P = ProblemSetup(cfg)
% PROBLEMSETUP  Reads the data, builds the seismic operators, the observed
% (or synthetic) data, the forward-model handle and the prior.
%   P = ProblemSetup(cfg), cfg from DefaultConfig.
%   P.fwd(x) maps a logit model vector x = [phi; clay; sw] to the stacked
%   angle traces with the forward model cfg.forwardModel ('FAVO' | 'AVO').

bnd = cfg.bnd;
S = load(cfg.dataFile);
if ~all(isfield(S, {'Phi', 'Clay', 'Time', 'TimeSeis'}))
    error('The data file needs Phi, Clay, Time and TimeSeis.');
end
P.Time = S.Time(:);  P.TimeSeis = S.TimeSeis(:);
dt = P.TimeSeis(2) - P.TimeSeis(1);
nm = numel(P.Time);  nd = nm - 1;  ntheta = numel(cfg.theta);
P.nm = nm;  P.nd = nd;  P.ntheta = ntheta;

P.PhiLog  = InvUtils.Clip(S.Phi(:),  bnd(1, :));
P.ClayLog = InvUtils.Clip(S.Clay(:), bnd(2, :));
P.hasSw = isfield(S, 'Sw');
if P.hasSw, P.SwLog = InvUtils.Clip(S.Sw(:), bnd(3, :)); end
P.hasElastic = all(isfield(S, {'Vp', 'Vs', 'Rho'}));
if P.hasElastic, P.VpLog = S.Vp(:);  P.VsLog = S.Vs(:);  P.RhoLog = S.Rho(:); end
P.Zones = [];
if isfield(S, 'Zones'), P.Zones = S.Zones; end

op = SeismicSetup(dt, nd, cfg);

% rock-physics model applied to the logs vs. the elastic logs (calibration check)
if P.hasSw && P.hasElastic
    [VpRP, VsRP, RhoRP] = RockPhysicsModel(P.PhiLog, P.ClayLog, P.SwLog, cfg.f0, cfg.rp);
    fprintf('Rock-physics model (%s sand, %s) vs. elastic logs, RMS difference: Vp %.3f km/s, Vs %.3f km/s, Rho %.3f g/cc\n', ...
        cfg.rp.dryModel, cfg.rp.fluidModel, rms(VpRP - P.VpLog), rms(VsRP - P.VsLog), rms(RhoRP - P.RhoLog));
end

% forward model used by the inversion
switch upper(cfg.forwardModel)
    case 'FAVO', physFwd = @(phi, clay, sw) FAVOForward(phi, clay, sw, op);
    case 'AVO',  physFwd = @(phi, clay, sw) AVOForward(phi, clay, sw, op);
    otherwise,   error('cfg.forwardModel must be ''FAVO'' or ''AVO''.');
end
P.fwd = @(x) ApplyForward(physFwd, x, bnd);

% observed data
P.hasTruth = strcmpi(cfg.dataSource, 'synthetic');
if P.hasTruth
    if ~P.hasSw, error('Synthetic mode needs an Sw log.'); end
    % consistency check: without dispersion the two forward engines agree
    rpU = cfg.rp;  rpU.fluidModel = 'uniform';  opU = op;  opU.rp = rpU;
    dF = FAVOForward(P.PhiLog, P.ClayLog, P.SwLog, opU);
    dA = AVOForward(P.PhiLog, P.ClayLog, P.SwLog, opU);
    fprintf('Check FAVOForward vs AVOForward without dispersion: max |diff| = %.2e (data rms %.2e)\n', ...
        max(abs(dF - dA)), rms(dA));
    % "true" data: always the dispersive physics (FAVOForward), plus noise
    P.Seis = reshape(FAVOForward(P.PhiLog, P.ClayLog, P.SwLog, op), nd, ntheta) ...
             + cfg.noiseStd*randn(nd, ntheta);
else
    P.Seis = [S.Snear(:), S.Smid(:), S.Sfar(:)];
    if size(P.Seis, 2) ~= ntheta, error('cfg.theta must list one angle per seismic stack.'); end
end
fprintf('Data: %d samples x %d angles, dt = %g ms, SNR (rms signal / noise std) = %.1f; forward model: %s\n', ...
    nd, ntheta, dt*1e3, rms(P.Seis(:))/cfg.noiseStd, upper(cfg.forwardModel));
P.dComp  = SpectralDecomposition(P.Seis, op);
P.dObs   = P.Seis(:);
P.varErr = cfg.noiseStd^2*ones(size(P.dObs));

% prior in logit space
switch lower(cfg.phiClayPrior)
    case 'well'
        mPhi = P.PhiLog;  mClay = P.ClayLog;
        sPhi = cfg.stdPhi;  sClay = cfg.stdClay;  Lc = cfg.corrLenWell;
    case 'background'
        mPhi  = InvUtils.Clip(movmean(P.PhiLog, 25),  bnd(1, :));
        mClay = InvUtils.Clip(movmean(P.ClayLog, 25), bnd(2, :));
        sPhi = cfg.stdPhiBg;  sClay = cfg.stdClayBg;  Lc = cfg.corrLenBg;
    otherwise
        error('cfg.phiClayPrior must be ''well'' or ''background''.');
end
mSw = cfg.swPriorMean*ones(nm, 1);
P.mprior = [InvUtils.ToLogit(mPhi, bnd(1, :)); InvUtils.ToLogit(mClay, bnd(2, :)); InvUtils.ToLogit(mSw, bnd(3, :))];
% physical std -> logit std through the local slope of the transform
sPhiL  = min(3, sPhi *InvUtils.LogitSlope(mPhi,  bnd(1, :)));
sClayL = min(3, sClay*InvUtils.LogitSlope(mClay, bnd(2, :)));
Cm = blkdiag((sPhiL*sPhiL').*InvUtils.GaussCorr(nm, Lc), ...
             (sClayL*sClayL').*InvUtils.GaussCorr(nm, Lc), ...
             cfg.swPriorStdLogit^2*InvUtils.GaussCorr(nm, cfg.corrLenSw));
P.Lm   = InvUtils.SqrtFactor(Cm);
P.nPar = numel(P.mprior);

P.op = op;  P.bnd = bnd;  P.cfg = cfg;
end

function d = ApplyForward(physFwd, x, bnd)
[phi, clay, sw] = InvUtils.Unpack(x, bnd);
d = physFwd(phi, clay, sw);
end
