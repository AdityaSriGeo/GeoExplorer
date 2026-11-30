classdef DASFlow
% Flow monitoring in wells with DAS (Hartog 2017, Section 9.5.1).
%
%   [cDn, cUp, zc] = DASFlow.TubeWaveSpeeds(X, dt, z, zc, halfWin, minSep, maxLag)
%   [v, c]  = DASFlow.Doppler(cDn, cUp)            flow speed and sound speed
%   cT      = DASFlow.TubeWaveSpeed(alpha, F)      tube-wave speed of a gas-liquid mixture
%   alpha   = DASFlow.GasFraction(cT, F)           inverse of TubeWaveSpeed
%   E       = DASFlow.BandEnergy(X, dt, bands)     rms per channel in frequency bands
%   [Y, tY] = DASFlow.LowFrequency(X, dt, fc, decim)   LF-DAS: low-pass, decimate, integrate
%   a       = DASFlow.ThermalStrainCoeff(P)        strain-equivalent per kelvin
%   [v, tA] = DASFlow.FrontVelocity(Y, tY, z, thr, sep)   speed of a moving thermal front
%
% X is channels x samples of strain rate (or a pressure-proportional DAS signal).

methods (Static)

function [cDn, cUp, zc] = TubeWaveSpeeds(X, dt, z, zc, halfWin, minSep, maxLag)
% Speeds of down- and up-going tube waves in depth windows centred at zc.
% In each window (plus 40 m on either side to keep edge effects away) the
% record is split into 4096-sample Hann-windowed segments and the down- and
% up-going waves are separated by the sign of f*k (DASTools convention).
% Without this separation the tail of one wave's correlation peak shifts
% the other's by tens of microseconds, more than the flow signal. For each
% wave the centre channel is cross-correlated with every channel between
% minSep and halfWin below it (cross-spectra summed over segments), the
% correlation is interpolated 8x by zero-padding the cross-spectrum and the
% peak refined by a parabola. Speeds are 1/slope of the least-squares line
% of lag against distance.
nseg = 4096;  nt = size(X, 2);  ns = floor(nt/nseg);
mL = round(maxLag/dt);  mU = 8*mL;  lags = (-mU:mU)'/8;
hw = 0.5 - 0.5*cos(2*pi*(0:nseg - 1)/(nseg - 1));        % Hann window (row)
fA = DASTools.FreqAxis(nseg, dt);
cDn = nan(size(zc));  cUp = nan(size(zc));
dzc = z(2) - z(1);
for w = 1:numel(zc)
    [~, ic] = min(abs(z - zc(w)));
    chs = find(abs(z - z(ic)) <= halfWin + 40);
    js = find(z - z(ic) <= halfWin & z - z(ic) >= minSep);
    if numel(js) < 3, continue; end
    nch = numel(chs);  nk = 2^nextpow2(4*nch);
    kA = DASTools.FreqAxis(nk, dzc);
    sgn = sign(kA(:)*fA(:)');
    icl = find(chs == ic);  jl = arrayfun(@(j) find(chs == j), js);
    CD = zeros(numel(js), nseg);  CU = zeros(numel(js), nseg);
    for b = 1:ns
        Fk = fft(fft(X(chs, (b - 1)*nseg + (1:nseg)).*hw, nk, 1), [], 2);
        Dn = ifft(Fk.*(sgn < 0), [], 1);  Up = ifft(Fk.*(sgn > 0), [], 1);
        CD = CD + Dn(jl, :).*conj(Dn(icl, :));
        CU = CU + Up(jl, :).*conj(Up(icl, :));
    end
    lagD = zeros(numel(js), 1);  lagU = zeros(numel(js), 1);
    for q = 1:numel(js)
        lagD(q) = DASFlow.PeakLag(DASFlow.Xcorr8(CD(q, :).', mL), lags, true(size(lags)))*dt;
        lagU(q) = DASFlow.PeakLag(DASFlow.Xcorr8(CU(q, :).', mL), lags, true(size(lags)))*dt;
    end
    d = z(js) - z(ic);  d = d(:);
    % below the centre the down-going wave arrives later (lag d/cDn), the
    % up-going wave earlier (lag -d/cUp)
    cDn(w) = 1/(d\lagD);  cUp(w) = 1/(d\(-lagU));
end
end

function [v, c] = Doppler(cDn, cUp)
% Flow speed (positive upwards) and sound speed in the fluid frame: a wave
% travelling with the flow moves at c + v, against it at c - v
% (Section 9.5.1.3).
v = (cUp - cDn)/2;  c = (cUp + cDn)/2;
end

function cT = TubeWaveSpeed(alpha, F)
% Low-frequency tube-wave speed in a fluid-filled hole in an elastic
% formation (White 1983): 1/cT^2 = rho (1/K + 1/mu), for a gas-liquid
% mixture with Wood's (1930) rule: 1/K = alpha/Kg + (1 - alpha)/Kl,
% rho = alpha rhog + (1 - alpha) rhol. F has fields rhol, Kl, rhog, Kg, mu.
K = 1./(alpha./F.Kg + (1 - alpha)./F.Kl);
rho = alpha.*F.rhog + (1 - alpha).*F.rhol;
cT = 1./sqrt(rho.*(1./K + 1./F.mu));
end

function alpha = GasFraction(cT, F)
% Gas volume fraction from the tube-wave speed, on the low-gas branch
% (0 to 10%), where the speed decreases monotonically with gas fraction
% (Section 9.5.1.3 warns the relation is not monotonic overall).
alpha = nan(size(cT));
for i = 1:numel(cT)
    if ~isfinite(cT(i)), continue; end
    f = @(a) DASFlow.TubeWaveSpeed(a, F) - cT(i);
    if f(0) < 0, alpha(i) = 0; continue; end
    if f(0.1) > 0, continue; end
    alpha(i) = fzero(f, [0 0.1]);
end
end

function E = BandEnergy(X, dt, bands)
% Frequency-band energy (Section 9.5.1.2): rms of each channel in each band
% (rows of bands, Hz), from the periodogram. Output channels x bands.
nt = size(X, 2);  f = (0:nt - 1)/(nt*dt);
P = abs(fft(X, [], 2)).^2/nt^2*2;
E = zeros(size(X, 1), size(bands, 1));
for b = 1:size(bands, 1)
    m = f >= bands(b, 1) & f < bands(b, 2);
    E(:, b) = sqrt(sum(P(:, m), 2));
end
end

function [Y, tY] = LowFrequency(X, dt, fc, decim, ref)
% Low-frequency DAS (Section 9.5.1.5): low-pass below fc with a zero-phase
% moving average matched to the decimation, decimate, then integrate strain
% rate in time to strain. Common-mode drift is removed first, estimated as
% the median over the reference channels ref (logical, default all).
% Use quiet reference channels when the signal is present on some
% channels: a median over all channels is shifted by about
% (signal channels / all channels) x noise std at every sample, and the
% time integration accumulates that shift into a bias.
if nargin < 5 || isempty(ref), ref = true(size(X, 1), 1); end
X = X - median(X(ref, :), 1);
Xs = movmean(X, decim, 2);
Y = cumsum(Xs(:, 1:decim:end), 2)*dt*decim;
tY = ((1:size(Y, 2)) - 1)*dt*decim;
if fc < 0.5/(dt*decim)
    Y = movmean(Y, max(1, round(1/(fc*dt*decim))), 2);
end
end

function a = ThermalStrainCoeff(P)
% Strain that gives the same optical phase change as 1 K: (dn/dT + n alpha)/(n xi),
% dn/dT = 1e-5 /K (Hartog 2017 Section 6.7.2), thermal expansion of silica
% alpha = 0.55e-6 /K.
a = (1e-5 + P.n*0.55e-6)/(P.n*P.xi);
end

function [v, tA] = FrontVelocity(Y, tY, z, thr, sep)
% Speed of a thermal front carried by the flow: arrival time on each
% channel where the signal first crosses thr (fraction of its final
% change, linear interpolation); speed from the arrival-time difference of
% channels sep metres apart, assigned to their midpoint.
n = size(Y, 1);  tA = nan(n, 1);
for j = 1:n
    y = Y(j, :) - Y(j, 1);  yf = median(y(end - 10:end));
    if abs(yf) < eps, continue; end
    y = y/yf;
    k = find(y >= thr, 1);
    if isempty(k) || k == 1, continue; end
    tA(j) = tY(k - 1) + (thr - y(k - 1))/(y(k) - y(k - 1))*(tY(k) - tY(k - 1));
end
dz = z(2) - z(1);  g = round(sep/dz);
v = nan(n, 1);
v(1 + g/2:n - g/2) = -sep./(tA(1 + g:n) - tA(1:n - g));   % upward flow: earlier deeper
end

end

methods (Static, Access = private)
function r = Xcorr8(C, mL)
% Cross-correlation at lags -mL..mL samples, interpolated 8x by zero-padding
% the cross-spectrum C (column, length n, FFT order).
n = numel(C);
r = real(ifft([C(1:n/2); zeros(7*n, 1); C(n/2 + 1:end)]));
r = [r(end - 8*mL + 1:end); r(1:8*mL + 1)];
end

function l = PeakLag(r, lags, m)
idx = find(m);  [~, k] = max(r(idx));  k = idx(k);
if k == 1 || k == numel(r), l = lags(k); return; end
den = r(k - 1) - 2*r(k) + r(k + 1);
l = lags(k) + 0.5*(r(k - 1) - r(k + 1))/den*(lags(2) - lags(1));
end
end
end
