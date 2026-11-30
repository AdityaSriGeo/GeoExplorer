classdef DASTools
% DASTOOLS  Processing methods for DAS (distributed acoustic sensing) data.
% All data matrices are channels x time samples (nch x nt) of axial strain
% rate along the fibre. z is the channel depth (m), dt the sample interval (s).
%
% Pre-processing
%   FixBadChannels   - find dead / noisy channels, replace by interpolation
%   CommonMode       - remove noise common to all channels (median over channels)
%   Bandpass         - zero-phase band-pass filter (frequency domain)
%   FKFilter         - f-k fan filter, removes slow waves (tube waves)
% Conversion
%   StrainRateToStrain   - time integration (frequency domain)
%   StrainRateToVelocity - spatial integration along the fibre
% Event detection
%   STALTA, Coincidence  - STA/LTA per channel + network coincidence trigger
%   SemblanceScan        - semblance along hyperbolic moveouts (Porras et al. 2024)
%   TemplateMatch        - multichannel normalised cross-correlation
% Picking, location, magnitude
%   AICPick          - Akaike information criterion onset picker (Maeda 1985)
%   PickPhase        - AIC picks in windows around predicted arrivals, with SNR
%   LocateGrid       - grid-search location in a 1-D homogeneous medium, L1 misfit
%   RelativeMagnitude - magnitude relative to a reference event from amplitudes
% Velocity (VSP)
%   IntervalVelocity - sliding linear regression of travel time against depth
%   XCorrDelays      - sub-sample time delays between neighbouring channels
%   UpDownSeparation - f-k separation of down- and up-going waves
%
% Base MATLAB only (no Signal Processing Toolbox).

methods (Static)

%% ---------------- pre-processing ----------------
function [X, bad] = FixBadChannels(X, zthr)
% Channels whose robust log-RMS is an outlier (dead or very noisy) are
% replaced by linear interpolation between the nearest good channels.
if nargin < 2, zthr = 6; end
r = log(sqrt(mean(X.^2, 2)) + realmin);
med = median(r);  mad = 1.4826*median(abs(r - med));
bad = abs(r - med) > max(zthr*mad, log(2));
good = find(~bad);
X(bad, :) = interp1(good, X(good, :), find(bad), 'linear', 'extrap');
end

function X = CommonMode(X)
% Noise that is identical on every channel (laser phase noise, interrogator
% electronics) is estimated by the median over channels and removed.
X = X - median(X, 1);
end

function X = Bandpass(X, dt, f1, f2)
% Zero-phase band-pass f1-f2 Hz with cosine tapers (0.6 f1 - f1, f2 - 1.3 f2).
nt = size(X, 2);  nf = 2^nextpow2(2*nt);
af = abs(DASTools.FreqAxis(nf, dt));
w = DASTools.Ramp(af, 0.6*f1, f1).*(1 - DASTools.Ramp(af, f2, 1.3*f2));
X = real(ifft(fft(X, nf, 2).*w, [], 2));
X = X(:, 1:nt);
end

function [X, W] = FKFilter(X, dt, dz, cmin)
% Keeps waves whose apparent velocity along the fibre |f/k| is above cmin
% (m/s), with a cosine taper from cmin/1.3 to cmin. Body waves from deep
% sources have |c| >= V >= cmin; tube waves (about 1.5 km/s) are removed.
[nch, nt] = size(X);
nk = 2^nextpow2(2*nch);  nf = 2^nextpow2(2*nt);
k = DASTools.FreqAxis(nk, dz);  f = DASTools.FreqAxis(nf, dt);
c = abs(f(:)'./k(:));  c(isnan(c)) = Inf;
W = DASTools.Ramp(c, cmin/1.3, cmin);
X = real(ifft2(fft2(X, nk, nf).*W));
X = X(1:nch, 1:nt);
end

%% ---------------- conversion ----------------
function E = StrainRateToStrain(X, dt, fmin)
% Strain = time integral of strain rate, done in the frequency domain;
% frequencies below fmin (where integration amplifies drift) are tapered out.
nt = size(X, 2);  nf = 2^nextpow2(2*nt);
f = DASTools.FreqAxis(nf, dt);
H = DASTools.Ramp(abs(f), 0.5*fmin, fmin)./(1i*2*pi*f);  H(f == 0) = 0;
E = real(ifft(fft(X, nf, 2).*H, [], 2));
E = E(:, 1:nt);
end

function V = StrainRateToVelocity(X, dz)
% Axial particle velocity from the exact relation d(v_z)/dz = strain rate.
% DAS measures [v(z+L/2) - v(z-L/2)]/L, so the cumulative sum along the fibre
% gives v averaged over one gauge length. The value at the top of the fibre
% is not measured, so the result is relative: its mean over channels is set
% to zero at every time.
V = cumsum(X, 1)*dz;
V = V - mean(V, 1);
end

%% ---------------- detection ----------------
function R = STALTA(X, dt, sta, lta)
% Classic trailing STA/LTA of the squared signal on every channel.
E = X.^2;
S = movmean(E, [round(sta/dt) - 1, 0], 2);
L = movmean(E, [round(lta/dt) - 1, 0], 2);
R = S./(L + eps);
end

function tTrig = Coincidence(R, t, thr, frac, minSep, hold)
% Network trigger: the fraction of channels with STA/LTA > thr exceeds its
% noise background (median over the record) by more than frac.
% A channel stays "on" for hold seconds after it triggers, because the
% moveout along the fibre spreads one arrival over tens of milliseconds.
% Noise alone keeps a sizeable fraction of channels "on" once they are
% held, so the threshold is relative to that background, not absolute.
% Triggers closer than minSep seconds are merged (P and S of one event).
dt = t(2) - t(1);
chOn = movmax(double(R > thr), [round(hold/dt), 0], 2);
f = mean(chOn, 1);
on = f - median(f) > frac;
idx = find(on & ~[false, on(1:end-1)]);
tTrig = [];
for i = idx
    if isempty(tTrig) || t(i) - tTrig(end) > minSep, tTrig(end+1) = t(i); end %#ok<AGROW>
end
end

function out = SemblanceScan(X, t, z, V, zvGrid, rGrid, win)
% Semblance along hyperbolic moveouts t(z) = tv + (sqrt(r^2 + (z - zv)^2) - r)/V,
% the P arrival times from a source at distance r from the well and depth zv
% in a homogeneous medium (Porras et al. 2024). For every vertex time tv the
% best (zv, r) is kept. Returns out.S (max semblance per time), out.zv, out.r.
[n, nt] = size(X);  dt = t(2) - t(1);  nw = max(1, round(win/dt));
out.S = zeros(1, nt);  out.zv = zeros(1, nt);  out.r = zeros(1, nt);
cols = 1:nt;
for zv = zvGrid
    for r = rGrid
        sh = round((sqrt(r^2 + (z(:) - zv).^2) - r)/V/dt);   % n x 1 shifts
        idx = cols + sh;  ok = idx <= nt;  idx(~ok) = nt;
        A = X(sub2ind([n, nt], repmat((1:n)', 1, nt), idx));  A(~ok) = 0;
        num = movsum(sum(A, 1).^2, nw);  den = n*movsum(sum(A.^2, 1), nw);
        S = num./(den + eps);
        better = S > out.S;
        out.S(better) = S(better);  out.zv(better) = zv;  out.r(better) = r;
    end
end
end

function [cc, ccAll] = TemplateMatch(X, Tm)
% Normalised cross-correlation of a multichannel template Tm (n x m) with the
% data X (n x nt) on every channel, averaged over channels. Repeating events
% (same location) have the same moveout as the template, so their
% correlations line up at one lag on all channels. cc(l) refers to a window
% starting at sample l.
m = size(Tm, 2);  nt = size(X, 2);  nfft = 2^nextpow2(nt + m);
Tm = Tm - mean(Tm, 2);
Tm = Tm./(sqrt(sum(Tm.^2, 2)) + eps);
num = real(ifft(fft(X, nfft, 2).*conj(fft(Tm, nfft, 2)), [], 2));
num = num(:, 1:nt - m + 1);
e = movsum(X.^2, [0, m - 1], 2);  s = movsum(X, [0, m - 1], 2);
den = sqrt(max(e(:, 1:nt - m + 1) - s(:, 1:nt - m + 1).^2/m, eps));
ccAll = num./den;
cc = mean(ccAll, 1);
end

function [tPk, vPk] = PeakTimes(y, t, thr, minSep)
% Greedy peak picking: largest value first, then mask +-minSep around it.
y = y(:)';  tPk = [];  vPk = [];
while true
    [v, i] = max(y);
    if v < thr, break; end
    tPk(end+1) = t(i);  vPk(end+1) = v; %#ok<AGROW>
    y(abs(t - t(i)) < minSep) = -Inf;
end
[tPk, o] = sort(tPk);  vPk = vPk(o);
end

%% ---------------- picking, location, magnitude ----------------
function k = AICPick(x)
% AIC onset picker (Maeda 1985) on the rows of x: the onset splits the window
% into two stationary segments with minimum total log-variance.
[nr, N] = size(x);  kk = 2:N - 2;
c1 = cumsum(x, 2);  c2 = cumsum(x.^2, 2);
v1 = (c2(:, kk) - c1(:, kk).^2./kk)./kk;
v2 = ((c2(:, N) - c2(:, kk)) - (c1(:, N) - c1(:, kk)).^2./(N - kk))./(N - kk);
aic = kk.*log(max(v1, eps)) + (N - kk - 1).*log(max(v2, eps));
[~, i] = min(aic, [], 2);
k = reshape(kk(i), nr, 1);
end

function [tp, snr, tOnset] = PickPhase(X, t, tPred, halfWin, qWin)
% Two-stage pick on every channel:
%   1. AIC onset in [tPred - halfWin, tPred + halfWin]
%   2. refined to the envelope maximum in [onset - qWin/2, onset + 2 qWin]
%      (parabolic sub-sample interpolation). The onset of a pulse depends on
%      its signal-to-noise ratio, the envelope peak does not, so the refined
%      pick is the better arrival time for location.
% snr: RMS in qWin after the onset over the RMS in qWin before it.
[n, nt] = size(X);  dt = t(2) - t(1);
nh = round(halfWin/dt);  nq = round(qWin/dt);
tp = NaN(n, 1);  tOnset = NaN(n, 1);  snr = zeros(n, 1);
for j = 1:n
    i0 = round((tPred(j) - t(1))/dt) + 1;
    a = i0 - nh;  b = i0 + nh;
    if a - nq < 1 || b + 2*nq > nt, continue; end
    k = DASTools.AICPick(X(j, a:b)) + a - 1;
    tOnset(j) = t(k);
    snr(j) = rms(X(j, k:k + nq))/(rms(X(j, k - nq:k - 1)) + eps);
    seg = k - round(nq/2):k + 2*nq;
    env = DASTools.Envelope(X(j, max(1, seg(1) - 50):min(nt, seg(end) + 50)));
    env = env(seg - max(1, seg(1) - 50) + 1);
    [~, m] = max(env);  off = 0;
    if m > 1 && m < numel(env)
        y = env(m-1:m+1);  den = y(1) - 2*y(2) + y(3);
        if den ~= 0, off = 0.5*(y(1) - y(3))/den; end
    end
    tp(j) = t(seg(m)) + off*dt;
end
end

function e = Envelope(x)
% Envelope |analytic signal| of the rows of x (Hilbert transform by FFT).
n = size(x, 2);  F = fft(x, [], 2);  h = zeros(1, n);
if mod(n, 2) == 0, h([1, n/2 + 1]) = 1;  h(2:n/2) = 2;
else, h(1) = 1;  h(2:(n + 1)/2) = 2; end
e = abs(ifft(F.*h, [], 2));
end

function [s, ts] = StackAlong(X, t, z, V, zv, r)
% Stack of all channels after removing the hyperbolic P moveout of a source
% at (r, zv); sample i of the stack is the vertex time t(i).
[n, nt] = size(X);  dt = t(2) - t(1);
sh = round((sqrt(r^2 + (z(:) - zv).^2) - r)/V/dt);
idx = (1:nt) + sh;  ok = idx <= nt;  idx(~ok) = nt;
A = X(sub2ind([n, nt], repmat((1:n)', 1, nt), idx));  A(~ok) = 0;
s = mean(A, 1);  ts = t;
end

function L = LocateGrid(zP, tP, zS, tS, Vp, Vs, rGrid, zGrid)
% Grid search for the source distance r from the well and depth zs, with the
% origin time eliminated by the median residual (L1 misfit). A single vertical
% well resolves r and zs but not the azimuth. Posterior on the grid:
% exp(-misfit/b) with b the median absolute residual at the best node
% (Laplace likelihood).
[RR, ZZ] = ndgrid(rGrid, zGrid);
g = [RR(:), ZZ(:)];
TP = sqrt(g(:, 1).^2 + (g(:, 2) - zP(:)').^2)/Vp;
TS = sqrt(g(:, 1).^2 + (g(:, 2) - zS(:)').^2)/Vs;
res = [tP(:)' - TP, tS(:)' - TS];
t0 = median(res, 2);
mis = sum(abs(res - t0), 2);
[~, ib] = min(mis);
b = max(median(abs(res(ib, :) - t0(ib))), 1e-5);
post = exp(-(mis - mis(ib))/b);  post = post/sum(post);
L.r = g(ib, 1);  L.z = g(ib, 2);  L.t0 = t0(ib);  L.b = b;
L.post = reshape(post, size(RR));  L.rGrid = rGrid;  L.zGrid = zGrid;
L.rCI = DASTools.Quantiles(rGrid, sum(L.post, 2), [0.05 0.95]);
L.zCI = DASTools.Quantiles(zGrid, sum(L.post, 1), [0.05 0.95]);
L.resid = res(ib, :) - t0(ib);
end

function logA = LogAmplitude(X, t, z, tp, ok, r, zs, win)
% Source amplitude from P strain-rate peaks corrected for geometry: the far-
% field P strain rate along a vertical fibre scales as cos^2(theta)/R.
% Returns the median over usable channels of log10(peak*R/cos^2(theta)).
% tp are envelope-peak picks; the peak is searched in tp +- win.
dt = t(2) - t(1);  nwin = round(win/dt);
R = sqrt(r^2 + (z(:) - zs).^2);  c2 = ((z(:) - zs)./R).^2;
use = find(ok(:) & ~isnan(tp(:)) & c2 > 0.5);
if isempty(use), logA = NaN; return; end
a = zeros(numel(use), 1);
for q = 1:numel(use)
    j = use(q);  i0 = round((tp(j) - t(1))/dt) + 1;
    a(q) = max(abs(X(j, max(1, i0 - nwin):min(i0 + nwin, end))));
end
logA = median(log10(a.*R(use)./c2(use)));
end

%% ---------------- VSP ----------------
function tt = FirstBreaks(X, t, qWin)
% First-break time on every channel: AIC onset in the window from the start
% of the trace to the strongest envelope sample, then refined to the first
% envelope maximum after the onset (pulse centre).
[n, nt] = size(X);  dt = t(2) - t(1);  nq = round(qWin/dt);
E = DASTools.Envelope(X);  tt = NaN(n, 1);
for j = 1:n
    [~, imax] = max(E(j, :));  b = min(nt, imax + nq);
    if b < 10, continue; end
    k = DASTools.AICPick(X(j, 1:b));
    seg = max(1, k - nq):min(nt, k + 2*nq);  [~, m] = max(E(j, seg));  off = 0;
    if m > 1 && m < numel(seg)
        y = E(j, seg(m-1:m+1));  den = y(1) - 2*y(2) + y(3);
        if den ~= 0, off = 0.5*(y(1) - y(3))/den; end
    end
    tt(j) = t(seg(m)) + off*dt;
end
end

function [V, zc] = IntervalVelocity(z, tt, winLen)
% Interval velocity from first-break times tt(z) by linear regression of t on
% z in sliding windows of winLen metres: V = 1/slope. Robust: after a first
% fit, picks with residuals beyond 3 robust standard deviations (or 1 ms) are
% dropped and the line is refitted.
z = z(:);  tt = tt(:);  dz = z(2) - z(1);  h = round(winLen/dz/2);
V = NaN(size(z));  zc = z;
for i = 1 + h:numel(z) - h
    zz = z(i-h:i+h);  y = tt(i-h:i+h);  okk = ~isnan(y);
    if nnz(okk) < h, continue; end
    for pass = 1:2
        A = [zz(okk) - mean(zz(okk)), ones(nnz(okk), 1)];
        p = A \ y(okk);
        if pass == 1
            r = y - [zz - mean(zz(okk)), ones(size(zz))]*p;
            s = 1.4826*median(abs(r(okk)));
            okk = okk & abs(r) <= max(3*s, 1e-3);
        end
    end
    V(i) = 1/p(1);
end
end

function d = XCorrDelays(X, dt, maxLag)
% Time delay between every pair of neighbouring channels from the peak of
% their cross-correlation, refined to sub-sample precision with a parabola.
[n, nt] = size(X);  nfft = 2^nextpow2(2*nt);  ml = round(maxLag/dt);
F = fft(X, nfft, 2);
C = real(ifft(F(2:end, :).*conj(F(1:end-1, :)), [], 2));   % lag of channel j+1 vs j
C = [C(:, end-ml+1:end), C(:, 1:ml+1)];                      % lags -ml..ml
lags = -ml:ml;
[~, i] = max(C, [], 2);
d = zeros(n - 1, 1);
for j = 1:n - 1
    k = i(j);
    if k > 1 && k < numel(lags)
        y = C(j, k-1:k+1);  den = y(1) - 2*y(2) + y(3);
        off = 0;  if den ~= 0, off = 0.5*(y(1) - y(3))/den; end
        d(j) = (lags(k) + off)*dt;
    else
        d(j) = lags(k)*dt;
    end
end
end

function [Down, Up] = UpDownSeparation(X, dt, dz)
% f-k separation: with MATLAB's FFT sign convention a down-going wave
% (arrival time increasing with depth) has f*k < 0, an up-going one f*k > 0.
% Energy at f = 0 or k = 0 is split equally.
[nch, nt] = size(X);
nk = 2^nextpow2(2*nch);  nf = 2^nextpow2(2*nt);
k = DASTools.FreqAxis(nk, dz);  f = DASTools.FreqAxis(nf, dt);
s = sign(k(:)*f(:)');
F = fft2(X, nk, nf);
Down = real(ifft2(F.*(0.5*(1 - s))));  Up = real(ifft2(F.*(0.5*(1 + s))));
Down = Down(1:nch, 1:nt);  Up = Up(1:nch, 1:nt);
end

%% ---------------- helpers ----------------
function f = FreqAxis(n, d)
% FFT frequency (or wavenumber) axis for n samples at interval d, signed.
f = (0:n-1)/(n*d);
f(f >= 1/(2*d)) = f(f >= 1/(2*d)) - 1/d;
end

function w = Ramp(x, a, b)
% 0 for x <= a, 1 for x >= b, sin^2 transition in between.
w = sin(0.5*pi*min(max((x - a)/(b - a), 0), 1)).^2;
end

function q = Quantiles(x, p, probs)
% Quantiles of a discrete distribution p on the grid x.
c = cumsum(p(:))/sum(p);  q = zeros(size(probs));
for i = 1:numel(probs), q(i) = x(find(c >= probs(i), 1)); end
end

function y = Ricker(t, f)
% Zero-phase Ricker wavelet of peak frequency f.
a = (pi*f*t).^2;
y = (1 - 2*a).*exp(-a);
end

end
end
