classdef DASResponse
% Response of a straight or helically wound fibre to seismic waves, gauge-
% length selection, and borehole-seismic products (Hartog 2017, Section 9.1;
% Dean et al. 2015-2016 as summarised there).
%
%   H   = DASResponse.GaugeFilter(k, L)          wavenumber response of a gauge/pulse
%   f1  = DASResponse.FirstNotch(V, LG, theta)   first notch frequency
%   T   = DASResponse.GaugeTradeoff(r, nGrid)    signal and wavelet width vs LG/lambda
%   LG  = DASResponse.OptimumGauge(V, f0, rOpt, LGmin, step)
%   [p, s] = DASResponse.HelicalResponse(theta, alpha, nPhi)
%   M   = DASResponse.LayeredVSP(z, t, top, V, rho, f0, tShift)
%   [cs, tw] = DASResponse.CorridorStack(up, dn, t, tOne, tShift, win, tMax)

methods (Static)

function H = GaugeFilter(k, L)
% Response of an average over a length L (gauge length, or the fibre length
% occupied by the pulse) to a wave of wavenumber k (cycles/m):
% sinc(k L) = sin(pi k L)/(pi k L) (Hartog 2017 Eq. 9.5, Figs 9.4, 9.15).
x = pi*k*L;
H = ones(size(x));  nz = x ~= 0;
H(nz) = sin(x(nz))./x(nz);
end

function f1 = FirstNotch(V, LG, theta)
% Frequency of the first gauge-length notch, k = 1/LG, for a wave of speed V
% arriving at angle theta (rad) from the fibre axis; the apparent speed
% along the fibre is V/cos(theta) (Section 9.1.3.5).
if nargin < 3, theta = 0; end
f1 = V./(LG.*cos(theta));
end

function T = GaugeTradeoff(r, nGrid)
% Signal and resolution trade-off for a Ricker strain wavelet travelling
% along the fibre (Section 9.1.3.3, Figs 9.7-9.8). r = LG/lambda_dominant.
% For each r:
%   T.amp(r)   peak differential phase relative to its maximum over r
%              (phase = k * integral of strain over the gauge; noise is
%              assumed independent of LG, so this is the relative SNR)
%   T.width(r) width of the recorded wavelet (distance between the zero
%              crossings around the main lobe) relative to the true wavelet
if nargin < 2, nGrid = 4000; end
x = linspace(-3, 3, nGrid);  dx = x(2) - x(1);           % distance in wavelengths
ric = (1 - 2*pi^2*x.^2).*exp(-pi^2*x.^2);              % Ricker strain, lambda = 1
cr = [0, cumsum(ric)*dx];
w0 = DASResponse.MainLobeWidth(x, ric);
amp = zeros(size(r));  width = zeros(size(r));
for i = 1:numel(r)
    n = max(1, round(r(i)/dx));
    g = (cr(1 + n:end) - cr(1:end - n));                  % integral over the gauge
    xg = x(1:numel(g)) + n*dx/2;
    amp(i) = max(abs(g));
    width(i) = DASResponse.MainLobeWidth(xg, g)/w0;
end
T.r = r;  T.amp = amp/max(amp);  T.width = width;
end

function LG = OptimumGauge(V, f0, rOpt, LGmin, step)
% Gauge length per channel: rOpt times the dominant wavelength V/f0, not
% shorter than LGmin, rounded to multiples of step (Section 9.1.3.3: choose
% LG between 0.3 and 0.6 of the dominant wavelength, varying with depth).
LG = max(LGmin, step*round(rOpt*V/f0/step));
end

function [p, s] = HelicalResponse(theta, alpha, nPhi)
% Mean axial fibre strain over one turn of a helix with wrap angle alpha
% (angle between fibre and cable axis; alpha = 0 is a straight fibre) for a
% plane P wave (strain n n') and an SV wave (strain (n p' + p n')/2)
% arriving at angle theta from the cable axis; unit strain amplitude.
% Computed by sampling the helix; the closed forms are
%   P : cos^2(a) cos^2(t) + 0.5 sin^2(a) sin^2(t)
%   SV: sin(t) cos(t) (0.5 sin^2(a) - cos^2(a))
% At alpha = atan(sqrt(2)) = 54.7 deg the fibre senses tr(strain)/3 only:
% equal P response from all directions and no S response (Section 9.1.6).
if nargin < 3, nPhi = 360; end
phi = (0:nPhi - 1)'*2*pi/nPhi;
tv = [sin(alpha)*cos(phi), sin(alpha)*sin(phi), cos(alpha)*ones(nPhi, 1)];
p = zeros(size(theta));  s = zeros(size(theta));
for i = 1:numel(theta)
    n = [sin(theta(i)), 0, cos(theta(i))];  q = [cos(theta(i)), 0, -sin(theta(i))];
    p(i) = mean((tv*n').^2);
    s(i) = mean((tv*n').*(tv*q'));
end
end

function M = LayeredVSP(z, t, top, V, rho, f0, tShift, wav)
% Zero-offset VSP primaries in a layered medium (plane waves, normal
% incidence): the down-going direct wave with transmission losses and the
% up-going primary reflection from every interface below each receiver.
% Displacement wavelet: wav(t) (default Ricker f0) delayed by tShift. Coefficients for
% displacement/particle velocity in a fixed z axis: R = (Z1 - Z2)/(Z1 + Z2),
% T = 2 Z1/(Z1 + Z2) (incidence from layer 1). Returns displacement fields
% M.uDn, M.uUp (numel(z) x numel(t)), one-way times M.T(z), interface depths
% M.zi, reflection coefficients M.R and their two-way times M.TWT.
if nargin < 8, wav = @(tt) DASTools.Ricker(tt, f0); end
z = z(:);  t = t(:)';  Z = rho(:)'.*V(:)';  nl = numel(V);
R = (Z(1:end - 1) - Z(2:end))./(Z(1:end - 1) + Z(2:end));
Td = 2*Z(1:end - 1)./(Z(1:end - 1) + Z(2:end));       % down, layer i -> i+1
Tu = 2*Z(2:end)./(Z(1:end - 1) + Z(2:end));           % up, layer i+1 -> i
bnd = [top(:)', inf];
lay = sum(z >= top(:)', 2);  lay(z < top(1)) = 1;
oneway = @(zz) arrayfun(@(q) sum(max(0, min(q, bnd(2:end)) - bnd(1:end - 1))./V(:)'), zz);
T = oneway(z) + min(z, 0)/V(1);
M.zi = top(2:end);  M.R = R;  M.TWT = 2*oneway(M.zi(:))';  M.T = T;
ampD = ones(size(z));
for l = 2:nl, ampD(lay >= l) = ampD(lay >= l)*Td(l - 1); end
M.uDn = ampD.*wav(t - tShift - T);
M.uUp = zeros(numel(z), numel(t));
for i = 1:nl - 1                                     % interface i between layers i and i+1
    above = lay <= i;
    if ~any(above), continue; end
    a = prod(Td(1:i - 1))*R(i)*ones(nnz(above), 1);  % down to the interface, reflect
    la = lay(above);
    for l = i:-1:2                                   % transmit up through interfaces l-1
        a(la < l) = a(la < l)*Tu(l - 1);
    end
    M.uUp(above, :) = M.uUp(above, :) + a.*wav(t - tShift - (M.TWT(i) - T(above)));
end
end

function [cs, tw, nUsed] = CorridorStack(up, dn, t, tOne, tShift, win, tMax)
% Corridor stack (Section 9.1.2.1): each up-going trace is divided by the
% peak of its down-going wave (a simple deterministic deconvolution that
% turns amplitudes into reflection coefficients), shifted by its one-way
% time tOne (aligning reflections at two-way time), muted outside the
% corridor [2 tOne, 2 tOne + win] and stacked. tw is the two-way time axis
% (source delay tShift removed). nUsed counts traces per output sample.
% The down-going peak is taken within +-5 ms of the direct arrival, not
% anywhere in the trace: velocity from DAS (integration along the fibre)
% carries noise that grows with depth and would otherwise be picked.
dt = t(2) - t(1);  tw = 0:dt:tMax;
cs = zeros(size(tw));  nUsed = zeros(size(tw));
for j = 1:size(up, 1)
    if ~isfinite(tOne(j)), continue; end
    near = find(abs(t - tShift - tOne(j)) <= 0.005);
    [~, ip] = max(abs(dn(j, near)));  a = dn(j, near(ip));
    if isempty(a) || a == 0, continue; end
    x = interp1(t - tShift + tOne(j), up(j, :)/a, tw, 'linear', 0);
    m = tw >= 2*tOne(j) & tw <= 2*tOne(j) + win;
    cs(m) = cs(m) + x(m);  nUsed(m) = nUsed(m) + 1;
end
cs = cs./max(nUsed, 1);
end

end

methods (Static, Access = private)
function w = MainLobeWidth(x, y)
% Distance between the zero crossings on either side of the absolute peak.
[~, i0] = max(abs(y));  s = sign(y(i0));
i1 = find(s*y(1:i0) <= 0, 1, 'last');  i2 = i0 - 1 + find(s*y(i0:end) <= 0, 1, 'first');
if isempty(i1), i1 = 1; end
if isempty(i2), i2 = numel(y); end
w = x(i2) - x(i1);
end
end
end
