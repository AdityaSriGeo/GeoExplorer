classdef DASInterrogator
% Model of a phase-measuring (coherent-detection) DAS interrogator and the
% demodulation that turns its raw backscatter into strain (Hartog 2017,
% "An Introduction to Distributed Optical Fibre Sensors", Ch. 3.1.4, 6, 9.1.3).
%
%   P  = DASInterrogator.Defaults()                 fibre/laser constants
%   F  = DASInterrogator.Scatterers(L, ds, seed)    random Rayleigh scatterers
%   E  = DASInterrogator.Backscatter(F, u, zOut, Lp, dnu, P, sig)
%                                                   complex backscatter per shot
%   D  = DASInterrogator.GaugeProduct(E, G)         E(z+LG/2) .* conj(E(z-LG/2))
%   [eps, rate] = DASInterrogator.DemodStrain(D, k, dt)   Itoh unwrapping -> strain
%   D  = DASInterrogator.Aggregate(Dk, method)      frequency-diversity combination
%   phi = DASInterrogator.Coupler3x3Phase(S, theta) 3x3-coupler phase recovery
%   theta = DASInterrogator.Coupler3x3Calibrate(S)  coupler angles from the data
%   L  = DASInterrogator.Limits(Lfib, LG, fR, P)    design limits
%
% Conventions: a gauge-length differential phase dphi = k*(u(z+LG/2) - u(z-LG/2))
% with k = 4*pi*n*xi/lambda (Eq. 9.1); strain = dphi/(k*LG).

methods (Static)

function P = Defaults()
% Standard single-mode fibre at 1550 nm. xi = 0.79 combines elongation and the
% strain-optic effect (Hartog 2017, Eq. 9.2 and Section 6.2).
P.lambda = 1550e-9;   % m
P.n      = 1.468;     % group/effective index
P.xi     = 0.79;      % strain-optic correction
P.c      = 299792458; % m/s
end

function k = PhasePerMetre(P)
% Optical phase (rad) per metre of fibre elongation.
k = 4*pi*P.n*P.xi/P.lambda;
end

function F = Scatterers(Lfib, ds, seed)
% One scatterer per cell of length ds at a uniformly random position in the
% cell, with a circular complex Gaussian amplitude (discrete-scatterer model,
% Hartog 2017 Eqs. 6.1-6.2). ds must be much shorter than the pulse.
rng(seed);
m = (0:floor(Lfib/ds) - 1)';
F.z  = (m + rand(size(m)))*ds;
F.a  = (randn(size(m)) + 1i*randn(size(m)))/sqrt(2);
F.ds = ds;
end

function E = Backscatter(F, u, zOut, Lp, dnu, P, sig)
% Complex backscatter after coherent detection (baseband), Eq. 6.5.
%   u    nScat x nShot displacement of each scatterer along the fibre (m)
%   zOut positions of the output samples (m); Lp fibre length occupied by
%        the (rectangular) probe pulse; dnu probe frequency offset (Hz)
%   sig  std of complex receiver noise relative to the rms backscatter
% The phase of scatterer m is 4*pi*n*dnu*z_m/c (frequency dependence) plus
% k*u_m (optical path change from the elongation of the fibre up to z_m).
% Output: numel(zOut) x nShot, normalised to unit mean power.
k = DASInterrogator.PhasePerMetre(P);
nw = round(Lp/F.ds);
S = (F.a.*exp(1i*4*pi*P.n*dnu*F.z/P.c)).*exp(1i*k*u);
C = [zeros(1, size(S, 2)); cumsum(S, 1)];
i0 = round(zOut(:)/F.ds) - floor(nw/2);           % first cell under the pulse
if any(i0 < 0) || any(i0 + nw > numel(F.z))
    error('DASInterrogator:range', 'zOut too close to the fibre ends for this pulse');
end
E = (C(i0 + nw + 1, :) - C(i0 + 1, :))/sqrt(nw);
E = E + sig*(randn(size(E)) + 1i*randn(size(E)))/sqrt(2);
end

function D = GaugeProduct(E, G)
% Differential phasor across a gauge of G output samples (G even):
% D(j) = E(j + G/2) * conj(E(j - G/2)), for channels j = G/2+1 .. n-G/2.
h = G/2;
D = E(1 + G:end, :).*conj(E(1:end - G, :));
D = reshape(D, [], size(E, 2));
assert(size(D, 1) == size(E, 1) - 2*h);
end

function [epsG, rate] = DemodStrain(D, kLG, dt)
% Itoh (1982) unwrapping in slow time: wrapped successive differences of
% the differential phase are integrated. Returns the dynamic gauge strain
% (mean removed, DAS cannot measure the static level) and the strain rate.
% kLG = PhasePerMetre * gauge length.
dphi = angle(D(:, 2:end).*conj(D(:, 1:end - 1)));   % wrapped increments
rate = [zeros(size(D, 1), 1), dphi]/(kLG*dt);
phi  = [zeros(size(D, 1), 1), cumsum(dphi, 2)];
epsG = (phi - mean(phi, 2))/kLG;
end

function [D, pick] = Aggregate(Dk, method)
% Combine gauge phasors from several probe frequencies (cell array, each
% channels x shots) to beat fading (Hartog 2017, Section 6.5.1).
%  'strongest' : per channel, the frequency with the largest mean |D|
%  'weighted'  : each frequency is rotated onto the strongest one (its
%                static differential phase removed) and the phasors are
%                summed, so each is weighted by its amplitude and faded
%                frequencies contribute little
%  'median'    : median over frequencies of the separately unwrapped phases
% All three combine phases, not shot-to-shot increments: combining
% increments makes the noise accumulate as a random walk.
nk = numel(Dk);  [n, nt] = size(Dk{1});
A = zeros(n, nk);
for q = 1:nk, A(:, q) = mean(abs(Dk{q}), 2); end
[~, pick] = max(A, [], 2);
Dref = zeros(n, nt);
for q = 1:nk, Dref(pick == q, :) = Dk{q}(pick == q, :); end
switch method
    case 'strongest'
        D = Dref;
    case 'weighted'
        D = zeros(n, nt);
        for q = 1:nk
            alpha = angle(sum(Dk{q}.*conj(Dref), 2));
            D = D + Dk{q}.*exp(-1i*alpha);
        end
    case 'median'
        ph = zeros(n, nt, nk);
        for q = 1:nk
            inc = angle(Dk{q}(:, 2:end).*conj(Dk{q}(:, 1:end - 1)));
            p = [zeros(n, 1), cumsum(inc, 2)];
            ph(:, :, q) = p - mean(p, 2);
        end
        D = exp(1i*median(ph, 3));
    otherwise
        error('DASInterrogator:method', 'unknown method %s', method);
end
end

function phi = Coupler3x3Phase(S, cal)
% Phase recovery from the three outputs of a 3x3 coupler (interferometric
% recovery DAS, Hartog 2017 Section 6.3.4, Eqs. 6.8-6.9 generalised to any
% output angles). S is nt x 3, S_q = O_q + G_q sin(phi + theta_q).
% cal is either a vector of output angles (offsets and gains are then taken
% from the mean and std of each output) or the struct from
% Coupler3x3Calibrate. [sin phi, cos phi] is the least-squares solution of
% s_q = sin(phi) cos(theta_q) + cos(phi) sin(theta_q).
if isnumeric(cal)
    cal = struct('O', mean(S, 1), 'G', std(S, 0, 1)*sqrt(2), 'theta', cal(:)');
end
phi = unwrap(DASInterrogator.CouplerWrapped(S, cal));
end

function cal = Coupler3x3Calibrate(S, nIter)
% Offsets, gains and output angles of a non-ideal coupler estimated from the
% data by alternating least squares: phase from the current calibration,
% then S_q = O_q + a_q sin(phi) + b_q cos(phi) for each output, giving
% G_q = hypot(a_q, b_q) and theta_q = atan2(b_q, a_q) (theta_1 set to 0).
% Needs phase excursions of more than 2*pi; the distribution of the phase
% over the fringe does not matter.
if nargin < 2, nIter = 30; end
cal = struct('O', mean(S, 1), 'G', std(S, 0, 1)*sqrt(2), 'theta', [0, -2*pi/3, 2*pi/3]);
for it = 1:nIter
    ph = DASInterrogator.CouplerWrapped(S, cal);
    c = [ones(size(ph)), sin(ph), cos(ph)]\S;          % 3 x 3
    th = atan2(c(3, :), c(2, :));
    cal = struct('O', c(1, :), 'G', hypot(c(2, :), c(3, :)), 'theta', angle(exp(1i*(th - th(1)))));
end
end

function ph = CouplerWrapped(S, cal)
s = (S - cal.O)./cal.G;
x = ([cos(cal.theta(:)), sin(cal.theta(:))]\s')';
ph = atan2(x(:, 1), x(:, 2));
end

function L = Limits(Lfib, LG, fR, P)
% Design limits of a d-DAS (Hartog 2017, Sections 6.1.2, 6.3.2, 6.5.4):
%  fRmax   : one pulse in the fibre at a time, c/(2 n Lfib)
%  fNyq    : highest measurable vibration frequency, fR/2
%  rateMax : largest strain rate that unwraps (|dphi per shot| < pi),
%            pi*fR/(k*LG)
%  epsPerRad : strain per radian of differential phase, 1/(k*LG)
k = DASInterrogator.PhasePerMetre(P);
L.fRmax = P.c/(2*P.n*Lfib);
L.fNyq = fR/2;
L.rateMax = pi*fR/(k*LG);
L.epsPerRad = 1/(k*LG);
end

end
end
