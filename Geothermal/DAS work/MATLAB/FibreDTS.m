classdef FibreDTS
% Distributed temperature (and strain) sensing for geothermal wells
% (Hartog 2017, Ch. 4, 5.1.4, 7.8).
%
% Raman DTS
%   theta = FibreDTS.RamanTheta(shiftCm)             h c dnu / k_B (633 K for 440 cm^-1)
%   [Ias, Is] = FibreDTS.RamanTraces(T, ds, dAlpha, theta)   anti-Stokes / Stokes along a fibre
%   T = FibreDTS.SingleEnded(R, ds, Tref, iref, dAlphaAssumed, theta)
%   T = FibreDTS.DoubleEnded(Rf, Rb, Tref, iref, theta)
% Well-temperature interpretation
%   T = FibreDTS.ProductionProfile(z, Tg, zf, q, Afac)       Ramey-type model with mixing
%   [q, T] = FibreDTS.InvertInflow(z, Tobs, Tg, zf, qTot, Afac, use)
%   Th = FibreDTS.WarmBackTable(rc, ti, tObs, kappa, rw, R)  shut-in recovery model
%   rc = FibreDTS.WarmBackInvert(Tobs, Tg, Tinj, rcGrid, Th)
%   [v, tA] = FibreDTS.SlugVelocity(T, t, z, sep)            hot-slug tracking
% Brillouin
%   [e, T, C] = FibreDTS.BrillouinSeparate(dnu, dI, M, sig)  strain/temperature

methods (Static)

function th = RamanTheta(shiftCm)
% theta = h c dnu/k_B for a Raman shift in cm^-1 (c2 = hc/k_B = 1.4388 cm K).
th = 1.4388*shiftCm;
end

function [Ias, Is] = RamanTraces(T, ds, dAlpha, theta)
% Single-ended anti-Stokes and Stokes backscatter along a fibre sampled
% every ds (m), temperature T (K) per sample. Bose-Einstein populations:
% anti-Stokes ~ n, Stokes ~ n + 1 with n = 1/(exp(theta/T) - 1), so
% Ias/Is = exp(-theta/T) (Eq. 4.3-4.4). Common loss cancels in the ratio;
% only the differential attenuation dAlpha (1/m, per sample; anti-Stokes
% minus Stokes, two-way) is applied, to the anti-Stokes trace.
n = 1./(exp(theta./T(:)) - 1);
L = exp(-cumsum(dAlpha(:))*ds);
Ias = n.*L;  Is = n + 1;
end

function T = SingleEnded(R, ds, Tref, iref, dAlphaAssumed, theta)
% Single-ended temperature from the ratio R = Ias/Is, calibrated on a
% reference section iref at temperature Tref, with an assumed (factory)
% differential attenuation. Errors in that attenuation (e.g. hydrogen
% darkening in a hot well, Section 7.8.8) appear as temperature drift.
a = dAlphaAssumed(:);  if isscalar(a), a = a*ones(numel(R), 1); end
Lc = cumsum(a)*ds;                                 % assumed differential loss
lnC = mean(log(R(iref)) + theta/Tref + Lc(iref));
T = theta./(lnC - log(R(:)) - Lc);
end

function T = DoubleEnded(Rf, Rb, Tref, iref, theta)
% Double-ended temperature (Section 4.5.1.2): the ratios measured from each
% end of a loop, both indexed by position along the loop. Their product
% has the differential loss of the whole loop, a constant, so
% T = 2 theta / (K - ln(Rf Rb)), with K fixed by a reference section.
P = log(Rf(:).*Rb(:));
K = mean(P(iref) + 2*theta/Tref);
T = 2*theta./(K - P);
end

function T = ProductionProfile(z, Tg, zf, q, Afac)
% Flowing temperature in a production well (z depth, uniform spacing,
% increasing). Fluid enters at feed zones zf with mass rates q at the
% formation temperature Tg(zf) and mixes with the flow from below
% (energy balance). Between zones it exchanges heat with the formation
% (Ramey 1962): dT/dz = (T - Tg)/A, A = Afac * (mass rate), with
% Afac = c_p f(t)/(2 pi k). Above the deepest zone only.
z = z(:);  Tg = Tg(:);  dz = z(2) - z(1);
T = nan(size(z));  w = 0;  Tf = 0;
for j = numel(z):-1:1
    for i = find(abs(zf(:)' - z(j)) < dz/2)
        Tf = (w*Tf + q(i)*Tg(j))/(w + q(i));  w = w + q(i);   % mixing
    end
    if w > 0
        T(j) = Tf;
        if j > 1, Tf = Tf - dz*(Tf - Tg(j))/(Afac*w); end
    end
end
end

function [q, T] = InvertInflow(z, Tobs, Tg, zf, qTot, Afac, use)
% Feed-zone mass rates that best fit an observed flowing temperature
% profile (least squares over the samples use), given the geotherm, the
% total rate measured at surface and Afac (Section 7.8.4: the inflow
% profile is adjusted until the modelled profile matches the DTS).
% Rates are parameterised as qTot * softmax(p), so they stay positive
% and sum to qTot.
nz = numel(zf);
sm = @(p) qTot*exp([0; p(:)])/sum(exp([0; p(:)]));
J = @(p) sum((FibreDTS.ProductionProfile(z, Tg, zf, sm(p), Afac) - Tobs(:)).^2 .* use(:), 'omitnan');
p = fminsearch(J, zeros(nz - 1, 1), optimset('TolX', 1e-8, 'TolFun', 1e-10, 'MaxFunEvals', 4000));
q = sm(p)';  T = FibreDTS.ProductionProfile(z, Tg, zf, q, Afac);
end

function Th = WarmBackTable(rc, ti, tObs, kappa, rw, R)
% Normalised well temperature theta = (Tg - T)/(Tg - Tinj) after shut-in,
% for each radius rc of rock cooled by the injected water (rows) and each
% observation time after shut-in tObs (columns). Radial conduction in the
% rock (implicit finite volumes on a logarithmic grid rw..R):
%  injection (duration ti): wellbore wall held at Tinj; inside the thermal
%    front, radius rc*sqrt(t/ti) (front area grows with injected volume),
%    rock is at Tinj (advection by the injected water);
%  shut-in: no heat flow into the well (fluid heat capacity neglected);
%    the well reads the temperature of the innermost cell.
% A zone that took more water (larger rc) warms back more slowly
% (Section 7.8.6); rc = 0 is a zone with conductive cooling only.
if nargin < 6, R = 60; end
nr = 240;  re = rw*(R/rw).^((0:nr)/nr);  rcn = sqrt(re(1:end - 1).*re(2:end));
vol = (re(2:end).^2 - re(1:end - 1).^2)/2;           % per radian
gI = re(2:end - 1)./diff(rcn);                        % interior conductances
g0 = re(1)/(rcn(1) - rw);                             % wall
gR = re(end)/(R - rcn(end));                          % outer boundary (theta = 0)
Kint = sparse([1:nr - 1, 2:nr, 1:nr - 1, 2:nr], [1:nr - 1, 2:nr, 2:nr, 1:nr - 1], ...
    [-gI, -gI, gI, gI], nr, nr);
Kint(nr, nr) = Kint(nr, nr) - gR;
Th = zeros(numel(rc), numel(tObs));
tInj = [0, logspace(log10(10), log10(ti), 200)];
for i = 1:numel(rc)
    th = zeros(nr, 1);
    for s = 2:numel(tInj)
        dt = tInj(s) - tInj(s - 1);
        A = spdiags(vol', 0, nr, nr) - dt*kappa*Kint;  b = vol'.*th;
        A(1, 1) = A(1, 1) + dt*kappa*g0;  b(1) = b(1) + dt*kappa*g0;      % wall at theta = 1
        th = A\b;
        th(rcn < rc(i)*sqrt(tInj(s)/ti)) = 1;
    end
    tPrev = 0;
    for k = 1:numel(tObs)
        tt = linspace(tPrev, tObs(k), 31);
        for s = 2:numel(tt)
            dt = tt(s) - tt(s - 1);
            A = spdiags(vol', 0, nr, nr) - dt*kappa*Kint;
            th = A\(vol'.*th);
        end
        Th(i, k) = th(1);  tPrev = tObs(k);
    end
end
end

function rc = WarmBackInvert(Tobs, Tg, Tinj, rcGrid, Th)
% Cooled radius per depth: the rc whose WarmBackTable curve best fits the
% observed recovery (least squares over the observation times; the table
% is interpolated along rc with a shape-preserving spline).
th = (Tg(:) - Tobs)./(Tg(:) - Tinj);
rf = linspace(rcGrid(1), rcGrid(end), 2000)';
Tf = interp1(rcGrid(:), Th, rf, 'pchip');
rc = zeros(size(th, 1), 1);
for j = 1:size(th, 1)
    [~, k] = min(sum((Tf - th(j, :)).^2, 2));  rc(j) = rf(k);
end
end

function [v, tA] = SlugVelocity(T, t, z, sep)
% Hot-slug tracking (Section 7.8.6): arrival time of the temperature peak
% on each channel (parabolic refinement of the maximum of the anomaly
% relative to the first sample), and speed from channels sep metres apart.
% Flow downwards (injection) gives later arrivals deeper.
A = T - T(:, 1);  n = size(T, 1);  tA = nan(n, 1);  dtt = t(2) - t(1);
for j = 1:n
    [m, k] = max(A(j, :));
    if m <= 0 || k == 1 || k == numel(t), continue; end
    den = A(j, k - 1) - 2*m + A(j, k + 1);
    tA(j) = t(k) + 0.5*(A(j, k - 1) - A(j, k + 1))/den*dtt;
end
g = round(sep/(z(2) - z(1)));  v = nan(n, 1);
v(1 + g/2:n - g/2) = sep./(tA(1 + g:n) - tA(1:n - g));
end

function [e, T, C] = BrillouinSeparate(dnu, dI, M, sig)
% Strain and temperature from the Brillouin frequency shift and intensity
% change (Section 5.1.4.1): [dnu; dI] = M [e; T], M = [Cne CnT; CIe CIT].
% C is the covariance of [e, T] for measurement noise std sig = [snu sI].
x = M\[dnu(:)'; dI(:)'];
e = x(1, :)';  T = x(2, :)';
Mi = inv(M);  C = Mi*diag(sig.^2)*Mi';
end

end
end
