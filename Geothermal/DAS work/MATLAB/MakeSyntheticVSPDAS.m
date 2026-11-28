function D = MakeSyntheticVSPDAS(seed)
% MAKESYNTHETICVSPDAS  Synthetic zero-offset VSP recorded on a vertical DAS fibre.
%   D = MakeSyntheticVSPDAS(seed)
%
% Layered model typical of a basin-and-range EGS site (alluvium over granite):
%        depth (m)    Vp (m/s)   density (g/cc)
%          0 - 250      2000        2.10      unconsolidated alluvium
%        250 - 600      3000        2.35      consolidated alluvium
%        600 -          5500        2.65      granite
% Surface source at the wellhead, vertical incidence, plane waves (no
% spreading). Particle-velocity pulse: Ricker, 60 Hz.
% Waves: the down-going direct P with transmission losses, and the primary
% reflection from the top of the granite (600 m), up-going, transmitted back
% through the 250 m interface. Particle-velocity reflection coefficient
% (Z1 - Z2)/(Z1 + Z2), transmission 2 Z1/(Z1 + Z2). Multiples are ignored.
% DAS: gauge length 10 m, strain rate [v(z + L/2) - v(z - L/2)]/L.
% Noise: random and common-mode.

if nargin < 1, seed = 2; end
rng(seed);
dz = 2;  z = (0:dz:998)';  L = 10;  fs = 2000;  dt = 1/fs;  t = (0:round(0.8*fs) - 1)*dt;
top = [0 250 600];  Vl = [2000 3000 5500];  rho = [2.10 2.35 2.65];  f0 = 60;  tShift = 0.03;
Zi = rho.*Vl;
R23 = (Zi(2) - Zi(3))/(Zi(2) + Zi(3));               % velocity reflection, granite top
T12 = 2*Zi(1)/(Zi(1) + Zi(2));  T23 = 2*Zi(2)/(Zi(2) + Zi(3));  T21 = 2*Zi(2)/(Zi(1) + Zi(2));

zf = (z(1) - L/2:1:z(end) + L/2)';
lay = sum(zf >= top, 2);  lay(zf < 0) = 1;
% one-way vertical time to depth zf
tt = zeros(size(zf));
for i = 1:numel(zf)
    zz = zf(i);  s = 0;
    for l = 1:3
        a = top(l);  b = Inf;  if l < 3, b = top(l + 1); end
        s = s + max(0, min(zz, b) - a)/Vl(l);
    end
    tt(i) = s + min(zz, 0)/Vl(1);
end
t600 = 250/Vl(1) + 350/Vl(2);
ampD = ones(size(zf));  ampD(lay == 2) = T12;  ampD(lay == 3) = T12*T23;
v = ampD.*DASTools.Ricker(t - tShift - tt, f0);
% up-going reflection from 600 m, recorded above it
ampU = zeros(size(zf));  ampU(lay == 2) = T12*R23;  ampU(lay == 1) = T12*R23*T21;
v = v + ampU.*DASTools.Ricker(t - tShift - (2*t600 - tt), f0);
iC = round(z - zf(1)) + 1;  off = L/2;
clean = (v(iC + off, :) - v(iC - off, :))/L;
sigma = max(abs(clean(:)))/50;
cm = movmean(randn(1, numel(t)), 30);  cm = 3*sigma*cm/std(cm);
X = clean + cm + sigma*randn(size(clean));

D.X = X;  D.clean = clean;  D.t = t;  D.z = z;  D.dt = dt;  D.dz = dz;  D.L = L;  D.sigma = sigma;
D.top = top;  D.Vl = Vl;  D.rho = rho;  D.R23 = R23;  D.tShift = tShift;
D.ttTrue = interp1(zf, tt, z) + tShift;              % first-arrival (pulse centre) times
end
