function D = MakeSyntheticMicroseismicDAS(seed)
% MAKESYNTHETICMICROSEISMICDAS  Synthetic downhole DAS record of microseismic
% events near an enhanced-geothermal (EGS) well in granite.
%   D = MakeSyntheticMicroseismicDAS(seed)
%
% Geometry: vertical fibre from 0 to 998 m depth, channel spacing 2 m, gauge
% length 10 m, 2000 samples/s, 4 s record. Homogeneous granite, Vp 5800 m/s,
% Vs 3400 m/s.
% Physics:
%   - far-field P and SV waves, 1/R spreading, particle velocity pulse =
%     Ricker (120 Hz); the vertical component is cos(theta) for P and
%     -r/R for SV (theta = angle between ray and fibre)
%   - DAS measures the gauge-length strain rate
%       [v_z(z + L/2) - v_z(z - L/2)] / L
%     which gives the cos^2(theta) (P) and sin*cos (SV) directivity of DAS
%   - amplitude proportional to 10^(1.5 M) (moment scaling)
% Noise: random (white), common-mode (identical on all channels, with 60 Hz
% hum), a tube wave travelling down the borehole at 1450 m/s and its
% reflection from the bottom, 3 dead and 3 noisy channels.
% Event 4 repeats event 1 (same location) with magnitude 1.3 units smaller;
% its per-channel signal-to-noise ratio is below 1.

if nargin < 1, seed = 1; end
rng(seed);
dz = 2;  z = (0:dz:998)';  L = 10;  fs = 2000;  dt = 1/fs;
t = (0:round(4*fs) - 1)*dt;  nt = numel(t);
Vp = 5800;  Vs = 3400;  f0 = 120;  aS = 3;          % S/P amplitude ratio

%        origin(s)  r(m)  zs(m)   M
E = [    0.30       350    800   -0.5
         0.90       250    450   -1.0
         1.60       500   1150   -0.2
         2.20       350    800   -1.8      % repeater of event 1
         2.90       150    650   -1.2
         3.40       600    300   -0.8 ];

% particle velocity v_z on a 1 m grid covering every gauge, then gauge strain rate
zf = (z(1) - L/2:1:z(end) + L/2)';
off = L/2;                                          % in grid points (1 m)
iC = round(z - zf(1)) + 1;                         % channel centres on the fine grid
vTrue = zeros(numel(zf), nt);  X = zeros(numel(z), nt);  peakEv = zeros(size(E, 1), 1);
for e = 1:size(E, 1)
    A = 10^(1.5*E(e, 4));
    R = sqrt(E(e, 2)^2 + (zf - E(e, 3)).^2);
    cosT = (zf - E(e, 3))./R;
    v = A*cosT./R.*DASTools.Ricker(t - E(e, 1) - R/Vp, f0) ...
        - aS*A*(E(e, 2)./R)./R.*DASTools.Ricker(t - E(e, 1) - R/Vs, f0);
    Xe = (v(iC + off, :) - v(iC - off, :))/L;
    peakEv(e) = max(abs(Xe(:)));
    vTrue = vTrue + v;  X = X + Xe;
end
clean = X;
sigma = peakEv(1)/40;                               % event 1: peak SNR 40

% tube wave: down from the wellhead at 1.2 s, reflected at the bottom (1000 m)
Vt = 1450;  ft = 40;
vT = DASTools.Ricker(t - 1.2 - zf/Vt, ft) - 0.6*DASTools.Ricker(t - 1.2 - (2000 - zf)/Vt, ft);
tube = (vT(iC + off, :) - vT(iC - off, :))/L;
tube = 30*sigma*tube/max(abs(tube(:)));             % peak 30 times the random noise

% common-mode noise: low-frequency random drift plus 60 Hz hum
cm = movmean(randn(1, nt), 40);  cm = 4*sigma*cm/std(cm) + 2*sigma*sin(2*pi*60*t + 0.3);
X = clean + tube + cm + sigma*randn(size(X));

bad = false(numel(z), 1);
dead = [57 58 301];  noisy = [140 222 433];
X(dead, :) = 0.01*sigma*randn(numel(dead), nt);
X(noisy, :) = X(noisy, :) + 12*sigma*randn(numel(noisy), nt);
bad([dead noisy]) = true;

D.X = X;  D.clean = clean;  D.tube = tube;  D.t = t;  D.z = z;  D.dt = dt;  D.dz = dz;
D.L = L;  D.Vp = Vp;  D.Vs = Vs;  D.f0 = f0;  D.sigma = sigma;  D.badTrue = bad;
D.events = array2table(E, 'VariableNames', {'t0', 'r', 'zs', 'M'});
% true axial particle velocity averaged over one gauge length, at the channels
D.vGauge = zeros(numel(z), nt);
for j = -off:off, D.vGauge = D.vGauge + vTrue(iC + j, :); end
D.vGauge = D.vGauge/(2*off + 1);
end
