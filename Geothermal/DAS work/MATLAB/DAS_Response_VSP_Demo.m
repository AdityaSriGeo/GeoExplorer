%% DAS response to seismic waves, gauge-length choice and borehole-seismic products
% Hartog (2017) Section 9.1. Each step prints a check against a known answer:
%   1. gauge filter        numerical gauge differencing vs sinc(k LG); first notches
%   2. gauge trade-off     signal vs wavelet broadening as a function of LG/lambda
%   3. helical cable       sampled helix vs closed form; the 54.7 degree wrap angle
%   4. depth-variable LG   raw-backscatter VSP processed with a fixed and an optimised
%                          gauge length; measured SNR gain vs predicted gain
%   5. polarity            DAS sees up-going waves with reversed polarity; conversion
%                          to particle velocity restores the geophone sign
%   6. corridor stack      reflection times and coefficients, including a reflector
%                          below the bottom of the fibre
clear; close all;

%% 1. Gauge filter
fprintf('1. Gauge filter: gauge-differenced sinusoidal wave vs sinc(k LG)\n');
LG = 10;  dz = 0.05;  zz = 0:dz:400;
for k = [0.02 0.05 0.08 0.1 0.15]
    u = sin(2*pi*k*zz)/(2*pi*k);                       % unit strain amplitude
    n = round(LG/dz);
    g = (u(1 + n:end) - u(1:end - n))/LG;              % gauge strain
    fprintf('   k = %.2f 1/m: measured %.4f, sinc %.4f\n', k, max(abs(g)), abs(DASResponse.GaugeFilter(k, LG)));
end
fprintf('   first notch (Hz) for LG = 5/10/20/40 m:\n');
for V = [1450 2000 3400 5800]
    fprintf('     V = %4d m/s: %s\n', V, sprintf('%7.0f', DASResponse.FirstNotch(V, [5 10 20 40])));
end
fprintf('     a wave at 60 deg to the fibre (V = 3400): notch at %.0f Hz for LG = 10 m (axial %.0f Hz)\n', ...
    DASResponse.FirstNotch(3400, 10, pi/3), DASResponse.FirstNotch(3400, 10));

%% 2. Gauge-length trade-off (Ricker strain wavelet)
r = 0.05:0.05:1.2;
T = DASResponse.GaugeTradeoff(r);
[~, iMax] = max(T.amp);
fprintf('\n2. Gauge-length trade-off (LG / dominant wavelength)\n');
fprintf('   r     : %s\n', sprintf('%6.2f', r(2:2:end)));
fprintf('   signal: %s\n', sprintf('%6.2f', T.amp(2:2:end)));
fprintf('   width : %s\n', sprintf('%6.2f', T.width(2:2:end)));
r10 = r(find(T.width > 1.10, 1));
fprintf('   signal is largest at r = %.2f; the wavelet is >10%% wider from r = %.2f\n', r(iMax), r10);
fprintf('   (Hartog 2017 Fig. 9.8: optimum 0.4-0.8, broadening trivial below 0.3, substantial above 0.55)\n');
rOpt = min(r(iMax), r10);
fprintf('   choice used below: r = %.2f\n', rOpt);

%% 3. Helical cable
fprintf('\n3. Helically wound fibre: mean axial strain over a turn (unit strain)\n');
th = deg2rad([0 30 60 90]);
for a = deg2rad([0 30 atand(sqrt(2)) 70])
    [p, s] = DASResponse.HelicalResponse(th, a);
    pc = cos(a)^2*cos(th).^2 + 0.5*sin(a)^2*sin(th).^2;
    sc = sin(th).*cos(th)*(0.5*sin(a)^2 - cos(a)^2);
    fprintf('   wrap %4.1f deg: P at 0/30/60/90 deg %s | SV %s | max |closed-form - sampled| %.1e\n', ...
        rad2deg(a), sprintf('%6.3f', p), sprintf('%6.3f', s), max(abs([p - pc, s - sc])));
end
fprintf('   straight fibre (0 deg) is blind broadside; at 54.7 deg the P response is 1/3 from every direction and SV vanishes\n');

%% 4. Depth-variable gauge length on raw backscatter
fprintf('\n4. Zero-offset VSP from raw backscatter: fixed vs depth-variable gauge length\n');
P = DASInterrogator.Defaults();  kph = DASInterrogator.PhasePerMetre(P);
top = [0 250 600];  V = [2000 3000 5500];  rho = [2.10 2.35 2.65];  f0 = 60;  tS = 0.1;
wav = @(tt) tt.*exp(-(pi*f0*tt).^2);                  % displacement whose strain is a Ricker
Lfib = 1000;  ds = 0.1;  Lp = 2;  sig = 0.05;
fR = 2000;  dt = 1/fR;  t = (0:999)*dt;
zO = (25:1:975)';
F = DASInterrogator.Scatterers(Lfib, ds, 21);
dnu = [0 150e6 300e6];
E = cell(1, 3);
for q = 1:3
    E{q} = zeros(numel(zO), numel(t));
    for b = 1:250:numel(t)
        cols = b:min(b + 249, numel(t));
        M = DASResponse.LayeredVSP(F.z, t(cols), top, V, rho, f0, tS, wav);
        sc = 10e-9/(max(abs(diff(wav(linspace(-0.05, 0.05, 2001)))))/(0.1/2000)/V(1)); % ~10 nanostrain
        E{q}(:, cols) = DASInterrogator.Backscatter(F, sc*(M.uDn + M.uUp), zO, Lp, dnu(q), P, sig);
    end
end
Mz = DASResponse.LayeredVSP(zO, t, top, V, rho, f0, tS, wav);
layO = sum(zO >= top, 2);
LGfix = 4;
LGopt = DASResponse.OptimumGauge(V(layO)', f0, rOpt, 4, 2);
uz = sc*(Mz.uDn + Mz.uUp);
% SNR = amplitude of the true differential-phase waveform fitted to the data
% around the first arrival / noise std before it (a fitted amplitude is not
% biased upwards by noise, unlike the raw peak)
snr = @(ph, tr, j) snrFit(ph, tr, t > tS + Mz.T(j) - 1.5/f0 & t < tS + Mz.T(j) + 1.5/f0, t < tS + Mz.T(j) - 2/f0);
SNR = nan(numel(zO), 2);
for G = unique([LGfix; LGopt])'
    D = cell(1, 3);
    for q = 1:3, D{q} = DASInterrogator.GaugeProduct(E{q}, G); end
    [e, ~] = DASInterrogator.DemodStrain(DASInterrogator.Aggregate(D, 'weighted'), kph*G, dt);
    ph = e*kph*G;                                       % differential phase (rad)
    rows = (1 + G/2:numel(zO) - G/2)';
    for j = rows'
        tr = kph*(uz(j + G/2, :) - uz(j - G/2, :));
        if G == LGfix, SNR(j, 1) = snr(ph(j - G/2, :), tr, j); end
        if G == LGopt(j), SNR(j, 2) = snr(ph(j - G/2, :), tr, j); end
    end
end
Tf = DASResponse.GaugeTradeoff(0.01:0.01:1.2);
lam = V/f0;
fprintf('   %-12s %8s %8s %8s %10s %10s %10s\n', 'layer', 'lambda', 'LG opt', 'SNR 4 m', 'SNR opt', 'gain', 'predicted');
for l = 1:3
    in = layO == l & zO > top(l) + 30 & zO < min([top(l + 1:end), 1000]) - 30 & all(isfinite(SNR), 2);
    Lo = LGopt(find(in, 1));
    pg = interp1(Tf.r, Tf.amp, Lo/lam(l))/interp1(Tf.r, Tf.amp, LGfix/lam(l));
    fprintf('   %4d-%4d m %7.0f m %6d m %8.1f %10.1f %10.2f %10.2f\n', top(l), min([top(l + 1:end), 1000]), ...
        lam(l), Lo, median(SNR(in, 1)), median(SNR(in, 2)), median(SNR(in, 2)./SNR(in, 1)), pg);
end

%% 5-6. Layered VSP with a reflector below the fibre
fprintf('\n5. Polarity of up-going waves (4 layers, reflector at 1150 m below the 998 m fibre)\n');
top = [0 250 600 1150];  V = [2000 3000 5500 4200];  rho = [2.10 2.35 2.65 2.45];
f0 = 60;  tS = 0.03;  dt = 1/2000;  t = (0:1999)*dt;  L = 10;  dz = 2;  z = (0:dz:998)';
zf = (z(1) - L/2:1:z(end) + L/2)';  off = L/2;  iC = round(z - zf(1)) + 1;
% displacement t*exp(-(pi f0 t)^2), so the particle velocity is a zero-phase
% Ricker and reflections peak at their two-way time
M = DASResponse.LayeredVSP(zf, t, top, V, rho, f0, tS, @(tt) tt.*exp(-(pi*f0*tt).^2));
vDn = gradient(M.uDn, dt);  vUp = gradient(M.uUp, dt);    % particle velocity
gaugeRate = @(v) (v(iC + off, :) - v(iC - off, :))/L;     % DAS strain rate
gaugeAvg = @(v) movmean(v, L + 1, 1);
Xdn = gaugeRate(vDn);  Xup = gaugeRate(vUp);
rng(4);  sigma = max(abs(Xdn(:)))/50;
X = Xdn + Xup + sigma*randn(size(Xdn)) + 3*sigma*movmean(randn(1, numel(t)), 30);
fprintf('   true reflection coefficients (displacement): %s at %s m, two-way times %s ms\n', ...
    sprintf('%+.3f ', M.R), sprintf('%d ', top(2:end)), sprintf('%.1f ', 1e3*M.TWT));
% polarity on noise-free data, receivers 400-560 m (reflection from 600 m)
in = z > 400 & z < 560;  vUpG = gaugeAvg(vUp);  vDnG = gaugeAvg(vDn);
% DAS polarity is compared on strain (time integral of strain rate): its
% wavelet is symmetric, whereas the strain-rate wavelet is odd
sgnDAS = peakPolarity(cumsum(Xup(in, :), 2), cumsum(Xdn(in, :), 2));
sgnGeo = peakPolarity(vUpG(iC(in), :), vDnG(iC(in), :));
fprintf('   up/down sign, receivers 400-560 m (R = %+.3f): DAS strain %+d, geophone %+d\n', M.R(2), sgnDAS, sgnGeo);
% processing
Xp = DASTools.Bandpass(DASTools.CommonMode(X), dt, 10, 150);
tt = DASTools.FirstBreaks(Xp, t, 0.008);
Vel = DASTools.StrainRateToVelocity(Xp, dz);
[Dn, Up] = DASTools.UpDownSeparation(Vel, dt, dz);
sgnConv = peakPolarity(Up(in, :), Dn(in, :));
fprintf('   after strain rate -> velocity conversion and f-k separation: %+d (geophone sign restored: %s)\n', ...
    sgnConv, string(sgnConv == sgnGeo));

fprintf('\n6. Corridor stack (window 60 ms after the down-going arrival)\n');
tOne = tt(:) - tS;                                       % one-way times from the picks
[cs, tw] = DASResponse.CorridorStack(Up, Dn, t, tOne, tS, 0.06, 0.8);
fprintf('   %-10s %10s %10s %10s %10s\n', 'reflector', 'TWT true', 'TWT stack', 'R true', 'R stack');
for i = 1:3
    w = abs(tw - M.TWT(i)) < 0.012;  [~, im] = max(abs(cs(w)));  tv = tw(w);
    fprintf('   %6d m %9.1f ms %8.1f ms %+10.3f %+10.3f\n', top(i + 1), 1e3*M.TWT(i), 1e3*tv(im), M.R(i), cs(find(w, 1) + im - 1));
end
fprintf('   the 1150 m reflector lies %d m below the end of the fibre\n', 1150 - z(end));
% spread over noise realisations: integration along the fibre makes the
% velocity noise correlated between channels, so a corridor of ~80 traces
% averages it down less than independent noise would
X0 = Xdn + Xup;  Rr = zeros(40, 3);
for s = 1:40
    rng(s);  Xs = X0 + sigma*randn(size(X0)) + 3*sigma*movmean(randn(1, numel(t)), 30);
    Xs = DASTools.Bandpass(DASTools.CommonMode(Xs), dt, 10, 150);
    [Ds, Us] = DASTools.UpDownSeparation(DASTools.StrainRateToVelocity(Xs, dz), dt, dz);
    ts = DASTools.FirstBreaks(Xs, t, 0.008);
    cr = DASResponse.CorridorStack(Us, Ds, t, ts(:) - tS, tS, 0.06, 0.8);
    for i = 1:3
        w = find(abs(tw - M.TWT(i)) < 0.012);  [~, im] = max(abs(cr(w)));  Rr(s, i) = cr(w(im));
    end
end
fprintf('   40 noise realisations: R = %s (mean +- std; true %s)\n', ...
    sprintf('%+.3f+-%.3f  ', [mean(Rr); std(Rr)]), sprintf('%+.3f ', M.R));

%% Figure
figure('Position', [50 50 1400 600]);
subplot(1, 4, 1);
kk = linspace(0, 0.3, 400);
plot(kk, abs(DASResponse.GaugeFilter(kk, 10)), 'k', kk, abs(DASResponse.GaugeFilter(kk, 10).*DASResponse.GaugeFilter(kk, 4)), 'r--');
xlabel('Wavenumber (1/m)');  ylabel('|response|');  legend('gauge 10 m', 'gauge 10 m x pulse 4 m');  grid on;
title('Wavenumber response');
subplot(1, 4, 2);
plot(T.r, T.amp, 'k', T.r, T.width - 1, 'r');  xline(rOpt, '--');
xlabel('LG / dominant wavelength');  legend('relative signal', 'wavelet broadening', 'Location', 'northwest');  grid on;
title('Gauge-length trade-off');
subplot(1, 4, 3);
imagesc(t, z, Up, [-1 1]*0.3*max(abs(Dn(:))));  colormap(gca, gray);  hold on;  plot(tt, z, 'r');
xlabel('Time (s)');  ylabel('Depth (m)');  title('Up-going particle velocity');
subplot(1, 4, 4);
plot(cs, 1e3*tw, 'k');  set(gca, 'YDir', 'reverse');  hold on;
for i = 1:3, yline(1e3*M.TWT(i), 'r:'); end
xlabel('Reflection coefficient');  ylabel('Two-way time (ms)');  title('Corridor stack');  grid on;

function s = peakPolarity(Up, Dn)
% Median over traces of sign(up-going peak) * sign(down-going peak).
[~, iu] = max(abs(Up), [], 2);  [~, id] = max(abs(Dn), [], 2);
n = size(Up, 1);
s = median(sign(Up(sub2ind(size(Up), (1:n)', iu))).*sign(Dn(sub2ind(size(Dn), (1:n)', id))));
end

function s = snrFit(ph, tr, inSig, inNoise)
% Fitted amplitude of the true waveform tr in the data ph, times the peak of
% tr, divided by the noise std before the arrival.
a = sum(ph(inSig).*tr(inSig))/sum(tr(inSig).^2);
s = abs(a)*max(abs(tr(inSig)))/std(ph(inNoise));
end
