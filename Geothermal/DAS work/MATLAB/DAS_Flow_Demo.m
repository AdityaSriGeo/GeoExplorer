%% DAS flow monitoring in a geothermal production well
% Hartog (2017) Section 9.5.1. Synthetic vertical production well (fibre
% 0-1000 m, 2 m channels, 2 kHz), brine entering at three feed zones and
% flowing up a 0.2 m bore; above 300 m the brine flashes (0.3% gas by
% volume), which slows the tube waves. Each step prints a check against
% the truth:
%   1. tube-wave Doppler   down- and up-going tube-wave speeds -> flow speed
%                          and sound speed per depth window
%   2. gas fraction        from the sound speed (White tube wave + Wood mixture)
%   3. band energy         feed zones from high-frequency noise, relative inflow
%   4. low-frequency DAS   a cooling front carried by the flow: temperature
%                          change and flow speed from its arrival times
%   5. flow allocation     inflow per feed zone from the speed profiles
% Assumptions are stated where they enter; see the README.
clear; close all;
rng(8);
dz = 2;  z = (0:dz:1000)';  fs = 2000;  dt = 1/fs;  nt = 40000;  % 20 s
A = pi*0.1^2;                                       % bore area (m^2)
zf = [850 700 450];  Qf = [0.020 0.030 0.025];     % feed zones (m), inflow (m^3/s)
Q = zeros(size(z));  for i = 1:3, Q(z < zf(i)) = Q(z < zf(i)) + Qf(i); end
vTrue = Q/A;                                        % upward flow speed
F = struct('rhol', 900, 'Kl', 1.8e9, 'rhog', 10, 'Kg', 2.6e6, 'mu', 25e9);
aTrue = 0.003*(z < 300);                            % gas volume fraction
cTrue = DASFlow.TubeWaveSpeed(aTrue, F);
fprintf('Well: feed zones at %s m, inflow %s m^3/s; flow speed %s m/s; tube waves %.0f m/s (%.0f m/s above 300 m)\n', ...
    sprintf('%d ', zf), sprintf('%.3f ', Qf), sprintf('%.2f ', unique(vTrue)'), cTrue(end), cTrue(1));

%% Synthetic DAS record
% Tube waves: broadband (10-150 Hz) noise travelling down at c - v and up at
% c + v, built in the frequency domain with exact (fractional) delays. The
% band is below c/(2 dz) everywhere, so the waves are not spatially aliased
% (the f-k separation in TubeWaveSpeeds needs that).
f = (0:nt - 1)'/(nt*dt);  f(f > fs/2) = f(f > fs/2) - fs;
band = @(f1, f2) double(abs(f) >= f1 & abs(f) <= f2);
Sdn = fft(randn(nt, 1)).*band(10, 150);  Sup = fft(randn(nt, 1)).*band(10, 150);
tauDn = [0; cumsum(dz./(cTrue(1:end - 1) - vTrue(1:end - 1)))];            % from the top
tauUp = flipud([0; cumsum(flipud(dz./(cTrue(2:end) + vTrue(2:end))))]);     % from the bottom
X = zeros(numel(z), nt);
for j = 1:numel(z)
    X(j, :) = real(ifft(Sdn.*exp(-2i*pi*f*tauDn(j)) + Sup.*exp(-2i*pi*f*tauUp(j))))';
end
X = X/std(X(:));
% Feed-zone noise: local 400-900 Hz turbulence noise, rms proportional to the
% inflow (Patterson's linear rms-flow relation, Section 9.5.1.1), +-6 m wide.
kQ = 0.4/0.03;
for i = 1:3
    wgt = exp(-0.5*((z - zf(i))/6).^2);
    N = real(ifft(fft(randn(nt, numel(z))).*band(400, 900)))';
    X = X + kQ*Qf(i)*wgt.*N/std(N(:));
end
X = X + 0.3*randn(size(X));                         % instrument noise

%% 1. Tube-wave Doppler
zc = (60:20:940)';
[cDn, cUp] = DASFlow.TubeWaveSpeeds(X, dt, z, zc, 60, 16, 0.12);
[vEst, cEst] = DASFlow.Doppler(cDn, cUp);
vT = interp1(z, vTrue, zc);  cT = interp1(z, cTrue, zc);
iv = [0 300 450 700 850 1000];
fprintf('\n1. Tube-wave Doppler (windows +-60 m, 20 s of data); intervals away from changes (+-60 m)\n');
fprintf('   %-12s %10s %10s %10s %10s\n', 'interval', 'v true', 'v est', 'c true', 'c est');
for k = 1:numel(iv) - 1
    in = zc > iv(k) + 60 & zc < iv(k + 1) - 60;
    if ~any(in), continue; end
    fprintf('   %4d-%4d m %8.2f %8.2f %10.0f %10.0f   (%d window(s); spread over windows %.2f m/s)\n', iv(k), iv(k + 1), ...
        median(vT(in)), median(vEst(in)), median(cT(in)), median(cEst(in)), nnz(in), std(vEst(in)));
end

%% 2. Gas fraction from the sound speed
aEst = DASFlow.GasFraction(cEst, F);
fprintf('\n2. Gas volume fraction from the tube-wave speed\n');
fprintf('   above 300 m: estimated %.2f%% (true 0.30%%); below 370 m: %.3f%% (true 0)\n', ...
    100*median(aEst(zc < 230), 'omitnan'), 100*median(aEst(zc > 370), 'omitnan'));

%% 3. Band energy
E = DASFlow.BandEnergy(X, dt, [10 150; 400 900]);
bg = median(E(:, 2));
excess = sqrt(max(E(:, 2).^2 - bg^2, 0));
fprintf('\n3. Band energy 400-900 Hz: feed zones and relative inflow (rms proportional to flow assumed)\n');
fprintf('   %-8s %10s %10s %12s %12s\n', 'zone', 'peak at', 'true', 'share est', 'share true');
sh = zeros(1, 3);
for i = 1:3
    in = abs(z - zf(i)) <= 20;  [~, k] = max(excess.*in);
    sh(i) = sum(excess(in));
end
sh = sh/sum(sh);
for i = 1:3
    in = abs(z - zf(i)) <= 20;  [~, k] = max(excess.*in);
    fprintf('   %-8d %8d m %8d m %11.1f%% %11.1f%%\n', i, z(k), zf(i), 100*sh(i), 100*Qf(i)/sum(Qf));
end
others = excess(all(abs(z - zf) > 20, 2));
fprintf('   largest excess away from the zones: %.2f of the weakest zone peak\n', max(others)/min(arrayfun(@(i) max(excess(abs(z - zf(i)) <= 20)), 1:3)));

%% 4. Low-frequency DAS: cooling front carried by the flow
P = DASInterrogator.Defaults();  aT = DASFlow.ThermalStrainCoeff(P);
fsL = 20;  dtL = 1/fsL;  tL = (0:24000 - 1)*dtL;   % 20 min at 20 samples/s
dT0 = -2;  t0 = 50;                                % 2 K cooler fluid from 845 m at t = 50 s
tArr = inf(size(z));  up = find(z <= 845);       % travel time upwards from 845 m
tArr(up) = t0 + flipud(cumsum(flipud([dz./vTrue(up(2:end)); 0])));
Ttrue = dT0*0.5*(1 + erf((tL - tArr)/5));          % front smoothed over ~5 s
XL = aT*[zeros(numel(z), 1), diff(Ttrue, 1, 2)]/dtL;                    % strain rate
XL = XL + 1e-7*randn(size(XL)) + 3e-7*randn(1, numel(tL));              % noise + common-mode drift
% common mode from the quiet fibre below the deepest feed zone (no flow)
[Y, tY] = DASFlow.LowFrequency(XL, dtL, 0.05, 20, z > 870);
dTest = Y/aT;
[vLF, tA] = DASFlow.FrontVelocity(dTest, tY, z, 0.5, 40);
fprintf('\n4. Low-frequency DAS (strain-equivalent %.2f microstrain per K)\n', aT*1e6);
fprintf('   temperature change recovered: median %.2f K over channels reached by the front (true %.1f K)\n', ...
    median(dTest(isfinite(tArr) & tArr < tY(end) - 60, end)), dT0);
fprintf('   %-12s %10s %10s\n', 'interval', 'v true', 'v est');
for k = 1:numel(iv) - 1
    in = z > iv(k) + 30 & z < iv(k + 1) - 30 & isfinite(vLF);
    if ~any(in) || iv(k) >= 845, continue; end
    fprintf('   %4d-%4d m %8.2f %8.2f +- %.2f\n', iv(k), iv(k + 1), median(vTrue(in)), median(vLF(in)), std(vLF(in)));
end

%% 5. Flow allocation
fprintf('\n5. Inflow per feed zone = A x (speed above - speed below), m^3/s\n');
fprintf('   %-8s %8s %10s %10s\n', 'zone', 'true', 'Doppler', 'LF front');
edges = [300 450 700 850 1000];
spd = @(v, zz, a, b) median(v(zz > a + 40 & zz < b - 40), 'omitnan');
vD = [spd(vEst, zc, 300, 450), spd(vEst, zc, 450, 700), spd(vEst, zc, 700, 850), 0];
vL = [spd(vLF, z, 300, 450), spd(vLF, z, 450, 700), spd(vLF, z, 700, 850), 0];
for i = 1:3
    fprintf('   %-6d m %8.3f %10.3f %10.3f\n', zf(i), Qf(i), A*(vD(4 - i) - vD(5 - i)), A*(vL(4 - i) - vL(5 - i)));
end

%% Figure
figure('Position', [50 50 1300 600]);
subplot(1, 4, 1);
imagesc((0:999)*dt, z, X(:, 1:1000));  colormap(gca, gray);  xlabel('Time (s)');  ylabel('Depth (m)');
title('DAS record (first 0.5 s)');
subplot(1, 4, 2);
plot(vTrue, z, 'k', vEst, zc, 'ro', vLF, z, 'b.');  set(gca, 'YDir', 'reverse');  grid on;
xlabel('Flow speed (m/s)');  legend('true', 'tube-wave Doppler', 'LF front', 'Location', 'southwest');
title('Flow speed');
subplot(1, 4, 3);
plot(cTrue, z, 'k', cEst, zc, 'ro');  set(gca, 'YDir', 'reverse');  grid on;
xlabel('Tube-wave speed (m/s)');  title('Sound speed (flashing above 300 m)');
subplot(1, 4, 4);
imagesc(tY, z, dTest, [-2.5 0.5]);  colorbar;  xlabel('Time (s)');  title('LF-DAS temperature change (K)');
