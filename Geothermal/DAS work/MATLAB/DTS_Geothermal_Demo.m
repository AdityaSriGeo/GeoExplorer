%% Distributed temperature sensing in geothermal wells
% Hartog (2017) Ch. 4, 5.1.4 and 7.8. Each step prints a check against the truth:
%   1. Raman DTS        single- vs double-ended, with hydrogen darkening of the
%                       fibre in the hot part of the well
%   2. feed zones       mass rates of three feed zones of a production well from
%                       the flowing temperature profile (Ramey model + mixing)
%   3. warm-back        injectivity profile from the temperature recovery after
%                       an injection test (radial conduction model)
%   4. hot slug         injection profile from the speed of a warm slug of water
%   5. Brillouin        strain and temperature from frequency shift and intensity
clear; close all;
rng(9);
K0 = 273.15;
dz = 1;  z = (0:dz:1500)';
Tg = 15 + 0.09*z;                                   % geotherm (deg C)

%% 2 (model used in 1). Production well with three feed zones
zf = [1400 1100 800];  q = [2.0 3.0 2.5];           % kg/s
Afac = 4200*3/(2*pi*3);                             % c_p f(t)/(2 pi k), m per (kg/s)
Tw = FibreDTS.ProductionProfile(z, Tg, zf, q, Afac);
Tw(isnan(Tw)) = Tg(isnan(Tw));                      % below the deepest zone: static

%% 1. Raman DTS on a loop down and back up the well
theta = FibreDTS.RamanTheta(440);                   % 633 K
dB = 1/(10*log10(exp(1))*1000);                     % dB/km -> 1/m
Lc = 50;  ds = 1;
Tloop = [20*ones(Lc, 1); Tw; flipud(Tw); 20*ones(Lc, 1)] + K0;   % coils at 20 C at both ends
zLoop = [nan(Lc, 1); z; flipud(z); nan(Lc, 1)];
dA = 0.1*dB*ones(size(Tloop));                      % factory differential loss 0.1 dB/km
dA(zLoop > 1000) = dA(zLoop > 1000) + 1.5*dB;       % darkening where the well is hot
noise = 0.002;
[Ias, Is] = FibreDTS.RamanTraces(Tloop, ds, dA, theta);
Rf = Ias./Is.*(1 + noise*randn(size(Ias)));
[Ias2, Is2] = FibreDTS.RamanTraces(flipud(Tloop), ds, flipud(dA), theta);
Rb = flipud(Ias2./Is2.*(1 + noise*randn(size(Ias2))));
iref = (1:Lc)';
Tse = FibreDTS.SingleEnded(Rf, ds, 20 + K0, iref, 0.1*dB, theta) - K0;
Tde = FibreDTS.DoubleEnded(Rf, Rb, 20 + K0, iref, theta) - K0;
down = Lc + (1:numel(z))';  upl = Lc + numel(z) + (numel(z):-1:1)';
TdtsSE = Tse(down);  TdtsDE = (Tde(down) + Tde(upl))/2;   % both legs at each depth
fprintf('1. Raman DTS (440 cm^-1, theta = %.1f K), ratio noise %.1f%%, darkening +1.5 dB/km below 1000 m\n', theta, 100*noise);
fprintf('   single-ended (factory loss assumed): error at 500 m %+.2f C, at 1000 m %+.2f C, at 1500 m %+.2f C\n', ...
    TdtsSE(z == 500) - Tw(z == 500), TdtsSE(z == 1000) - Tw(z == 1000), TdtsSE(end) - Tw(end));
fprintf('   double-ended: bias %+.3f C, rms error %.2f C (noise only); single-ended rms error %.2f C\n', ...
    mean(TdtsDE - Tw), sqrt(mean((TdtsDE - Tw).^2)), sqrt(mean((TdtsSE - Tw).^2)));

%% 2. Feed zones from the flowing profile
use = z < 1390 & z > 20;
qEst = FibreDTS.InvertInflow(z, TdtsDE, Tg, zf, sum(q), Afac, use);
qClean = FibreDTS.InvertInflow(z, Tw, Tg, zf, sum(q), Afac, use);
fprintf('\n2. Feed-zone mass rates from the flowing temperature (total %.1f kg/s from surface)\n', sum(q));
fprintf('   %-8s %8s %14s %14s\n', 'zone', 'true', 'from DTS', 'noise-free');
for i = 1:3, fprintf('   %-6d m %8.2f %14.2f %14.2f\n', zf(i), q(i), qEst(i), qClean(i)); end
fprintf('   temperature steps at the zones: %s C\n', sprintf('%.2f ', arrayfun(@(a) Tw(z == a - 1) - Tw(z == a + 1), zf)));
fprintf('   (data and inversion use the same model; with model errors:)\n');
for fa = [0.7 1.3]
    qA = FibreDTS.InvertInflow(z, TdtsDE, Tg, zf, sum(q), fa*Afac, use);
    fprintf('   heat-exchange factor A assumed %3.0f%% of true : rates %s kg/s\n', 100*fa, sprintf('%.2f ', qA));
end
qG = FibreDTS.InvertInflow(z, TdtsDE, 15 + 0.095*z, zf, sum(q), Afac, use);
fprintf('   geotherm gradient assumed 95 instead of 90 C/km: rates %s kg/s\n', sprintf('%.2f ', qG));

%% 3. Warm-back after an injection test
fprintf('\n3. Warm-back: 12 h injection of 3 kg/s at 40 C, recovery observed for 7 days\n');
zi = [1200 1300 1420];  fi = [0.6 0.3 0.1];  hz = 10;   % zones, share, thickness (m)
Tinj = 40;  ti = 12*3600;  Vtot = 3/1000*ti;          % m^3
rhoCw = 3.9e6;  rhoCr = 2.4e6;  kappa = 1.2e-6;  rw = 0.1;
rcTrue = zeros(size(z));
for i = 1:3
    in = abs(z - zi(i)) < hz/2;
    rcTrue(in) = sqrt(fi(i)*Vtot/hz*rhoCw/(pi*rhoCr));   % thermal front radius
end
tObs = [2 6 12 24 48 96 168]*3600;
rcGrid = 0:0.05:4;
Th = FibreDTS.WarmBackTable(rcGrid, ti, tObs, kappa, rw);
thTrue = interp1(rcGrid', Th, rcTrue, 'pchip');
Tobs = Tg - thTrue.*(Tg - Tinj) + 0.05*randn(numel(z), numel(tObs));
deep = z > 1000;
rcEst = FibreDTS.WarmBackInvert(Tobs(deep, :), Tg(deep), Tinj, rcGrid, Th);
zd = z(deep);
fprintf('   true cooled radii %s m\n', sprintf('%.2f ', unique(rcTrue(rcTrue > 0))));
fprintf('   %-8s %10s %12s %12s %12s\n', 'zone', 'share', 'rc true', 'rc est', 'share est');
sh = arrayfun(@(i) sum(rcEst(abs(zd - zi(i)) < hz/2 + 2).^2), 1:3);  sh = sh/sum(sh);
for i = 1:3
    in = abs(zd - zi(i)) < hz/2 - 1;
    fprintf('   %-6d m %9.0f%% %10.2f m %10.2f m %11.1f%%\n', zi(i), 100*fi(i), median(rcTrue(z > 1000 & abs(z - zi(i)) < hz/2 - 1)), ...
        median(rcEst(in)), 100*sh(i));
end
fprintf('   (same model for data and inversion; with the rock diffusivity wrong:)\n');
for kf = [0.8 1.25]
    ThK = FibreDTS.WarmBackTable(rcGrid, ti, tObs, kf*kappa, rw);
    rK = FibreDTS.WarmBackInvert(Tobs(deep, :), Tg(deep), Tinj, rcGrid, ThK);
    shK = arrayfun(@(i) sum(rK(abs(zd - zi(i)) < hz/2 + 2).^2), 1:3);
    fprintf('   diffusivity assumed %3.0f%% of true: shares %s, cooled radii %s m\n', 100*kf, ...
        sprintf('%.1f%% ', 100*shK/sum(shK)), sprintf('%.2f ', arrayfun(@(i) median(rK(abs(zd - zi(i)) < hz/2 - 1)), 1:3)));
end
nz = abs(zd - 1250) < 20 | zd < 1150;
fprintf('   outside the zones: median rc %.2f m (true 0); after 48 h the rock there has recovered %.0f%%, the 60%% zone %.0f%%\n', ...
    median(rcEst(nz)), 100*(1 - Th(1, 5)), 100*(1 - interp1(rcGrid, Th(:, 5), rcTrue(z == zi(1)))));

%% 4. Hot slug
fprintf('\n4. Hot slug: injection 0.02 m^3/s, warm slug (+15 C) tracked by DTS every 30 s\n');
A = pi*0.1^2;  Qinj = 0.02;
Qz = Qinj*ones(size(z));
for i = 1:3                                        % flow leaves linearly across each zone
    Qz = Qz - fi(i)*Qinj*min(max((z - (zi(i) - hz/2))/hz, 0), 1);
end
v = Qz/A;
tau = [0; cumsum(dz./max(v(1:end - 1), 1e-9))];
tD = 0:30:5400;
Ts = Tg - 60 + 15*exp(-0.5*((tD - 300 - tau)/60).^2);   % injection temperature profile + slug
Ts = Ts + 0.1*randn(size(Ts));
[vS, tA] = FibreDTS.SlugVelocity(Ts, tD, z, 20);
QS = vS*A;
iv = [0 1195; 1205 1295; 1305 1415];
fprintf('   %-14s %10s %10s\n', 'interval', 'Q true', 'Q est');
Qi = zeros(1, 3);
for k = 1:3
    in = z > iv(k, 1) + 10 & z < iv(k, 2) - 10 & isfinite(QS);
    Qi(k) = median(QS(in));
    fprintf('   %4d-%4d m %10.4f %10.4f\n', iv(k, 1), iv(k, 2), median(Qz(in)), Qi(k));
end
shS = -diff([Qi, 0])/Qi(1);
fprintf('   injection share per zone: %s (true %s)\n', sprintf('%.1f%% ', 100*shS), sprintf('%.0f%% ', 100*fi));

%% 5. Brillouin: strain and temperature
fprintf('\n5. Brillouin separation (Hartog 2017 Section 5.1.4.1 coefficients)\n');
M = [0.046 1.07; -8e-4 0.36];                      % [MHz/microstrain MHz/K; %/microstrain %/K]
sig = [1 0.36];                                    % noise: 1 MHz, 0.36 %
eTrue = 400*exp(-0.5*((z - 900)/5).^2);            % casing deformation (microstrain)
dTtrue = Tw - Tg;                                  % temperature change from static
obs = M*[eTrue'; dTtrue'] + sig'.*randn(2, numel(z));
[eE, TE, C] = FibreDTS.BrillouinSeparate(obs(1, :), obs(2, :), M, sig);
fprintf('   predicted std: strain %.1f microstrain, temperature %.2f K; measured %.1f and %.2f\n', ...
    sqrt(C(1, 1)), sqrt(C(2, 2)), std(eE - eTrue), std(TE - dTtrue));
[~, k] = max(movmean(eE, 9));
fprintf('   deformation found at %d m (true 900 m), peak %.0f microstrain after 9-sample smoothing (smoothed truth %.0f)\n', ...
    z(k), max(movmean(eE, 9)), max(movmean(eTrue, 9)));
fprintf('   frequency alone (no intensity, temperature ignored) would read %.0f microstrain per K of warming as strain\n', M(1, 2)/M(1, 1));

%% Figure
figure('Position', [50 50 1400 600]);
subplot(1, 5, 1);
plot(Tg, z, 'k:', Tw, z, 'k', TdtsSE, z, 'r', TdtsDE, z, 'b');  set(gca, 'YDir', 'reverse');  grid on;
xlabel('T (C)');  ylabel('Depth (m)');  legend('geotherm', 'true', 'single-ended', 'double-ended', 'Location', 'southwest');
title('Raman DTS');
subplot(1, 5, 2);
plot(TdtsDE - Tg, z, 'b', Tw - Tg, z, 'k');  set(gca, 'YDir', 'reverse');  grid on;
for i = 1:3, yline(zf(i), 'r:'); end
xlabel('T - geotherm (C)');  title('Feed zones');
subplot(1, 5, 3);
plot(Tobs(deep, [1 4 7]), zd);  set(gca, 'YDir', 'reverse');  grid on;
xlabel('T (C)');  legend('2 h', '24 h', '7 d', 'Location', 'southwest');  title('Warm-back');
subplot(1, 5, 4);
imagesc(tD/60, z, Ts - Ts(:, 1));  colorbar;  xlabel('Time (min)');  title('Hot slug (C)');
subplot(1, 5, 5);
plot(eE, z, 'Color', [0.7 0.7 0.7]);  hold on;  plot(eTrue, z, 'k', 'LineWidth', 1.5);
set(gca, 'YDir', 'reverse');  grid on;  xlabel('Strain (microstrain)');  title('Brillouin strain');
