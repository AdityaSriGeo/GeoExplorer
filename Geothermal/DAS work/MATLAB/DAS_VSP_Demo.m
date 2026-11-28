%% DAS zero-offset VSP: velocity model and wavefield separation
% On a synthetic DAS VSP with a known layered model (MakeSyntheticVSPDAS):
%   1. Pre-processing : common-mode removal, band-pass
%   2. First breaks   : AIC onset + envelope-peak refinement
%   3. Velocity       : (a) interval velocity by sliding regression of the
%                           first-break times
%                       (b) interval velocity from sub-sample cross-correlation
%                           delays between neighbouring channels
%   4. Separation     : f-k up/down separation; the reflection coefficient of
%                       the granite top is measured from the separated fields
% Each step prints a check against the true model. Base MATLAB only.

clear; close all; clc
D = MakeSyntheticVSPDAS(2);
X = D.X;  t = D.t;  z = D.z;  dt = D.dt;  dz = D.dz;
fprintf('Synthetic VSP: %d channels x %d samples, layers %s m, Vp %s m/s\n', numel(z), numel(t), mat2str(D.top), mat2str(D.Vl));

%% 1. Pre-processing
X = DASTools.CommonMode(X);
X = DASTools.Bandpass(X, dt, 10, 150);

%% 2. First breaks
tt = DASTools.FirstBreaks(X, t, 0.008);
err = tt - D.ttTrue;
fprintf('\n2. First breaks: error vs true arrival time, median %.2f ms, RMS %.2f ms\n', 1e3*median(err), 1e3*rms(err));

%% 3a. Interval velocity from first-break regression
win = 40;
Va = DASTools.IntervalVelocity(z, tt, win);

%% 3b. Interval velocity from cross-correlation delays
% keep only the direct wave: mute outside [first break - 20 ms, + 25 ms]
Xm = zeros(size(X));
for j = 1:numel(z)
    w = DASTools.Ramp(t, tt(j) - 0.03, tt(j) - 0.02).*(1 - DASTools.Ramp(t, tt(j) + 0.025, tt(j) + 0.035));
    Xm(j, :) = X(j, :).*w;
end
d = DASTools.XCorrDelays(Xm, dt, 0.005);           % delay channel j+1 vs j
dS = movmean(d, round(win/dz));                     % smooth over the same 40 m
Vb = [NaN; dz./dS];                                 % at channel j+1

fprintf('\n3. Interval velocity per layer (median, away from interfaces), true vs estimated\n');
fprintf('   %-12s %8s %16s %16s\n', 'layer', 'true', '(a) regression', '(b) xcorr');
edges = [D.top, 1000];
for l = 1:3
    in = z > edges(l) + 30 & z < edges(l + 1) - 30;
    fprintf('   %4.0f-%4.0f m  %8.0f %10.0f (%+4.1f%%) %10.0f (%+4.1f%%)\n', edges(l), min(edges(l + 1), 998), D.Vl(l), ...
        median(Va(in), 'omitnan'), 100*(median(Va(in), 'omitnan')/D.Vl(l) - 1), ...
        median(Vb(in), 'omitnan'), 100*(median(Vb(in), 'omitnan')/D.Vl(l) - 1));
end

%% 4. Up/down separation and reflection coefficient
[Dn, Up] = DASTools.UpDownSeparation(X, dt, dz);
[~, i600] = min(abs(z - 600));  t600 = tt(i600);
in2 = find(z > 300 & z < 560);  hw = round(0.012/dt);
Rk = NaN(numel(in2), 1);
for q = 1:numel(in2)
    j = in2(q);
    id = round((tt(j) - t(1))/dt) + 1 + (-hw:hw);
    iu = round((2*t600 - tt(j) - t(1))/dt) + 1 + (-hw:hw);
    if iu(end) > numel(t), continue; end
    % strain rate of an up-going wave has the opposite sign of a down-going
    % wave with the same particle velocity, hence the minus sign
    Rk(q) = -sum(Up(j, iu).*Dn(j, id))/sum(Dn(j, id).^2);
end
fprintf('\n4. Reflection coefficient of the granite top from the separated wavefields (300-560 m):\n');
Rs = sort(Rk(~isnan(Rk)));  nR = numel(Rs);
fprintf('   estimated %.3f (P5-P95 over channels %.3f to %.3f), true %.3f\n', median(Rs), ...
    Rs(max(1, round(0.05*nR))), Rs(round(0.95*nR)), D.R23);
below = z > 640;
fprintf('   leakage: up-going energy below 640 m (where there is no up-going wave) is %.2f%% of the down-going energy there\n', ...
    100*sum(Up(below, :).^2, 'all')/sum(Dn(below, :).^2, 'all'));

%% Figures
figure('Name', 'DAS VSP', 'Color', 'w', 'Position', [50 50 1300 650]);
cl = 0.3*max(abs(X(:)));
subplot(1, 4, 1); imagesc(t, z, X); clim([-cl cl]); colormap(gray); hold on; plot(tt, z, 'r', 'LineWidth', 1);
title('Strain rate + first breaks'); xlabel('Time (s)'); ylabel('Depth (m)')
subplot(1, 4, 2); imagesc(t, z, Dn); clim([-cl cl]); title('Down-going'); xlabel('Time (s)')
subplot(1, 4, 3); imagesc(t, z, Up); clim([-cl cl]/3); title('Up-going (x3)'); xlabel('Time (s)')
subplot(1, 4, 4);
Vtrue = D.Vl(sum(z >= D.top, 2));
plot(Vtrue, z, 'k', 'LineWidth', 2); hold on; plot(Va, z, 'r'); plot(Vb, z, 'b');
set(gca, 'YDir', 'reverse'); grid on; xlim([1000 7000]); xlabel('Vp (m/s)'); title('Interval velocity')
legend('true', '(a) regression', '(b) xcorr', 'Location', 'southwest')
