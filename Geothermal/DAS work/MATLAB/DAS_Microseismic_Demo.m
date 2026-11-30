%% DAS microseismic monitoring workflow (downhole fibre, EGS well)
% Pre-processing, conversion, three event detectors, picking, location and
% relative magnitude, on a synthetic record whose true answer is known
% (MakeSyntheticMicroseismicDAS). Every step prints a check against the truth.
%
%   1. Pre-processing : bad channels, common-mode removal, band-pass, f-k filter
%   2. Conversion     : strain rate -> strain (time integration)
%                       strain rate -> particle velocity (spatial integration)
%   3. Detection      : (a) STA/LTA with network coincidence
%                       (b) semblance along hyperbolic moveouts (also gives a
%                           first location)
%                       (c) template matching with every detected event
%   4. Picking        : AIC picks of P and S around the predicted arrivals
%   5. Location       : grid search (distance from well, depth) with a
%                       posterior and 90% intervals
%   6. Magnitude      : relative magnitudes from geometry-corrected amplitudes
%                       and, for template detections, from amplitude ratios
%
% Base MATLAB only.

clear; close all; clc
D = MakeSyntheticMicroseismicDAS(1);
X = D.X;  t = D.t;  z = D.z;  dt = D.dt;  dz = D.dz;
ev = D.events;  nEv = height(ev);
tvTrue = ev.t0 + ev.r/D.Vp;                         % P arrival at the closest channel level
fprintf('Synthetic: %d channels x %d samples, %d events, random noise std %.3g\n', numel(z), numel(t), nEv, D.sigma);
nrm = @(A) sqrt(mean(A(:).^2))/D.sigma;             % RMS in units of the random noise

%% 1. Pre-processing
fprintf('\n1. Pre-processing (RMS of data - clean signal, in units of the random noise std)\n');
fprintf('   raw data                    : %6.2f\n', nrm(X - D.clean));
[X, bad] = DASTools.FixBadChannels(X);
fprintf('   bad channels found %d (true %d, matched %d); after repair : %6.2f\n', nnz(bad), nnz(D.badTrue), nnz(bad & D.badTrue), nrm(X - D.clean));
X = DASTools.CommonMode(X);
fprintf('   after common-mode removal   : %6.2f\n', nrm(X - D.clean));
f1 = 20;  f2 = 300;
X = DASTools.Bandpass(X, dt, f1, f2);
cleanB = DASTools.Bandpass(D.clean, dt, f1, f2);
fprintf('   after band-pass %d-%d Hz    : %6.2f (vs band-passed clean)\n', f1, f2, nrm(X - cleanB));
cmin = 2500;
X = DASTools.FKFilter(X, dt, dz, cmin);
cleanF = DASTools.FKFilter(cleanB, dt, dz, cmin);
fprintf('   after f-k filter |c| > %d   : %6.2f; signal kept by the f-k filter: %.1f%% of its energy\n', ...
    cmin, nrm(X - cleanF), 100*sum(cleanF(:).^2)/sum(cleanB(:).^2));
tubeF = DASTools.FKFilter(DASTools.Bandpass(D.tube, dt, f1, f2), dt, dz, cmin);
fprintf('   tube-wave energy left after the f-k filter: %.2f%%\n', 100*sum(tubeF(:).^2)/sum(D.tube(:).^2));
Xp = X;

%% 2. Conversion
fprintf('\n2. Conversion\n');
vRef = D.vGauge - mean(D.vGauge, 1);  vRef = DASTools.Bandpass(vRef, dt, f1, f2);
vClean = DASTools.Bandpass(DASTools.StrainRateToVelocity(D.clean, dz), dt, f1, f2);
vData = DASTools.StrainRateToVelocity(Xp, dz);
c = @(a, b) sum(a(:).*b(:))/sqrt(sum(a(:).^2)*sum(b(:).^2));
fprintf('   velocity from strain rate, noise-free: correlation with true gauge-averaged v_z %.4f, amplitude ratio %.3f\n', ...
    c(vClean, vRef), rms(vClean(:))/rms(vRef(:)));
fprintf('   velocity from processed data         : correlation %.3f\n', c(vData, DASTools.FKFilter(vRef, dt, dz, cmin)));
Eps = DASTools.StrainRateToStrain(Xp, dt, f1);
back = diff(Eps, 1, 2)/dt;  mid = 0.5*(Xp(:, 1:end-1) + Xp(:, 2:end));
fprintf('   strain (time integral): d(strain)/dt reproduces the strain rate, correlation %.4f\n', c(back, DASTools.Bandpass(mid, dt, f1, f2)));

%% 3a. Detection: STA/LTA with coincidence
fprintf('\n3a. STA/LTA (5 ms / 100 ms, ratio > 4; channels held on for 0.1 s; trigger when 20%% more channels are on than in the noise background)\n');
R = DASTools.STALTA(Xp, dt, 0.005, 0.1);
tTrig = DASTools.Coincidence(R, t, 4, 0.2, 0.25, 0.1);
ReportDetections('STA/LTA', tTrig, ev, D);
fprintf('   trigger times: %s s (true first P arrivals: %s s)\n', mat2str(round(tTrig, 3)), mat2str(round(tvTrue', 3)));

%% 3b. Detection: semblance scan
fprintf('\n3b. Semblance along hyperbolic P moveouts (every 5th channel, 1000 samples/s)\n');
ich = 1:5:numel(z);  it = 1:2:numel(t);
tic
Sb = DASTools.SemblanceScan(Xp(ich, it), t(it), z(ich), D.Vp, 0:30:1500, 50:30:800, 0.01);
fprintf('   scan of %d hypotheses in %.1f s\n', 51*26, toc);
thrS = median(Sb.S) + 12*1.4826*median(abs(Sb.S - median(Sb.S)));
[tv, sv] = DASTools.PeakTimes(Sb.S, t(it), thrS, 0.35);
cat = struct('tv', {}, 'zv', {}, 'r', {});
for k = 1:numel(tv)
    i = find(t(it) == tv(k), 1);
    cat(k).zv = Sb.zv(i);  cat(k).r = Sb.r(i);
    % semblance is high over the whole pulse, so its maximum is a poor time;
    % the vertex time is refined to the envelope peak of the moveout-corrected stack
    s = DASTools.StackAlong(Xp, t, z, D.Vp, cat(k).zv, cat(k).r);
    w = abs(t - tv(k)) < 0.02;  env = DASTools.Envelope(s);  env(~w) = 0;
    [~, im] = max(env);  cat(k).tv = t(im);
end
ReportDetections('Semblance', [cat.tv], ev, D);
for k = 1:numel(cat)
    [~, e] = min(abs(tvTrue - cat(k).tv));
    fprintf('   detection %d (semblance %.2f): vertex time %.4f s (true %.4f), first location r = %3.0f m, z = %4.0f m (true event %d: r %3.0f, z %4.0f)\n', ...
        k, sv(k), cat(k).tv, tvTrue(e), cat(k).r, cat(k).zv, e, ev.r(e), ev.zs(e));
end

%% 4-5. Picking and location of every semblance detection
fprintf('\n4-5. AIC picks and grid-search location\n');
fprintf('   %-5s %6s %6s %16s %6s %6s %16s %7s %7s %8s\n', 'event', 'P', 'S', 'r (90%)', 'true', ...
    'z', '(90%)', 'true', 'err(m)', 'b(ms)');
Loc = struct([]);
for k = 1:numel(cat)
    tp0 = cat(k).tv + (sqrt(cat(k).r^2 + (z - cat(k).zv).^2) - cat(k).r)/D.Vp;
    to0 = cat(k).tv - cat(k).r/D.Vp;
    ts0 = to0 + sqrt(cat(k).r^2 + (z - cat(k).zv).^2)/D.Vs;
    [tp, snrP] = DASTools.PickPhase(Xp, t, tp0, 0.012, 0.005);
    [ts, snrS] = DASTools.PickPhase(Xp, t, ts0, 0.02, 0.005);
    okP = snrP > 3;  okS = snrS > 3;
    L1 = DASTools.LocateGrid(z(okP), tp(okP), z(okS), ts(okS), D.Vp, D.Vs, 0:10:1000, 0:10:1500);
    L1 = DASTools.LocateGrid(z(okP), tp(okP), z(okS), ts(okS), D.Vp, D.Vs, ...
        max(0, L1.r - 40):1:L1.r + 40, max(0, L1.z - 40):1:L1.z + 40);
    [~, e] = min(abs(tvTrue - cat(k).tv));
    err = hypot(L1.r - ev.r(e), L1.z - ev.zs(e));
    fprintf('   %-5d %6d %6d %4.0f (%3.0f-%3.0f) %6.0f %6.0f (%4.0f-%4.0f) %7.0f %7.1f %8.2f\n', e, nnz(okP), nnz(okS), ...
        L1.r, L1.rCI, ev.r(e), L1.z, L1.zCI, ev.zs(e), err, 1e3*L1.b);
    L1.event = e;  L1.tp = tp;  L1.okP = okP;
    Loc = [Loc, L1]; %#ok<AGROW>
end

% Sensitivity to the velocity model: relocate the first event with Vp and Vs 2% too low
k = 1;  okP = Loc(k).okP;  tpk = Loc(k).tp;
Rz = sqrt(Loc(k).r^2 + (z - Loc(k).z).^2);
[ts, snrS] = DASTools.PickPhase(Xp, t, Loc(k).t0 + Rz/D.Vs, 0.02, 0.005);
Lw = DASTools.LocateGrid(z(okP), tpk(okP), z(snrS > 3), ts(snrS > 3), 0.98*D.Vp, 0.98*D.Vs, 200:1:500, 650:1:950);
e = Loc(k).event;
fprintf(['   velocity model 2%% too slow: event %d located at r %.0f m, z %.0f m, error %.0f m, 90%% interval r %.0f-%.0f m;\n' ...
    '   the interval reflects pick noise only, so model errors must be added separately on real data\n'], ...
    e, Lw.r, Lw.z, hypot(Lw.r - ev.r(e), Lw.z - ev.zs(e)), Lw.rCI);

%% 6a. Relative magnitudes from geometry-corrected P amplitudes
fprintf('\n6a. Relative magnitude (reference: the first located event)\n');
logA = zeros(numel(Loc), 1);
for k = 1:numel(Loc)
    logA(k) = DASTools.LogAmplitude(Xp, t, z, Loc(k).tp, Loc(k).okP, Loc(k).r, Loc(k).z, 0.003);
end
ref = Loc(1).event;
for k = 1:numel(Loc)
    e = Loc(k).event;
    fprintf('   event %d: dM = %+5.2f (true %+5.2f)\n', e, (logA(k) - logA(1))/1.5, ev.M(e) - ev.M(ref));
end

%% 3c. Template matching with every located event
fprintf(['\n3c. Template matching (each located event as a template, window 0.26 s, channels where the\n' ...
    '    template signal is above the noise; matches overlapping a catalogued event are skipped)\n']);
m = round(0.26/dt);
newDet = [];
noiseE = m*median(mean(Xp(:, 1:round(0.25/dt)).^2, 2));   % noise energy per window (first 0.25 s)
for k = 1:numel(Loc)
    i0 = round((cat(k).tv - 0.01 - t(1))/dt) + 1;
    Tm = Xp(:, i0:i0 + m - 1);
    useCh = sum(Tm.^2, 2) > 4*noiseE;               % template SNR (energy) > 4
    cc = DASTools.TemplateMatch(Xp(useCh, :), Tm(useCh, :));
    tc = t(1:numel(cc)) + 0.01;                     % refer to the template's vertex time
    med = median(cc);  thr = med + 12*1.4826*median(abs(cc - med));
    [tk, vk] = DASTools.PeakTimes(cc, tc, thr, 0.3);
    for q = 1:numel(tk)
        dts = tk(q) - [cat.tv];
        if any(dts > -0.27 & dts < 0.27), continue; end   % overlaps a catalogued event
        j = round((tk(q) - 0.01 - t(1))/dt) + 1;
        Y = Xp(useCh, j:j + m - 1);  Tm = Tm(useCh, :);
        ratio = sum(Tm(:).*Y(:))/sum(Tm(:).^2);    % least-squares amplitude ratio
        newDet(end+1, :) = [tk(q), vk(q), k, ratio]; %#ok<SAGROW>
        fprintf('   template %d (event %d, %d channels): NEW detection at %.3f s, mean CC %.2f (threshold %.2f), amplitude ratio %.3f -> dM = %+.2f\n', ...
            k, Loc(k).event, nnz(useCh), tk(q), vk(q), thr, ratio, log10(max(ratio, eps))/1.5);
        Tm = Xp(:, i0:i0 + m - 1);
    end
end
for q = 1:size(newDet, 1)
    [dtm, e] = min(abs(tvTrue - newDet(q, 1)));
    eT = Loc(newDet(q, 3)).event;
    fprintf('   -> matches true event %d (time error %.1f ms); true dM relative to event %d = %+.2f; located at the template position r %.0f m, z %.0f m (true %0.f, %0.f)\n', ...
        e, 1e3*dtm, eT, ev.M(e) - ev.M(eT), Loc(newDet(q, 3)).r, Loc(newDet(q, 3)).z, ev.r(e), ev.zs(e));
end
if isempty(newDet), fprintf('   no new detections\n'); end

%% Figures
figure('Name', 'DAS microseismic', 'Color', 'w', 'Position', [50 50 1300 700]);
clim0 = 4*D.sigma;
subplot(1, 4, 1); imagesc(t, z, D.X); clim([-15 15]*D.sigma); colormap(gray); title('Raw strain rate'); xlabel('Time (s)'); ylabel('Depth (m)');
subplot(1, 4, 2); imagesc(t, z, Xp); clim([-clim0 clim0]); title('Processed'); xlabel('Time (s)');
subplot(1, 4, 3); plot(t(it), Sb.S, 'k'); hold on; yline(thrS, 'r--'); plot(tvTrue, 0*tvTrue + 1.02*max(Sb.S), 'rv', 'MarkerFaceColor', 'r');
xlabel('Time (s)'); ylabel('Max semblance'); title('Semblance detector'); legend('semblance', 'threshold', 'true events', 'Location', 'northeast'); axis tight
subplot(1, 4, 4); hold on
for k = 1:numel(Loc)
    plot(Loc(k).r, Loc(k).z, 'ko', 'MarkerSize', 9, 'LineWidth', 1.2);
    plot(ev.r(Loc(k).event), ev.zs(Loc(k).event), 'r+', 'MarkerSize', 10, 'LineWidth', 1.5);
end
plot(0*z, z, 'b', 'LineWidth', 3); set(gca, 'YDir', 'reverse'); axis([0 800 0 1500]); grid on; box on
xlabel('Distance from well (m)'); ylabel('Depth (m)'); title('Locations (o) and truth (+)')

%% ======================================================================
function ReportDetections(name, tDet, ev, D)
% A detection counts for an event if it lies between the event's first P
% arrival on the fibre - 20 ms and its last S arrival + 20 ms.
hit = false(height(ev), 1);  used = false(size(tDet));
for e = 1:height(ev)
    R = sqrt(ev.r(e)^2 + (D.z - ev.zs(e)).^2);
    a = ev.t0(e) + min(R)/D.Vp - 0.02;  b = ev.t0(e) + max(R)/D.Vs + 0.02;
    i = find(tDet >= a & tDet <= b & ~used, 1);
    if ~isempty(i), hit(e) = true;  used(i) = true; end
end
fprintf('   %s: %d detections, %d of %d true events found, %d false; missed events: %s\n', name, numel(tDet), ...
    nnz(hit), height(ev), nnz(~used), mat2str(find(~hit)'));
end
