%% DAS interrogator: from raw coherent Rayleigh backscatter to strain
% Simulates what a heterodyne/homodyne phase-measuring DAS unit records and
% demodulates it (Hartog 2017, Ch. 3.1.4, 6 and 9.1.3). Each step prints a
% check against a known answer:
%   1. fading statistics      backscatter power is exponential (Rayleigh speckle)
%   2. frequency decorrelation intensity correlation = sinc^2(dnu*tau_p) (Eq. 6.13)
%   3. demodulation           gauge differential phase + Itoh unwrapping -> strain
%   4. unwrapping limit       strain rates above pi*fR/(k*LG) fail, as predicted
%   5. frequency diversity    3 probe frequencies, three aggregation rules
%   6. linearity              non-linearity vs gauge length / pulse length
%   7. 3x3 coupler            phase recovery with a non-ideal coupler
clear; close all;
P = DASInterrogator.Defaults();
k = DASInterrogator.PhasePerMetre(P);

%% Geometry and acquisition
Lfib = 600;  ds = 0.05;            % fibre length, scatterer cell (m)
Lp = 4;                            % fibre length occupied by the pulse (m)
tauP = 2*P.n*Lp/P.c;               % pulse duration (s)
dzOut = 1;  zOut = (10:dzOut:590)';
LG = 10;  G = LG/dzOut;            % gauge length (m), in output samples
fR = 5000;  dt = 1/fR;  nt = 1000;  t = (0:nt - 1)*dt;
sig = 0.02;                        % receiver noise / rms backscatter
dnu = [0, 100e6, 200e6];           % probe frequencies (> 1/tauP apart)
F = DASInterrogator.Scatterers(Lfib, ds, 3);
Lim = DASInterrogator.Limits(Lfib, LG, fR, P);
fprintf('Fibre %d m, pulse %.0f ns (%g m), gauge %g m, %d shots/s\n', Lfib, tauP*1e9, Lp, LG, fR);
fprintf('Design limits: max pulse rate %.0f kHz, Nyquist %g Hz, max strain rate %.3g 1/s, %.3g strain per rad\n', ...
    Lim.fRmax/1e3, Lim.fNyq, Lim.rateMax, Lim.epsPerRad);

%% Fibre displacement u(z, t)
% (a) down-going P wave, 3000 m/s, Ricker 60 Hz displacement, peak strain 20 nanostrain
% (b) patch 300-320 m: uniform 250 Hz strain, peak strain rate 0.6 x the limit
% (c) patch 450-470 m: same, 1.5 x the limit (must fail to unwrap)
V = 3000;  f0 = 60;
uWave = @(z, tt) DASTools.Ricker(tt - 0.03 - z/V, f0);
zz = linspace(0, 600, 6001);  tt = linspace(0, 0.2, 2001);
[ZZ, TT] = ndgrid(zz, tt);
epsW = diff(uWave(ZZ, TT), 1, 1)/(zz(2) - zz(1));
Aw = 20e-9/max(abs(epsW(:)));                      % displacement amplitude for 20 nanostrain
fv = 250;  wv = 2*pi*fv;
epsA = 0.6*Lim.rateMax/wv;  epsB = 1.5*Lim.rateMax/wv;
patch = @(z, z1, L) min(max(z - z1, 0), L);        % elongation of a patch up to z
uFun = @(z, tt) Aw*uWave(z, tt) + sin(wv*tt).*(epsA*patch(z, 300, 20) + epsB*patch(z, 450, 20));
fprintf('Patch A strain amplitude %.1f nanostrain (%.1f rad), patch B %.1f nanostrain (%.1f rad)\n', ...
    epsA*1e9, epsA*k*LG, epsB*1e9, epsB*k*LG);

%% Simulate three probe frequencies (blocks of shots to limit memory)
E = cell(1, 3);
for q = 1:3
    E{q} = zeros(numel(zOut), nt);
    for b = 1:250:nt
        cols = b:min(b + 249, nt);
        E{q}(:, cols) = DASInterrogator.Backscatter(F, uFun(F.z, t(cols)), zOut, Lp, dnu(q), P, sig);
    end
end

%% 1. Fading statistics (single frequency, first shot)
Pw = abs(E{1}(:, 1)).^2;  Pw = Pw/mean(Pw);
fprintf('\n1. Fading: P/<P> < 0.1 on %.1f%% of positions (exponential law: %.1f%%), > 3 on %.1f%% (law %.1f%%)\n', ...
    100*mean(Pw < 0.1), 100*(1 - exp(-0.1)), 100*mean(Pw > 3), 100*exp(-3));

%% 2. Decorrelation with probe frequency (Eq. 6.13)
fprintf('\n2. Intensity correlation between probe frequencies (pulse %.0f ns, 30 fibres x 580 m)\n', tauP*1e9);
zq = (10:2:590)';  xs = [0.25 0.5 1 4];  I0 = [];  I1 = cell(1, 4);
for rep = 1:30
    Fq = DASInterrogator.Scatterers(Lfib, ds, 100 + rep);
    I0 = [I0; abs(DASInterrogator.Backscatter(Fq, zeros(numel(Fq.z), 1), zq, Lp, 0, P, 0)).^2]; %#ok<AGROW>
    for ix = 1:4
        I1{ix} = [I1{ix}; abs(DASInterrogator.Backscatter(Fq, zeros(numel(Fq.z), 1), zq, Lp, xs(ix)/tauP, P, 0)).^2];
    end
end
for ix = 1:4
    x = xs(ix);  cc = corrcoef(I0, I1{ix});
    fprintf('   dnu = %.2f/tau_p = %5.1f MHz: correlation %.2f (sinc^2 law %.2f)\n', ...
        x, x/tauP/1e6, cc(1, 2), (sin(pi*x)/(pi*x))^2);
end

%% 3. Demodulation of one frequency
zc = zOut(1 + G/2:end - G/2);                      % gauge centres
% true gauge strain: displacement averaged over the pulse at each gauge end
off = ((1:16) - 0.5)/16*Lp - Lp/2;
avgP = @(z) mean(cell2mat(reshape(arrayfun(@(o) uFun(z + o, t), off, 'UniformOutput', false), 1, 1, [])), 3);
epsTrue = (avgP(zc + LG/2) - avgP(zc - LG/2))/LG;
epsTrue = epsTrue - mean(epsTrue, 2);
D = cellfun(@(e) DASInterrogator.GaugeProduct(e, G), E, 'UniformOutput', false);
[eps1, rate1] = DASInterrogator.DemodStrain(D{1}, k*LG, dt);
inA = zc > 300 + LG/2 + Lp & zc < 320 - LG/2 - Lp;
inB = zc > 450 + LG/2 + Lp & zc < 470 - LG/2 - Lp;
quiet = zc > 30 & zc < 280 | zc > 340 & zc < 430 | zc > 490 & zc < 580;
errRMS = sqrt(mean((eps1 - epsTrue).^2, 2));
wave = quiet & max(abs(epsTrue), [], 2) > 5e-9;
fprintf('\n3. Single-frequency demodulation (gauge %g m)\n', LG);
fprintf('   P wave (peak 20 nanostrain): median rms error %.2f nanostrain (%.1f%% of peak)\n', ...
    1e9*median(errRMS(wave)), 100*median(errRMS(wave))/20e-9);
fprintf('   strain rate: d(strain)/dt from unwrapped phase equals the increment output to %.1e\n', ...
    max(abs(rate1(:, 2:end) - diff(eps1, 1, 2)/dt), [], 'all')/max(abs(rate1(:))));

%% 4. Unwrapping limit
eA = sqrt(mean((eps1(inA, :) - epsTrue(inA, :)).^2, 2))/epsA;
eB = sqrt(mean((eps1(inB, :) - epsTrue(inB, :)).^2, 2))/epsB;
fprintf('\n4. Unwrapping (limit %.3g 1/s)\n', Lim.rateMax);
fprintf('   patch A, 0.6 x limit: rms error %.1f%% of the amplitude (median over channels)\n', 100*median(eA));
fprintf('   patch B, 1.5 x limit: rms error %.0f%% of the amplitude -> unwrapping fails as predicted\n', 100*median(eB));

%% 5. Frequency diversity
fprintf('\n5. Fading and frequency diversity: rms strain error in quiet channels (nanostrain)\n');
names = {'frequency 1', 'frequency 2', 'frequency 3', 'strongest', 'weighted', 'median'};
errs = zeros(numel(zc), 6);
for q = 1:3
    eq = DASInterrogator.DemodStrain(D{q}, k*LG, dt);
    errs(:, q) = sqrt(mean((eq - epsTrue).^2, 2));
end
meth = {'strongest', 'weighted', 'median'};
for m = 1:3
    eq = DASInterrogator.DemodStrain(DASInterrogator.Aggregate(D, meth{m}), k*LG, dt);
    errs(:, 3 + m) = sqrt(mean((eq - epsTrue).^2, 2));
end
ref = median(errs(quiet, 1));
fprintf('   %-12s %8s %8s %12s\n', 'method', 'median', 'P99', 'channels > 5x');
for m = 1:6
    e = errs(quiet, m);
    fprintf('   %-12s %8.3f %8.3f %12d\n', names{m}, 1e9*median(e), 1e9*prctileSorted(e, 99), sum(e > 5*ref));
end

%% 6. Linearity vs gauge length / pulse length (Section 6.5.5)
fprintf('\n6. Linearity: uniform strain ramp, 100 m of fibre, 40 realisations per ratio\n');
FL = DASInterrogator.Scatterers(120, ds, 5);
ramp = linspace(0, 1, 200);
for ratio = [1 2 5 10]
    LGr = ratio*Lp;  Gr = LGr/dzOut;  nl = [];
    for rep = 1:40
        FL.a = (randn(size(FL.z)) + 1i*randn(size(FL.z)))/sqrt(2);
        e0 = 3/(k*LGr);                                % 3 rad over the full ramp
        Er = DASInterrogator.Backscatter(FL, FL.z*(e0*ramp), (10:dzOut:110)', Lp, 0, P, 0);
        er = DASInterrogator.DemodStrain(DASInterrogator.GaugeProduct(Er, Gr), k*LGr, 1);
        lin = e0*(ramp - mean(ramp));
        nl = [nl; sqrt(mean((er - lin).^2, 2))/e0]; %#ok<AGROW>
    end
    fprintf('   LG/Lp = %2d: rms departure from linear %.2f%% of the range (median), %.2f%% (P95)\n', ...
        ratio, 100*median(nl), 100*prctileSorted(nl, 95));
end

%% 7. 3x3 coupler phase recovery (Section 6.3.4)
rng(7);
tc = (0:4999)'/5000;
phiT = 16*sin(2*pi*3*tc) + 2*sin(2*pi*17*tc);           % rad, many fringes
thTrue = deg2rad([0, -114, 127]);  M = [1.0 0.8 1.15];  Kc = [0.9 0.7 0.95];
S = M.*(1 + Kc.*sin(phiT + thTrue)) + 0.01*randn(numel(tc), 3);
ph1 = DASInterrogator.Coupler3x3Phase(S, deg2rad([0, -120, 120]));
cal = DASInterrogator.Coupler3x3Calibrate(S);
ph2 = DASInterrogator.Coupler3x3Phase(S, cal);
e1 = ph1 - phiT;  e1 = e1 - mean(e1);  e2 = ph2 - phiT;  e2 = e2 - mean(e2);
fprintf('\n7. 3x3 coupler, true output angles (0, %.0f, %.0f) deg, unequal gains and fringe visibility\n', ...
    rad2deg(thTrue(2)), rad2deg(thTrue(3)));
fprintf('   nominal 120-degree angles, mean/std normalisation : rms phase error %.3f rad\n', sqrt(mean(e1.^2)));
fprintf('   calibrated from the data (angles %.1f, %.1f deg)  : rms phase error %.3f rad (noise floor ~%.3f)\n', ...
    rad2deg(cal.theta(2)), rad2deg(cal.theta(3)), sqrt(mean(e2.^2)), 0.01/mean(M.*Kc)*sqrt(2/3));

%% Figure
figure('Position', [50 50 1400 700]);
subplot(1, 4, 1);
plot(10*log10(abs(E{1}(:, 1)).^2), zOut, 'k');  set(gca, 'YDir', 'reverse');
xlabel('Backscatter power (dB)');  ylabel('Distance (m)');  title('Fading (one frequency)');
subplot(1, 4, 2);
imagesc(t, zc, 1e9*eps1, [-30 30]);  colormap(gca, gray);
xlabel('Time (s)');  title('Strain, one frequency (nanostrain)');
subplot(1, 4, 3);
eW = DASInterrogator.DemodStrain(DASInterrogator.Aggregate(D, 'weighted'), k*LG, dt);
imagesc(t, zc, 1e9*eW, [-30 30]);  colormap(gca, gray);
xlabel('Time (s)');  title('Strain, 3 frequencies (weighted)');
subplot(1, 4, 4);
semilogx(1e9*errs(:, 1), zc, 'Color', [0.6 0.6 0.6]);  hold on;
semilogx(1e9*errs(:, 5), zc, 'k', 'LineWidth', 1.2);  set(gca, 'YDir', 'reverse');
xlabel('rms strain error (nanostrain)');  legend('1 frequency', '3 frequencies', 'Location', 'southeast');
title('Noise along the fibre');  grid on;

function v = prctileSorted(x, p)
% Percentile by sorting (no Statistics Toolbox needed).
x = sort(x(:));  v = x(max(1, round(p/100*numel(x))));
end
