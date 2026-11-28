function R = ReportResults(P, X, label, xMap)
% REPORTRESULTS  Summary statistics and figures of an inversion.
%   R = ReportResults(P, X, label, xMap)
%   P    : problem from ProblemSetup
%   X    : posterior models in logit space (3nm x n): ES-MDA ensemble or
%          MCMC samples
%   label: method name used in titles, e.g. 'ES-MDA'
%   xMap : Gauss-Newton MAP (logit), drawn as a reference (optional)
%   R    : struct with the posterior properties and summary numbers

cfg = P.cfg;  rp = cfg.rp;  f0 = cfg.f0;
tag = sprintf('%s, %s forward', label, upper(cfg.forwardModel));
q = @(A, p) prctile(A, p, 2);
col = [1 0.6 0.6];  lc = 'r';
if contains(label, 'MCMC'), col = [0.6 0.7 1];  lc = 'b'; end

[R.Phi, R.Clay, R.Sw] = InvUtils.Unpack(X, P.bnd);
[R.Vp, R.Vs, R.Rho, R.Dp] = ElasticAttributes(R.Phi, R.Clay, R.Sw, f0, rp);
[PhiPr, ClayPr, SwPr] = InvUtils.Unpack(P.mprior, P.bnd);
hasMap = nargin > 3 && ~isempty(xMap);
if hasMap
    [PhiMap, ClayMap, SwMap] = InvUtils.Unpack(xMap, P.bnd);
    [VpMap, VsMap, RhoMap, DpMap] = ElasticAttributes(PhiMap, ClayMap, SwMap, f0, rp);
end

% --- summary ---
R.dataMisfit = rms(P.dObs - P.fwd(mean(X, 2)));
fprintf('\n[%s] data RMS misfit of the posterior mean %.2e (noise %.1e)\n', tag, R.dataMisfit, cfg.noiseStd);
fprintf('[%s] posterior mean vs. logs (RMS): phi %.3f, clay %.3f', tag, ...
    rms(mean(R.Phi, 2) - P.PhiLog), rms(mean(R.Clay, 2) - P.ClayLog));
if P.hasSw
    R.swRMS = rms(mean(R.Sw, 2) - P.SwLog);  R.swCorr = InvUtils.Corr(mean(R.Sw, 2), P.SwLog);
    fprintf(', Sw %.3f (prior %.3f), Sw correlation %.2f', R.swRMS, rms(SwPr - P.SwLog), R.swCorr);
end
fprintf('\n');
if P.hasTruth
    [VpT, VsT, RhoT, DpT] = ElasticAttributes(P.PhiLog, P.ClayLog, P.SwLog, f0, rp);
    fprintf('[%s] derived: Vp RMS error %.3f km/s, Rho %.3f g/cc; Dp correlation with truth %.2f\n', tag, ...
        rms(mean(R.Vp, 2) - VpT), rms(mean(R.Rho, 2) - RhoT), InvUtils.Corr(mean(R.Dp, 2), DpT));
end

% calibration check: fraction of the true values inside the P5-P95
% interval (about 0.90 for a well-calibrated posterior; much lower means
% the uncertainty is overconfident). Values on a bound (e.g. Sw = 1 in
% shale and brine sand) cannot lie inside the interval of a continuous
% posterior on the open logit interval, so coverage is also reported for
% the samples more than 1% of the range away from the bounds.
truth = {P.PhiLog, P.ClayLog, []};  if P.hasSw, truth{3} = P.SwLog; end
post  = {R.Phi, R.Clay, R.Sw};  nm_ = {'phi', 'clay', 'Sw'};
R.coverage = nan(1, 3);  R.coverageInterior = nan(1, 3);
txtAll = '';  txtIn = '';
for k = 1:3
    if isempty(truth{k}), continue; end
    in = truth{k} >= q(post{k}, 5) & truth{k} <= q(post{k}, 95);
    b = P.bnd(k, :);  tol = 0.01*(b(2) - b(1));
    interior = truth{k} > b(1) + tol & truth{k} < b(2) - tol;
    R.coverage(k) = mean(in);  R.coverageInterior(k) = mean(in(interior));
    txtAll = [txtAll, sprintf(' %s %.2f', nm_{k}, R.coverage(k))]; %#ok<AGROW>
    txtIn  = [txtIn,  sprintf(' %s %.2f (%d samples)', nm_{k}, R.coverageInterior(k), sum(interior))]; %#ok<AGROW>
end
fprintf('[%s] coverage of the logs by P5-P95 (ideal about 0.90): all samples%s; away from bounds%s\n', tag, txtAll, txtIn);

% per-zone water saturation (zone average of every posterior model)
if ~isempty(P.Zones)
    fprintf('[%s] water saturation per zone (zone average):\n', tag);
    fprintf('    %-14s %7s %10s %16s %10s\n', 'zone', 'true Sw', 'post mean', 'P5-P95', 'P(Sw<0.5)');
    nz = numel(P.Zones);
    R.zoneSw = zeros(nz, 1);  R.zonePgas = zeros(nz, 1);
    for k = 1:nz
        idx = P.Zones(k).top:P.Zones(k).base;
        zs = mean(R.Sw(idx, :), 1);
        R.zoneSw(k) = mean(zs);  R.zonePgas(k) = mean(zs < 0.5);
        trueSw = NaN;  if P.hasSw, trueSw = mean(P.SwLog(idx)); end
        fprintf('    %-14s %7.2f %10.2f %7.2f - %5.2f %10.2f\n', P.Zones(k).name, trueSw, R.zoneSw(k), ...
            prctile(zs, 5), prctile(zs, 95), R.zonePgas(k));
    end
end

Time = P.Time;  TimeSeis = P.TimeSeis;  op = P.op;  theta = cfg.theta;

% --- Figure: data and spectral decomposition ---
figure('Name', ['Seismic data and spectral decomposition (' tag ')'], 'Color', 'w');
for it = 1:P.ntheta
    subplot(1, P.ntheta + 1, 1);  hold on
    plot(P.Seis(:, it)/max(abs(P.Seis(:))) + 2*(it-1), TimeSeis, 'k', 'LineWidth', 1.2);
    subplot(1, P.ntheta + 1, it + 1);
    imagesc(cfg.fBands, TimeSeis, squeeze(P.dComp(:, it, :)));
    colormap(gca, RedBlue());  clim(max(abs(P.dComp(:)))*[-1 1]);
    xlabel('Frequency (Hz)');  title(sprintf('\\theta = %d^\\circ', theta(it)));
end
subplot(1, P.ntheta + 1, 1);
set(gca, 'YDir', 'reverse');  axis tight;  box on;  grid on
xticks(2*(0:P.ntheta-1));  xticklabels(compose('%d^\\circ', theta));
ylabel('Time (s)');  title('Angle gathers');

% --- Figure: petrophysical properties ---
figure('Name', ['Petrophysical properties (' tag ')'], 'Color', 'w');
names = {'Porosity', 'Clay volume', 'Water saturation'};
post = {R.Phi, R.Clay, R.Sw};  pri = {PhiPr, ClayPr, SwPr};
logs = {P.PhiLog, P.ClayLog, []};  if P.hasSw, logs{3} = P.SwLog; end
if hasMap, map = {PhiMap, ClayMap, SwMap}; end
for k = 1:3
    subplot(1, 3, k);  hold on
    PlotBand(Time, q(post{k}, 5), q(post{k}, 95), col);
    if ~isempty(logs{k}), plot(logs{k}, Time, 'k', 'LineWidth', 1.5); end
    plot(pri{k}, Time, 'Color', [0.4 0.4 0.4], 'LineWidth', 1);
    plot(mean(post{k}, 2), Time, lc, 'LineWidth', 2);
    if hasMap, plot(map{k}, Time, 'g--', 'LineWidth', 1.2); end
    set(gca, 'YDir', 'reverse');  axis tight;  box on;  grid on;  xlabel(names{k});
    if k == 1, ylabel('Time (s)'); end
end
leg = {'P5-P95', 'Log', 'Prior mean', [label ' mean']};
if hasMap, leg{end+1} = 'Gauss-Newton MAP'; end
legend(leg, 'Location', 'best');
sgtitle(tag);

% --- Figure: elastic properties and dispersion implied by the rock physics ---
figure('Name', ['Elastic properties and dispersion (' tag ')'], 'Color', 'w');
names = {sprintf('V_P at %g Hz (km/s)', f0), 'V_S (km/s)', '\rho (g/cm^3)', 'D_p = dlnV_P/df (10^{-3} Hz^{-1})'};
post = {R.Vp, R.Vs, R.Rho, R.Dp};
ref = {[], [], [], []};
if P.hasTruth, ref = {VpT, VsT, RhoT, DpT};
elseif P.hasElastic, ref = {P.VpLog, P.VsLog, P.RhoLog, []}; end
if hasMap, map = {VpMap, VsMap, RhoMap, DpMap}; end
for k = 1:4
    subplot(1, 4, k);  hold on
    PlotBand(Time, q(post{k}, 5), q(post{k}, 95), col);
    if ~isempty(ref{k}), plot(ref{k}, Time, 'k', 'LineWidth', 1.5); end
    plot(mean(post{k}, 2), Time, lc, 'LineWidth', 2);
    if hasMap, plot(map{k}, Time, 'g--', 'LineWidth', 1.2); end
    set(gca, 'YDir', 'reverse');  axis tight;  box on;  grid on;  xlabel(names{k});
    if k == 1, ylabel('Time (s)'); end
end
sgtitle(tag);

% --- Figure: data fit per frequency band (far angle) ---
dPred = SpectralDecomposition(reshape(P.fwd(mean(X, 2)), P.nd, P.ntheta), op);
showBands = unique([1, ceil(op.nBands/2), op.nBands]);
figure('Name', ['Data fit per band (' tag ')'], 'Color', 'w');
for k = 1:numel(showBands)
    kb = showBands(k);
    subplot(1, numel(showBands), k);  hold on
    plot(P.dComp(:, end, kb), TimeSeis, 'k', 'LineWidth', 1.5);
    plot(dPred(:, end, kb), TimeSeis, lc, 'LineWidth', 1.2);
    set(gca, 'YDir', 'reverse');  axis tight;  box on;  grid on
    title(sprintf('%g Hz, \\theta = %d^\\circ', cfg.fBands(kb), theta(end)));
    if k == 1, ylabel('Time (s)'); legend({'Observed', 'Predicted'}); end
end
sgtitle(tag);

% --- Figure: rock-physics velocity dispersion ---
figure('Name', 'Rock-physics velocity dispersion', 'Color', 'w');
fr = 1:200;  swList = [1, 0.9, 0.7, 0.5, 0.3, 0.1];
hold on
for k = 1:numel(swList)
    v = RockPhysicsModel(mean(P.PhiLog), mean(P.ClayLog), swList(k), fr, rp);
    plot(fr, v, 'LineWidth', 1.5, 'DisplayName', sprintf('S_w = %.1f', swList(k)));
end
xline(f0, ':', 'f_0', 'HandleVisibility', 'off');
xlabel('Frequency (Hz)');  ylabel('V_P (km/s)');  grid on;  box on;  legend('Location', 'eastoutside');
title(sprintf('%s sand, %s saturation, \\phi = %.2f, V_{cl} = %.2f', rp.dryModel, rp.fluidModel, ...
    mean(P.PhiLog), mean(P.ClayLog)));
end

function PlotBand(t, lo, hi, col)
fill([lo; flipud(hi)], [t; flipud(t)], col, 'EdgeColor', 'none', 'FaceAlpha', 0.6);
end

function c = RedBlue()
x = linspace(0, 1, 128)';
c = [[x; ones(128, 1)], [x; flipud(x)], [ones(128, 1); flipud(x)]];
end
