%% Reflectivity modelling vs. the convolutional FAVO model
% Computes angle gathers of the example well with ReflectivityForward
% (exact P-SV interface physics, internal multiples, mode conversions,
% transmission losses and, optionally, attenuation along the path) and
% compares them with the convolutional FAVOForward used by the inversions
% (linearised Aki-Richards primaries, phase velocities only).
% The difference measures what the convolutional model leaves out.
% Self-checks:
%   1. single interface: ReflectivityForward reproduces the exact Zoeppritz
%      PP coefficient (ZoeppritzRpp, Aki & Richards 5.40)
%   2. normal incidence, no attenuation, weak contrasts: the full response
%      approaches the convolutional model
% Base MATLAB only. Uses ../FAVO_Inversion.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));
cfg = DefaultConfig();
S = load(cfg.dataFile);
phi = S.Phi(:);  clay = S.Clay(:);  sw = min(max(S.Sw(:), 0.001), 0.999);
dt = S.TimeSeis(2) - S.TimeSeis(1);  nm = numel(phi);  nd = nm - 1;
op = SeismicSetup(dt, nd, cfg);

%% Check 1: single interface vs exact Zoeppritz (gas sand under shale)
rpE = cfg.rp;  rpE.fluidModel = 'uniform';  opE = op;  opE.rp = rpE;
ph2 = [0.16; 0.30];  cl2 = [0.65; 0.06];  sw2 = [1; 0.27];
[V2, S2, R2] = RockPhysicsModel(ph2, cl2, sw2, cfg.f0, rpE);
maxErr = 0;
for th = [0 15 30 45]
    opE.theta = th;
    [~, Rr] = ReflectivityForward(ph2, cl2, sw2, opE, struct('attenuation', false, 'nmo', false));
    Rz = ZoeppritzRpp(V2(1), S2(1), R2(1), V2(2), S2(2), R2(2), sind(th)/V2(1));
    maxErr = max(maxErr, max(abs(Rr - Rz)));
    fprintf('  %2d deg: Zoeppritz Rpp %.5f, reflectivity method %.5f (all frequencies)\n', th, Rz, mean(real(Rr)));
end
fprintf('Check 1 - single interface vs exact Zoeppritz: max |difference| = %.1e\n', maxErr);
Z = V2.*R2;
fprintf('          normal incidence (Z2 - Z1)/(Z2 + Z1) = %.5f\n', (Z(2) - Z(1))/(Z(2) + Z(1)));

%% Full well: reflectivity vs convolutional model
tic
SeisRefl  = ReflectivityForward(phi, clay, sw, op, struct('attenuation', false, 'nmo', true));
SeisReflQ = ReflectivityForward(phi, clay, sw, op, struct('attenuation', true,  'nmo', true));
fprintf('Reflectivity modelling of %d layers x %d angles x %d frequencies (twice): %.1f s\n', nm, numel(op.theta), numel(op.fpos), toc);
SeisConv = reshape(FAVOForward(phi, clay, sw, op), nd, numel(op.theta));
edge = 15;  in = edge+1:nd-edge;                     % ignore the trace ends (half-space edge effects)
fprintf('\nRMS difference relative to the convolutional FAVO model (samples %d-%d):\n', in(1), in(end));
fprintf('  angle | reflectivity, no attenuation | reflectivity with attenuation | noise std / rms signal\n');
for it = 1:numel(op.theta)
    r = rms(SeisConv(in, it));
    fprintf('  %4d  |            %5.1f %%            |            %5.1f %%             |   %5.1f %%\n', op.theta(it), ...
        100*rms(SeisRefl(in, it) - SeisConv(in, it))/r, 100*rms(SeisReflQ(in, it) - SeisConv(in, it))/r, 100*cfg.noiseStd/r);
end

figure('Name', 'Reflectivity vs convolutional', 'Color', 'w');
for it = 1:numel(op.theta)
    subplot(1, numel(op.theta), it);  hold on
    plot(SeisConv(:, it), S.TimeSeis, 'k', 'LineWidth', 1.5);
    plot(SeisRefl(:, it), S.TimeSeis, 'b--', 'LineWidth', 1.2);
    plot(SeisReflQ(:, it), S.TimeSeis, 'r', 'LineWidth', 1);
    set(gca, 'YDir', 'reverse');  axis tight;  grid on;  box on
    title(sprintf('\theta = %d^\circ', op.theta(it)));
    if it == 1, ylabel('Time (s)'); legend({'convolutional (FAVOForward)', 'reflectivity, elastic', 'reflectivity, attenuating'}, 'Location', 'southoutside'); end
end
