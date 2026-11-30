%% Microseismic location with vertical, L-shaped and turning fibre trajectories
% Hartog (2017) Section 9.5.2: a fibre with vertical and horizontal sections
% can triangulate events, which a single vertical fibre cannot. This demo
% quantifies that with P and S picks from three trajectories:
%   A  vertical well, 0-2000 m
%   B  L-shaped: kick-off 800 m, build 6 deg/30 m, lateral due north (planar)
%   C  as B, but the lateral turns 1 deg/30 m (not planar)
% Picks: every 10 m of fibre where the directivity is > 0.05 of its maximum
% (straight fibre: cos^2 for P, |cos sin| for SV), Gaussian pick noise
% 0.5 ms (P) and 1 ms (S). Homogeneous granite. Checks: location error,
% 90% intervals, and the posterior odds of the mirror image across the
% vertical plane of the heel.
% (Picking itself is tested in DAS_Microseismic_Demo.)
clear; close all;
Vp = 5800;  Vs = 3400;  sP = 0.5e-3;  sS = 1e-3;
md = (0:10:2600)';
W = {DASLocation3D.Trajectory(md(md <= 2000), 1e9, 6, 0, 0), ...
     DASLocation3D.Trajectory(md, 800, 6, 0, 0), ...
     DASLocation3D.Trajectory(md, 800, 6, 0, 1)};
names = {'A vertical', 'B L-shaped (planar)', 'C turning lateral'};
ev = [ 250  700 1000;
      -180 1200 1300;
       400 1500  900;
       120  400 1150;
      -350  900  800];
box = [-800 800; -400 2200; 0 2000];  h = 40;
nrm = [1 0 0];  p0 = [0 0 0];               % vertical plane of the heel (x = 0)
rng(5);
for w = 1:3
    fprintf('\n%s: fibre ends at x %.0f, y %.0f, z %.0f m\n', names{w}, W{w}.xyz(end, :));
    fprintf('   %-5s %6s %6s %18s %10s %24s %14s %14s\n', 'event', 'nP', 'nS', 'located (x y z)', 'error', ...
        '90% widths x/y/z (m)', 'mirror odds', 'err to mirror');
    for e = 1:size(ev, 1)
        src = ev(e, :);
        [aP, aS] = DASLocation3D.Directivity(W{w}.xyz, W{w}.tan, src);
        d = vecnorm(W{w}.xyz - src, 2, 2);
        iP = aP > 0.05;  iS = aS > 0.05*0.5;          % SV directivity peaks at 0.5
        tP = d(iP)/Vp + sP*randn(nnz(iP), 1);
        tS = d(iS)/Vs + sS*randn(nnz(iS), 1);
        L = DASLocation3D.Locate(W{w}.xyz(iP, :), tP, W{w}.xyz(iS, :), tS, Vp, Vs, box, h);
        err = norm(L.xyz - src);
        if w == 1
            % vertical fibre: distance and depth only
            rT = hypot(src(1), src(2));  rL = hypot(L.xyz(1), L.xyz(2));
            fprintf('   %-5d %6d %6d %6.0f %5.0f %5.0f %9.0f m   r error %.1f m, z error %.1f m, azimuth error %.0f deg\n', ...
                e, nnz(iP), nnz(iS), L.xyz, err, abs(rL - rT), abs(L.xyz(3) - src(3)), ...
                abs(rad2deg(angle(exp(1i*(atan2(L.xyz(1), L.xyz(2)) - atan2(src(1), src(2)))))))) ;
        else
            o = DASLocation3D.MirrorOdds(L, W{w}.xyz(iP, :), tP, W{w}.xyz(iS, :), tS, Vp, Vs, box, h, nrm, p0);
            fprintf('   %-5d %6d %6d %6.0f %5.0f %5.0f %9.1f m %8.0f %6.0f %6.0f %14s %12.1f m\n', e, nnz(iP), nnz(iS), L.xyz, err, ...
                diff(L.ci, 1, 2), oddsText(o.logOdds), norm(L.xyz - src.*[-1 1 1]));
        end
    end
end
% vertical-well azimuth ambiguity, explicitly: the misfit is identical for any
% rotation of the source about the well
src = ev(1, :);  Wv = W{1};
[aP, aS] = DASLocation3D.Directivity(Wv.xyz, Wv.tan, src);
d = vecnorm(Wv.xyz - src, 2, 2);  iP = aP > 0.05;  iS = aS > 0.025;
tP = d(iP)/Vp;  tS = d(iS)/Vs;
m = zeros(1, 4);
for k = 0:3
    rot = [cosd(90*k) -sind(90*k) 0; sind(90*k) cosd(90*k) 0; 0 0 1];
    s2 = (rot*src')';
    r = [tP - vecnorm(Wv.xyz(iP, :) - s2, 2, 2)/Vp; tS - vecnorm(Wv.xyz(iS, :) - s2, 2, 2)/Vs];
    m(k + 1) = sum(abs(r - median(r)));
end
fprintf('\nVertical fibre, noise-free picks of event 1 rotated by 0/90/180/270 deg about the well: misfit %s s\n', ...
    sprintf('%.1e ', m));

%% Figure
figure('Position', [50 50 1000 500]);
subplot(1, 2, 1);  hold on;
for w = 2:3, plot3(W{w}.xyz(:, 1), W{w}.xyz(:, 2), W{w}.xyz(:, 3), 'LineWidth', 2); end
plot3(ev(:, 1), ev(:, 2), ev(:, 3), 'k*');  set(gca, 'ZDir', 'reverse');  grid on;  view(35, 25);
xlabel('East (m)');  ylabel('North (m)');  zlabel('Depth (m)');  legend('B planar', 'C turning', 'events');
title('Fibre trajectories');
subplot(1, 2, 2);
plot(W{3}.xyz(:, 1), W{3}.xyz(:, 2), 'r', W{2}.xyz(:, 1), W{2}.xyz(:, 2), 'b', ev(:, 1), ev(:, 2), 'k*', -ev(:, 1), ev(:, 2), 'ko');
axis equal;  grid on;  xlabel('East (m)');  ylabel('North (m)');  legend('C', 'B', 'events', 'mirror images');
title('Map view');

function s = oddsText(lo)
% Posterior odds of the mirror image relative to the best location.
if lo < -700, s = '< 1e-300';
else, s = sprintf('%.1e', exp(lo));
end
end
