classdef DASLocation3D
% Microseismic location with a fibre of any trajectory (vertical, deviated,
% horizontal). A vertical fibre resolves only distance and depth; a fibre
% with a horizontal section also resolves direction (Hartog 2017, Section
% 9.5.2). A trajectory that lies in one vertical plane still cannot tell
% which side of that plane the event is on; a lateral that turns can.
%
%   W = DASLocation3D.Trajectory(md, kop, build, aziHeel, turn)
%   [aP, aS] = DASLocation3D.Directivity(xyz, tan, src)
%   L = DASLocation3D.Locate(xP, tP, xS, tS, Vp, Vs, box, h)
%   o = DASLocation3D.MirrorOdds(L, xP, tP, xS, tS, Vp, Vs, box, h, nrm, p0)
% Coordinates: x east, y north, z down (m). Homogeneous medium, straight rays.

methods (Static)

function W = Trajectory(md, kop, build, aziHeel, turn)
% Well path by integrating the unit tangent along measured depth md:
% vertical to the kick-off point kop, inclination increasing at build
% (deg per 30 m) up to 90 deg, azimuth aziHeel (deg from north) while
% building, then changing at turn (deg per 30 m) along the lateral.
md = md(:);  dmd = [0; diff(md)];
inc = min(90, max(0, (md - kop)*build/30));
mdH = kop + 90*30/build;                        % landing point
azi = aziHeel + max(0, md - mdH)*turn/30;
T = [sind(inc).*sind(azi), sind(inc).*cosd(azi), cosd(inc)];
W.md = md;  W.tan = T;
W.xyz = cumsum(T.*dmd, 1);
end

function [aP, aS] = Directivity(xyz, tan, src)
% Relative axial-strain amplitude on each channel for P (cos^2 of the angle
% between ray and fibre) and SV (polarisation in the vertical plane of the
% ray) from a source at src.
r = src(:)' - xyz;  r = r./vecnorm(r, 2, 2);
c = sum(r.*tan, 2);
zh = [0 0 1];
p = zh - (r*zh').*r;  np = vecnorm(p, 2, 2);  p(np > 0, :) = p(np > 0, :)./np(np > 0);
aP = c.^2;  aS = abs(c.*sum(p.*tan, 2));
end

function L = Locate(xP, tP, xS, tS, Vp, Vs, box, h)
% Grid search: L1 misfit of P and S picks with the origin time eliminated
% (median residual). box = [x1 x2; y1 y2; z1 z2], coarse spacing h, then
% 5 m spacing within +-2h and 1 m spacing within +-15 m of the best node.
% Returns L.xyz, L.t0, L.misfit (sum of
% |residuals|), L.b (mean |residual|, scale of the Laplace likelihood),
% L.ci (90% marginal intervals from the fine grid), L.n (number of picks).
[x0, m0] = DASLocation3D.Search(xP, tP, xS, tS, Vp, Vs, box, h);
x1 = DASLocation3D.Search(xP, tP, xS, tS, Vp, Vs, [x0(:) - 2*h, x0(:) + 2*h], 5);
[L.xyz, L.misfit, L.t0, post, ax] = DASLocation3D.Search(xP, tP, xS, tS, Vp, Vs, [x1(:) - 15, x1(:) + 15], 1);
L.n = numel(tP) + numel(tS);  L.b = L.misfit/L.n;
L.ci = zeros(3, 2);
for d = 1:3
    m = squeeze(sum(post, setdiff(1:3, d)));
    c = cumsum(m(:))/sum(m);
    L.ci(d, :) = [ax{d}(find(c >= 0.05, 1)), ax{d}(find(c >= 0.95, 1))];
end
L.coarseMisfit = m0;
end

function o = MirrorOdds(L, xP, tP, xS, tS, Vp, Vs, box, h, nrm, p0)
% Best solution on the other side of the plane through p0 with normal nrm,
% and its posterior odds against the best solution: exp(-(m2 - m1)/b).
[x2, ~] = DASLocation3D.Search(xP, tP, xS, tS, Vp, Vs, box, h, @(X) (X - p0(:)')*nrm(:) ...
    .*((L.xyz(:)' - p0(:)')*nrm(:)) < 0);
side = @(X) (X - p0(:)')*nrm(:).*((L.xyz(:)' - p0(:)')*nrm(:)) < 0;
x3 = DASLocation3D.Search(xP, tP, xS, tS, Vp, Vs, [x2(:) - 2*h, x2(:) + 2*h], 5, side);
[o.xyz, o.misfit] = DASLocation3D.Search(xP, tP, xS, tS, Vp, Vs, [x3(:) - 15, x3(:) + 15], 1, side);
o.logOdds = -(o.misfit - L.misfit)/L.b;
end

function [best, mBest, t0, post, ax] = Search(xP, tP, xS, tS, Vp, Vs, box, h, keep)
% Exhaustive search over a box; keep(X) optionally restricts the nodes.
ax = {box(1, 1):h:box(1, 2), box(2, 1):h:box(2, 2), box(3, 1):h:box(3, 2)};
[X, Y, Z] = ndgrid(ax{:});  G = [X(:), Y(:), Z(:)];
ok = true(size(G, 1), 1);
if nargin > 8, ok = keep(G); end
m = inf(size(G, 1), 1);  t0v = zeros(size(G, 1), 1);
obs = [tP(:); tS(:)];
idx = find(ok);
for b = 1:20000:numel(idx)
    ii = idx(b:min(b + 19999, numel(idx)));
    pred = [DASLocation3D.Dist(G(ii, :), xP)/Vp, DASLocation3D.Dist(G(ii, :), xS)/Vs];   % nodes x picks
    res = obs' - pred;
    t0b = median(res, 2);
    m(ii) = sum(abs(res - t0b), 2);  t0v(ii) = t0b;
end
[mBest, ib] = min(m);  best = G(ib, :);  t0 = t0v(ib);
if nargout > 3
    b = mBest/numel(obs);
    post = reshape(exp(-(m - mBest)/b), size(X));
end
end

function D = Dist(A, B)
% Euclidean distances between the rows of A and the rows of B.
D = sqrt((A(:, 1) - B(:, 1)').^2 + (A(:, 2) - B(:, 2)').^2 + (A(:, 3) - B(:, 3)').^2);
end

end
end
