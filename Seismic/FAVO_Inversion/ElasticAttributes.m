function [Vp, Vs, Rho, Dp] = ElasticAttributes(phi, clay, sw, f0, rp)
% ELASTICATTRIBUTES  Elastic properties and FAVO dispersion implied by
% petrophysical properties through RockPhysicsModel.
%   [Vp, Vs, Rho, Dp] = ElasticAttributes(phi, clay, sw, f0, rp)
%   phi, clay, sw : n x nCol (e.g. an ensemble or a set of MCMC samples)
%   Vp            : P-wave velocity at f0 (km/s)
%   Vs, Rho       : S-wave velocity (km/s), density (g/cc)
%   Dp            : dispersion d(ln Vp)/df at f0, in 1e-3 / Hz. Its
%                   interface contrast diff(Dp) is the FAVO gradient Ia of
%                   Wilson et al. (2009); Ib = 0 because Vs has no dispersion.
[n, nc] = size(phi);
Vp = zeros(n, nc);  Vs = Vp;  Rho = Vp;  Dp = Vp;
for c = 1:nc
    [V, Vs(:, c), Rho(:, c)] = RockPhysicsModel(phi(:, c), clay(:, c), sw(:, c), [f0 - 0.5, f0, f0 + 0.5], rp);
    Vp(:, c) = V(:, 2);
    Dp(:, c) = (log(V(:, 3)) - log(V(:, 1)))*1e3;
end
end
