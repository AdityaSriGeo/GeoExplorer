function d = AVOForward(phi, clay, sw, op)
% AVOFORWARD  Conventional (frequency-independent) AVO forward model.
%   d = AVOForward(phi, clay, sw, op) returns the near/mid/far angle traces
%   stacked into one column (nd*ntheta x 1).
%
%   Same rock-physics model as FAVOForward, but the velocities are taken at
%   the single reference frequency op.f0, so the reflectivity is the same
%   at all frequencies (no velocity dispersion). Aki-Richards PP
%   reflectivity, time-domain convolution with the wavelet. This is the
%   standard model of Bayesian AVO / petrophysical inversion (e.g. Buland &
%   Omre 2003; Grana et al. 2021). If the subsurface is dispersive, this
%   model cannot fit the frequency-dependent part of the data.
%   op comes from SeismicSetup; inputs are column vectors (nm x 1).

[Vp, Vs, Rho] = RockPhysicsModel(phi, clay, sw, op.f0, op.rp);
k2 = (((Vs(1:end-1) + Vs(2:end))/2) ./ ((Vp(1:end-1) + Vp(2:end))/2)).^2;   % nd x 1
th = op.theta;  s2 = sind(th).^2;                                           % 1 x ntheta
R = diff(log(Vp))*(0.5*(1 + tand(th).^2)) - 4*(k2*s2).*diff(log(Vs)) ...
    + (0.5 - 2*k2*s2).*diff(log(Rho));                                       % nd x ntheta
D = op.W*R;
d = D(:);
end
