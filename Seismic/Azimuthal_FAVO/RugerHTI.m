function R = RugerHTI(top, bot, theta, phi)
% RUGERHTI  Linearised PP reflection coefficient at the interface between
% two HTI media (Rueger 1998, Geophysics 63, 935-947).
%   R = RugerHTI(top, bot, theta, phi)
%   top, bot : structs with Vp, Vs (km/s, vertical velocities), Rho (g/cc)
%              and the Thomsen-style anisotropy parameters epsV, deltaV,
%              gammaV of the HTI medium (zero for an isotropic layer)
%   theta    : incidence angles (deg), vector
%   phi      : azimuth from the symmetry axis (the fracture normal), deg
%   R        : reflection coefficients, numel(theta) x numel(phi)
%   R(theta, phi) = 1/2 dZ/Z
%     + 1/2 { dVp/Vp - (2Vs/Vp)^2 dG/G + [d(deltaV) + 2 (2Vs/Vp)^2 d(gammaV)] cos^2 phi } sin^2 theta
%     + 1/2 { dVp/Vp + d(epsV) cos^4 phi + d(deltaV) sin^2 phi cos^2 phi } sin^2 theta tan^2 theta
% Contrasts are lower minus upper; averages use both media.

theta = theta(:);  phi = phi(:)';
Vp = (top.Vp + bot.Vp)/2;  Vs = (top.Vs + bot.Vs)/2;  Rho = (top.Rho + bot.Rho)/2;
Z  = Vp*Rho;  G = Rho*Vs^2;
dZ = bot.Vp*bot.Rho - top.Vp*top.Rho;
dG = bot.Rho*bot.Vs^2 - top.Rho*top.Vs^2;
dVp = bot.Vp - top.Vp;
k = (2*Vs/Vp)^2;
dEps = bot.epsV - top.epsV;  dDel = bot.deltaV - top.deltaV;  dGam = bot.gammaV - top.gammaV;
s2 = sind(theta).^2;  t2 = tand(theta).^2;
c2 = cosd(phi).^2;  sn2 = sind(phi).^2;
R = 0.5*dZ/Z ...
  + 0.5*(dVp/Vp - k*dG/G + (dDel + 2*k*dGam)*c2).*s2 ...
  + 0.5*(dVp/Vp + dEps*c2.^2 + dDel*sn2.*c2).*(s2.*t2);
end
