function [dN, dT, info] = FractureWeakness(f, bg, fr)
% FRACTUREWEAKNESS  Frequency-dependent normal and tangential fracture
% weaknesses of fluid-filled aligned fractures (linear-slip theory).
%   [dN, dT] = FractureWeakness(f, bg, fr)
%   f  : frequencies (Hz)
%   bg : background (unfractured) rock: Vp, Vs (km/s), Rho (g/cc)
%   fr : fractures: e (crack density), aspect (aspect ratio), Kf (fluid
%        bulk modulus, GPa), dNlow (relaxed normal weakness, see below),
%        fc (relaxation frequency, Hz)
%
%   Dry penny-shaped cracks (Hudson 1980; Bakulin et al. 2000):
%     dN_dry = 4e / (3 g (1 - g)),  dT = 16e / (3 (3 - 2g)),  g = Vs^2/Vp^2
%   High-frequency limit (fluid trapped in isolated cracks; Hudson 1981):
%     dN_high = dN_dry / (1 + Kh),  Kh = Kf / (pi aspect mu) * (lambda + 2mu)/(lambda + mu)
%   Low-frequency limit dNlow: fluid can flow between fractures and the pore
%     space, so the fracture is more compliant. It is given by the user
%     (between dN_high and dN_dry; Gassmann-consistent anisotropic theory,
%     e.g. Gurevich 2003, gives its exact value for a given porosity).
%   Transition: a single relaxation (the structure of the squirt-flow model of
%     Chapman 2003 for fluid exchange between fractures and pores), using the
%     real part (phase-velocity convention, as in FAVOForward):
%       dN(f) = dN_high + (dNlow - dN_high) / (1 + (f/fc)^2)
%     This relaxation function is phenomenological, NOT Chapman's full
%     formula. dT does not depend on the fluid.
mu  = bg.Rho*bg.Vs^2;  lam = bg.Rho*bg.Vp^2 - 2*mu;  g = bg.Vs^2/bg.Vp^2;
dNdry = 4*fr.e/(3*g*(1 - g));
dT    = 16*fr.e/(3*(3 - 2*g));
Kh    = fr.Kf/(pi*fr.aspect*mu)*(lam + 2*mu)/(lam + mu);
dNhigh = dNdry/(1 + Kh);
dN = dNhigh + (fr.dNlow - dNhigh)./(1 + (f(:)/fr.fc).^2);
info = struct('dNdry', dNdry, 'dNhigh', dNhigh, 'Kh', Kh, 'g', g);
end
