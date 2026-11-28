function med = LinearSlipHTI(bg, dN, dT)
% LINEARSLIPHTI  HTI medium from an isotropic background plus one set of
% vertical fractures with weaknesses dN, dT (Schoenberg & Sayers 1995).
% Vertical velocities and the Thomsen-style parameters used by Rueger's
% equation (Bakulin, Grechka & Tsvankin 2000, Geophysics 65, 1788-1802):
%   epsV = -2 g (1 - g) dN,  deltaV = -2 g [(1 - 2g) dN + dT],  gammaV = -dT/2
%   Vertical P-wave modulus C33 = M (1 - (1 - 2g)^2 dN), M = lambda + 2mu, so the
%   vertical P velocity is Vp_b sqrt(1 - (1 - 2g)^2 dN); Vs (vertical,
%   polarised in the fracture plane) is unchanged.
g = bg.Vs^2/bg.Vp^2;
med.Vp  = bg.Vp*sqrt(1 - (1 - 2*g)^2*dN);
med.Vs  = bg.Vs;
med.Rho = bg.Rho;
med.epsV   = -2*g*(1 - g)*dN;
med.deltaV = -2*g*((1 - 2*g)*dN + dT);
med.gammaV = -dT/2;
end
