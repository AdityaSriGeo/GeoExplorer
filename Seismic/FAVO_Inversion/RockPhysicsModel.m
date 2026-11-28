function [VpF, Vs, Rho, VpC] = RockPhysicsModel(phi, clay, sw, f, rp)
% ROCKPHYSICSMODEL  Frequency-dependent rock-physics model.
%   [VpF, Vs, Rho] = RockPhysicsModel(phi, clay, sw, f, rp)
%   phi, clay, sw : porosity, clay volume, water saturation (n x 1)
%   f             : frequencies (Hz), vector of length nf
%   rp            : rock-physics parameters (see DefaultConfig)
%   VpF           : P-wave phase velocity (n x nf, km/s)
%   Vs, Rho       : S-wave velocity (km/s), density (g/cc), n x 1
%   VpC           : complex P-wave velocity sqrt(M/Rho) (n x nf); its
%                   imaginary part carries the attenuation (e^{+i omega t}
%                   convention, Im(M) >= 0)
%
% Model:
%   Mineral   quartz-clay mix, Voigt-Reuss-Hill average of the moduli.
%   Dry rock  Hertz-Mindlin contact theory at critical porosity, then
%             rp.dryModel = 'soft'  : soft-sand model, modified lower
%                                     Hashin-Shtrikman bound (Dvorkin & Nur 1996)
%                         = 'stiff' : stiff-sand model, modified upper
%                                     Hashin-Shtrikman bound (Gal et al. 1998)
%   Fluid     Gassmann (1951) fluid substitution with brine and gas.
%             rp.fluidModel = 'uniform' : uniform saturation, Gassmann with
%                                         the Wood fluid mix (Gassmann-Wood);
%                                         no velocity dispersion.
%                           = 'patchy'  : patchy saturation, the mesoscopic-
%                                         flow mechanism of White (1975) and
%                                         Dutta & Ode (1979). The bulk modulus
%                                         moves from its exact low-frequency
%                                         limit (Gassmann-Wood) to its exact
%                                         high-frequency limit (Gassmann-Hill)
%                                         through one Zener (standard linear
%                                         solid) relaxation at rp.fc. This is
%                                         not the full White / Dutta-Ode
%                                         formula: patch size, permeability
%                                         and viscosity enter only through fc.
%   The shear modulus does not depend on the fluid, so Vs has no
%   dispersion. VpF is the phase velocity of the complex P-wave modulus.
%   Units: moduli in GPa, density in g/cc, velocity in km/s.

phi = phi(:);  clay = clay(:);  sw = sw(:);  f = f(:)';

% mineral: Voigt-Reuss-Hill quartz-clay mix
Kmin = 0.5*(((1-clay)*rp.Kq + clay*rp.Kc) + 1./((1-clay)/rp.Kq + clay/rp.Kc));
Gmin = 0.5*(((1-clay)*rp.Gq + clay*rp.Gc) + 1./((1-clay)/rp.Gq + clay/rp.Gc));
Rhomin = (1-clay)*rp.Rhoq + clay*rp.Rhoc;

% dry rock
[Kdry, Gdry] = DryRock(phi, Kmin, Gmin, rp);

% fluid substitution
Kwood = 1./(sw/rp.Kb + (1-sw)/rp.Kg);                      % Wood (Reuss) fluid mix
Kgw   = Gassmann(Kdry, Kmin, Kwood, phi);                    % uniform / low-frequency limit
Rho   = (1-phi).*Rhomin + phi.*(sw*rp.Rhob + (1-sw)*rp.Rhog);
switch lower(rp.fluidModel)
    case 'uniform'
        K = repmat(Kgw, 1, numel(f));
    case 'patchy'
        % high-frequency limit: Gassmann-Hill (Hill average of the P-wave
        % moduli of fully brine- and fully gas-saturated patches)
        Kbs = Gassmann(Kdry, Kmin, rp.Kb, phi);
        Kgs = Gassmann(Kdry, Kmin, rp.Kg, phi);
        Mgh = 1./(sw./(Kbs + 4/3*Gdry) + (1-sw)./(Kgs + 4/3*Gdry));
        Kgh = Mgh - 4/3*Gdry;
        % Zener relaxation between the two limits, tau = 1/(2*pi*fc)
        iwt = 1i*f/rp.fc;
        K = Kgw + (Kgh - Kgw).*(iwt./(1 + iwt));
    otherwise
        error('rp.fluidModel must be ''patchy'' or ''uniform''.');
end
M   = K + 4/3*Gdry;                                          % complex P-wave modulus
VpF = 1./real(sqrt(Rho./M));                                 % phase velocity
Vs  = sqrt(Gdry./Rho);
VpC = sqrt(M./Rho);                                          % complex velocity
end

function [Kdry, Gdry] = DryRock(phi, Kmin, Gmin, rp)
% Hertz-Mindlin at critical porosity + soft- or stiff-sand bound
nu = (3*Kmin - 2*Gmin)./(2*(3*Kmin + Gmin));
n = rp.coord;  pc = rp.phic;  P = rp.P;
Khm = (n^2*(1-pc)^2*Gmin.^2*P./(18*pi^2*(1-nu).^2)).^(1/3);
Ghm = (5 - 4*nu)./(5*(2 - nu)).*(3*n^2*(1-pc)^2*Gmin.^2*P./(2*pi^2*(1-nu).^2)).^(1/3);
x = phi/pc;
switch lower(rp.dryModel)
    case 'soft'
        Kdry = 1./(x./(Khm + 4/3*Ghm) + (1-x)./(Kmin + 4/3*Ghm)) - 4/3*Ghm;
        z = Ghm/6.*(9*Khm + 8*Ghm)./(Khm + 2*Ghm);
    case 'stiff'
        Kdry = 1./(x./(Khm + 4/3*Gmin) + (1-x)./(Kmin + 4/3*Gmin)) - 4/3*Gmin;
        z = Gmin/6.*(9*Kmin + 8*Gmin)./(Kmin + 2*Gmin);
    otherwise
        error('rp.dryModel must be ''soft'' or ''stiff''.');
end
Gdry = 1./(x./(Ghm + z) + (1-x)./(Gmin + z)) - z;
end

function Ksat = Gassmann(Kdry, Kmin, Kfl, phi)
% Gassmann (1951) saturated bulk modulus
Ksat = Kdry + (1 - Kdry./Kmin).^2 ./ (phi./Kfl + (1-phi)./Kmin - Kdry./Kmin.^2);
end
