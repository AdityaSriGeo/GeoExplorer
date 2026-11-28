%% Azimuthal FAVO forward model for fractured (HTI) reservoirs
% Frequency-dependent azimuthal AVO (AVAZ) of a shale over a fractured
% sand, for brine- and gas-filled fractures.
%   Background rock  : RockPhysicsModel (../FAVO_Inversion) at f0, uniform
%                      saturation (the frequency dependence here comes from
%                      the fractures only)
%   Fractures        : FractureWeakness - linear-slip weaknesses, dry values
%                      from Hudson crack theory, high-frequency limit from
%                      isolated fluid-filled cracks, single relaxation to
%                      the relaxed (low-frequency) value
%   HTI medium       : LinearSlipHTI (Schoenberg & Sayers 1995; Bakulin et al. 2000)
%   Reflectivity     : RugerHTI (Rueger 1998)
% The script prints self-checks (isotropic limit, azimuthal symmetry,
% frequency limits) and plots R(theta, azimuth, f) and the azimuthal
% anisotropic gradient versus frequency.
% Base MATLAB only.

clear; close all; clc
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'FAVO_Inversion'));
cfg = DefaultConfig();  rp = cfg.rp;  rp.fluidModel = 'uniform';

% --- layers ---
[VpSh, VsSh, RhoSh] = RockPhysicsModel(0.16, 0.65, 1.0, cfg.f0, rp);          % shale (isotropic)
shale = struct('Vp', VpSh, 'Vs', VsSh, 'Rho', RhoSh, 'epsV', 0, 'deltaV', 0, 'gammaV', 0);
fluids = {'brine', 1.0; 'gas', 0.3};                                            % fracture fluid, Sw of the sand
% --- fractures ---
fr.e = 0.05;  fr.aspect = 1e-3;  fr.fc = 30;                                    % crack density, aspect ratio, relaxation (Hz)
relaxedFraction = 0.9;                                                          % dNlow = this x dN_dry (see FractureWeakness)

theta = 0:2:40;  phi = 0:5:90;  freqs = [5 10 20 30 45 60 90 150];
figure('Name', 'Azimuthal FAVO', 'Color', 'w');
for k = 1:2
    sw = fluids{k, 2};
    [Vp, Vs, Rho] = RockPhysicsModel(0.25, 0.08, sw, cfg.f0, rp);
    bg = struct('Vp', Vp, 'Vs', Vs, 'Rho', Rho);
    fr.Kf = 1/(sw/rp.Kb + (1 - sw)/rp.Kg);                                      % fluid in the fractures (Wood)
    [~, dT, info] = FractureWeakness(1, bg, setfield(fr, 'dNlow', 0)); %#ok<SFLD>
    fr.dNlow = relaxedFraction*info.dNdry;
    dN = FractureWeakness(freqs, bg, fr);
    fprintf('\n%s-filled fractures: dN dry %.3f, low-frequency %.3f, high-frequency %.4f (Kh = %.1f); dT %.3f\n', ...
        fluids{k, 1}, info.dNdry, fr.dNlow, info.dNhigh, info.Kh, dT);

    % self-checks
    bgIso = struct('Vp', Vp, 'Vs', Vs, 'Rho', Rho, 'epsV', 0, 'deltaV', 0, 'gammaV', 0);
    Riso = RugerHTI(shale, bgIso, theta, phi);
    a = (Vp + VpSh)/2;  b = (Vs + VsSh)/2;  k2 = (b/a)^2;
    Rar = 0.5*(1 + tand(theta').^2)*log(Vp/VpSh) - 4*k2*sind(theta').^2*log(Vs/VsSh) + (0.5 - 2*k2*sind(theta').^2)*log(Rho/RhoSh);
    fprintf('  check isotropic limit vs Aki-Richards: max |diff| %.1e (R up to %.3f; first-order agreement expected)\n', ...
        max(abs(Riso(:, 1) - Rar)), max(abs(Rar)));
    Rsym = RugerHTI(shale, LinearSlipHTI(bg, dN(1), dT), theta, [30 -30 150]);
    fprintf('  check azimuthal symmetry R(30) = R(-30) = R(150): max |diff| %.1e\n', max(abs(Rsym(:, 1) - Rsym(:, 2)) + abs(Rsym(:, 1) - Rsym(:, 3))));

    % frequency-dependent azimuthal response at 30 degrees incidence
    R30 = zeros(numel(freqs), numel(phi));  Bani = zeros(numel(freqs), 1);
    for j = 1:numel(freqs)
        med = LinearSlipHTI(bg, dN(j), dT);
        R30(j, :) = RugerHTI(shale, med, 30, phi);
        kk = (2*(Vs + VsSh)/2/((med.Vp + VpSh)/2))^2;
        Bani(j) = 0.5*((med.deltaV - 0) + 2*kk*(med.gammaV - 0));     % cos^2(phi) sin^2(theta) coefficient
    end
    fprintf('  anisotropic gradient B_ani (coefficient of cos^2 phi sin^2 theta): %s at %s Hz\n', ...
        mat2str(Bani', 3), mat2str(freqs));
    fprintf('  azimuthal amplitude variation at 30 deg, |R(0) - R(90)|: %.4f at %g Hz, %.4f at %g Hz\n', ...
        abs(R30(1, 1) - R30(1, end)), freqs(1), abs(R30(end, 1) - R30(end, end)), freqs(end));

    subplot(2, 2, k);
    plot(phi, R30', 'LineWidth', 1.3);  grid on
    xlabel('azimuth from fracture normal (deg)');  ylabel('R_{PP} at 30^\circ');
    title(sprintf('%s-filled fractures', fluids{k, 1}));
    legend(compose('%g Hz', freqs), 'Location', 'eastoutside');
    subplot(2, 2, 2 + k);
    semilogx(freqs, Bani, 'o-', 'LineWidth', 1.5);  grid on
    xlabel('frequency (Hz)');  ylabel('B_{ani}');  title('azimuthal anisotropic gradient');
end
