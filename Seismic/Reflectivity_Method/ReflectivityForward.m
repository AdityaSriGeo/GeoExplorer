function [Seis, Rpp] = ReflectivityForward(phi, clay, sw, op, opts)
% REFLECTIVITYFORWARD  Plane-wave reflectivity (propagator-matrix) modelling
% of a 1-D stack of viscoelastic layers with frequency-dependent rock physics.
%   [Seis, Rpp] = ReflectivityForward(phi, clay, sw, op, opts)
%   phi, clay, sw : petrophysics per time sample (nm x 1); each sample is a
%                   layer whose two-way vertical time (at f0) is dt
%   op            : from SeismicSetup (wavelet spectrum, frequencies, angles)
%   opts.attenuation   : true  - complex velocities (dispersion + attenuation)
%                        false - real phase velocities (dispersion only)
%   opts.nmo           : true  - map plane-wave intercept times to vertical
%                        times (as after NMO), so traces line up with the
%                        convolutional model; false - raw intercept times
%   Seis : angle traces (nd x ntheta), same sampling as FAVOForward
%   Rpp  : plane-wave PP reflection response of the stack (nf x ntheta)
%
% Method (Haskell 1953; Kennett 1983; Aki & Richards 2002, ch. 7 and 9):
% for horizontal slowness p, each layer has a motion-stress eigenvector
% matrix E (columns: down-going P, down-going S, up-going P, up-going S)
% and phase matrix Lambda(z) = diag(e^{-i w xi z}, e^{-i w eta z},
% e^{+i w xi z}, e^{+i w eta z}) (e^{+i w t} convention). The
% displacement-stress vector is continuous across interfaces, so
%   E_bottom^-1 * prod_l [E_l Lambda_l(h_l) E_l^-1] * E_top * [1; 0; Rpp; Rps] = [Tp; Ts; 0; 0]
% which is solved for Rpp and Rps. This includes exact P-SV reflection and
% transmission at every interface, mode conversions, all internal multiples
% and, with complex velocities, attenuation along the path. Waves are
% pre-critical here, so the propagator is numerically stable.
% The top half-space is sample 1 and the bottom half-space sample nm. There
% is no free surface. The source is a plane P wave incident from above with
% the angle op.theta in the top half-space.

if nargin < 5, opts = struct(); end
if ~isfield(opts, 'attenuation'), opts.attenuation = true; end
if ~isfield(opts, 'nmo'), opts.nmo = true; end
nm = numel(phi);  nd = nm - 1;  nf = numel(op.fpos);  dt = op.dt;
f = op.fpos;  w = 2*pi*f;  w(1) = 2*pi*1e-3;                 % avoid w = 0 exactly

[VpF, Vs, Rho, VpC] = RockPhysicsModel(phi, clay, sw, f, op.rp);
[Vp0, ~, ~] = RockPhysicsModel(phi, clay, sw, op.f0, op.rp);
if opts.attenuation, Va = VpC; else, Va = VpF; end           % nm x nf
h = Vp0*dt/2;                                                 % layer thickness (km): two-way time dt at f0

Rpp = zeros(nf, numel(op.theta));
Seis = zeros(nd, numel(op.theta));
for it = 1:numel(op.theta)
    p = sind(op.theta(it))/Vp0(1);                            % horizontal slowness (s/km)
    for k = 1:nf
        a = Va(:, k);  b = Vs;
        xi  = VertSlowness(a, p);  eta = VertSlowness(b, p);
        Etop = EMat(a(1), b(1), Rho(1), p, xi(1), eta(1));
        Ebot = EMat(a(nm), b(nm), Rho(nm), p, xi(nm), eta(nm));
        Prop = eye(4);
        for l = 2:nm-1                                        % layers between the half-spaces
            El = EMat(a(l), b(l), Rho(l), p, xi(l), eta(l));
            L = diag([exp(-1i*w(k)*xi(l)*h(l)), exp(-1i*w(k)*eta(l)*h(l)), ...
                      exp( 1i*w(k)*xi(l)*h(l)), exp( 1i*w(k)*eta(l)*h(l))]);
            Prop = (El*L/El)*Prop;
        end
        M = Ebot\(Prop*Etop);
        r = -M(3:4, 3:4)\M(3:4, 1);
        Rpp(k, it) = r(1);
    end
    % trace: wavelet spectrum x reflection response, inverse FFT
    Sfull = zeros(op.nfft, 1);
    Spos = op.Wpos.*Rpp(:, it);
    Sfull(1:nf) = Spos;  Sfull(op.nfft - (1:nf-1) + 1) = conj(Spos(2:nf));
    s = real(ifft(Sfull));
    if opts.nmo
        % plane-wave NMO: interface i appears at intercept time tau_i = sum 2 Re(xi) h
        % (at f0); map it to the vertical time (i - 1) dt of the convolutional model
        xi0 = real(VertSlowness(Vp0, p));
        tau = [0; cumsum(2*xi0(2:nm-1).*h(2:nm-1))];          % interfaces 1..nd
        tAxis = (0:op.nfft-1)'*dt;
        Seis(:, it) = interp1(tAxis, s, tau, 'linear', 0);
    else
        Seis(:, it) = s(1:nd);
    end
end
end

function q = VertSlowness(v, p)
% vertical slowness sqrt(1/v^2 - p^2), branch with Re >= 0 and Im <= 0
% (down-going waves decay with depth in the e^{+i w t} convention)
q = sqrt(1./v.^2 - p^2);
flip = imag(q) > 0;  q(flip) = -q(flip);
q(real(q) < 0 & imag(q) == 0) = -q(real(q) < 0 & imag(q) == 0);
end

function E = EMat(a, b, rho, p, xi, eta)
% motion-stress eigenvectors (Aki & Richards eq. 7.55, stresses divided by
% the common factor +-i*w); rows: ux, uz, tau_zx, tau_zz
c = 1 - 2*b^2*p^2;
E = [ a*p,              b*eta,           a*p,               b*eta;
      a*xi,            -b*p,            -a*xi,              b*p;
      2*rho*a*b^2*p*xi, rho*b*c,        -2*rho*a*b^2*p*xi, -rho*b*c;
      rho*a*c,         -2*rho*b^3*p*eta, rho*a*c,          -2*rho*b^3*p*eta];
end
