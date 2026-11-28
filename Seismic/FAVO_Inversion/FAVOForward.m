function d = FAVOForward(phi, clay, sw, op)
% FAVOFORWARD  Frequency-dependent AVO (FAVO) forward model.
%   d = FAVOForward(phi, clay, sw, op) returns the near/mid/far angle traces
%   stacked into one column (nd*ntheta x 1).
%
%   The rock-physics model gives Vp(f) at every frequency of the wavelet
%   band. The Aki-Richards PP reflectivity R(t, theta, f) is evaluated at
%   each frequency with these velocities, multiplied by the wavelet
%   spectrum and transformed back to time:
%       s(t, theta) = IFFT[ W(f) * sum_t' R(t', theta, f) exp(-i 2 pi f t') ]
%   This is the exact frequency-dependent convolutional model; the
%   first-order FAVO expansion R(f) = R0 + (f - f0) R1 (Wilson et al. 2009)
%   is its linearisation. Primaries only; no attenuation (Q) amplitude
%   decay, no multiples, no NMO stretch.
%   op comes from SeismicSetup; inputs are column vectors (nm x 1).

[VpF, Vs, Rho] = RockPhysicsModel(phi, clay, sw, op.fpos, op.rp);   % nm x nf
dlnVp  = diff(log(VpF));                                            % nd x nf
dlnVs  = diff(log(Vs));
dlnRho = diff(log(Rho));
k2 = (((Vs(1:end-1) + Vs(2:end))/2).^2) ./ (((VpF(1:end-1, :) + VpF(2:end, :))/2).^2);
nf = numel(op.fpos);  nd = op.nd;
Seis = zeros(nd, numel(op.theta));
for it = 1:numel(op.theta)
    th = op.theta(it);  s2 = sind(th)^2;
    R = 0.5*(1 + tand(th)^2)*dlnVp - 4*s2*k2.*dlnVs + (0.5 - 2*s2*k2).*dlnRho;   % nd x nf
    Spos = op.Wpos .* sum(op.E .* R, 1).';
    Sfull = zeros(op.nfft, 1);
    Sfull(1:nf) = Spos;
    Sfull(op.nfft - (1:nf-1) + 1) = conj(Spos(2:nf));
    s = real(ifft(Sfull));
    Seis(:, it) = s(1:nd);
end
d = Seis(:);
end
