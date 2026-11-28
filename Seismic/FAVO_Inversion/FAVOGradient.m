function [gx, d, misfit] = FAVOGradient(x, dObs, varErr, op, bnd)
% FAVOGRADIENT  Gradient of the FAVO data misfit by the adjoint method.
%   [gx, d, misfit] = FAVOGradient(x, dObs, varErr, op, bnd)
%   x      : logit model vector [phi; clay; sw] (3nm x 1)
%   misfit : 0.5 * sum((dObs - d).^2 ./ varErr), d = FAVOForward(x)
%   gx     : d(misfit)/dx (3nm x 1)
%
% Reverse-mode differentiation of FAVOForward: data residual -> spectra ->
% frequency-dependent reflectivity -> Vp(f), Vs, Rho -> phi, clay, Sw ->
% logit. RockPhysicsModel acts sample by sample, so its derivatives come
% from three extra vectorised evaluations (one per property).
% The cost is about three forward runs, independent of the number of unknowns.

[phi, clay, sw] = InvUtils.Unpack(x, bnd);
nm = numel(phi);  nd = nm - 1;  nf = numel(op.fpos);  N = op.nfft;
th = op.theta;  nth = numel(th);

% ---- forward pass (same algebra as FAVOForward) ----
[VpF, Vs, Rho] = RockPhysicsModel(phi, clay, sw, op.fpos, op.rp);
dlnVp = diff(log(VpF));  dlnVs = diff(log(Vs));  dlnRho = diff(log(Rho));
aVp = (VpF(1:end-1, :) + VpF(2:end, :))/2;  aVs = (Vs(1:end-1) + Vs(2:end))/2;
k2 = (aVs.^2)./(aVp.^2);
c = [1; 2*ones(nf - 1, 1)]/N;                 % weights of the positive bins in the real IFFT
d = zeros(nd, nth);
for it = 1:nth
    s2 = sind(th(it))^2;  a = 0.5*(1 + tand(th(it))^2);
    R = a*dlnVp - 4*s2*k2.*dlnVs + (0.5 - 2*s2*k2).*dlnRho;
    Spos = op.Wpos .* sum(op.E .* R, 1).';
    d(:, it) = real(conj(op.E)*(c.*Spos));
end
d = d(:);
res = dObs - d;
misfit = 0.5*sum(res.^2./varErr);
gd = reshape(-res./varErr, nd, nth);          % d(misfit)/d(data)

% ---- reverse pass ----
gdlnVp = zeros(nd, nf);  gdlnVs = zeros(nd, 1);  gdlnRho = zeros(nd, 1);  gk2 = zeros(nd, nf);
for it = 1:nth
    s2 = sind(th(it))^2;  a = 0.5*(1 + tand(th(it))^2);
    A  = c .* (op.E'*gd(:, it));               % adjoint of the real IFFT
    gR = real(op.E .* (op.Wpos .* A).');       % d(misfit)/dR, nd x nf
    gdlnVp  = gdlnVp  + a*gR;
    gdlnVs  = gdlnVs  + sum(-4*s2*k2.*gR, 2);
    gdlnRho = gdlnRho + sum((0.5 - 2*s2*k2).*gR, 2);
    gk2     = gk2 + gR.*(-4*s2*dlnVs - 2*s2*dlnRho);
end
% k2 = aVs^2 / aVp^2
gaVs = sum(gk2.*(2*aVs./aVp.^2), 2);
gaVp = gk2.*(-2*aVs.^2./aVp.^3);
% averages and differences -> per-sample quantities
gVpF = zeros(nm, nf);  gVs = zeros(nm, 1);  glnVpF = zeros(nm, nf);  glnVs = zeros(nm, 1);  glnRho = zeros(nm, 1);
gVpF(1:end-1, :) = gVpF(1:end-1, :) + gaVp/2;  gVpF(2:end, :) = gVpF(2:end, :) + gaVp/2;
gVs(1:end-1) = gVs(1:end-1) + gaVs/2;          gVs(2:end) = gVs(2:end) + gaVs/2;
glnVpF(2:end, :) = glnVpF(2:end, :) + gdlnVp;  glnVpF(1:end-1, :) = glnVpF(1:end-1, :) - gdlnVp;
glnVs(2:end) = glnVs(2:end) + gdlnVs;          glnVs(1:end-1) = glnVs(1:end-1) - gdlnVs;
glnRho(2:end) = glnRho(2:end) + gdlnRho;       glnRho(1:end-1) = glnRho(1:end-1) - gdlnRho;
gVpF = gVpF + glnVpF./VpF;  gVs = gVs + glnVs./Vs;  gRho = glnRho./Rho;

% ---- rock physics: sample-wise derivatives (one-sided differences) ----
props = {phi, clay, sw};  gp = cell(1, 3);
for k = 1:3
    h = 1e-6;  pp = props;  pp{k} = pp{k} + h;
    [V2, S2, R2] = RockPhysicsModel(pp{1}, pp{2}, pp{3}, op.fpos, op.rp);
    gp{k} = sum(gVpF.*(V2 - VpF)/h, 2) + gVs.*(S2 - Vs)/h + gRho.*(R2 - Rho)/h;
end

% ---- logit chain rule ----
dv = @(v, b) (v - b(1)).*(b(2) - v)/(b(2) - b(1));
gx = [gp{1}.*dv(phi, bnd(1, :)); gp{2}.*dv(clay, bnd(2, :)); gp{3}.*dv(sw, bnd(3, :))];
end
