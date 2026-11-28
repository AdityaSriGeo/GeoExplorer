classdef InvUtils
% INVUTILS  Helper functions shared by the inversion scripts (static).
%   Logit transforms of bounded properties, prior covariance helpers,
%   Gauss-Newton MAP and finite-difference Jacobian.

methods (Static)
    function [phi, clay, sw] = Unpack(x, bnd)
        % logit model vector(s) [phi; clay; sw] (3nm x n) -> physical values
        nm = size(x, 1)/3;
        phi  = InvUtils.FromLogit(x(1:nm, :), bnd(1, :));
        clay = InvUtils.FromLogit(x(nm+1:2*nm, :), bnd(2, :));
        sw   = InvUtils.FromLogit(x(2*nm+1:3*nm, :), bnd(3, :));
    end

    function v = FromLogit(x, b)
        v = b(1) + (b(2) - b(1))./(1 + exp(-x));
    end

    function x = ToLogit(v, b)
        v = InvUtils.Clip(v, b);
        x = log((v - b(1))./(b(2) - v));
    end

    function s = LogitSlope(v, b)
        % d(logit)/dv at v
        v = InvUtils.Clip(v, b);
        s = (b(2) - b(1))./((v - b(1)).*(b(2) - v));
    end

    function v = Clip(v, b)
        e = 1e-3*(b(2) - b(1));
        v = min(max(v, b(1) + e), b(2) - e);
    end

    function L = SqrtFactor(C)
        % symmetric square-root factor C = L*L' (robust to near-singular C)
        C = (C + C')/2;
        [V, E] = eig(C);
        L = V*diag(sqrt(max(diag(E), 0)));
    end

    function T = GaussCorr(n, len)
        % Gaussian time-correlation matrix, correlation length in samples
        [i, j] = meshgrid(1:n);
        T = exp(-((i - j)/len).^2);
    end

    function [xMap, Cpost, z, H] = GaussNewtonMAP(mprior, Lm, dObs, varErr, fwd, nIter)
        % Gauss-Newton MAP with step halving in whitened coordinates
        % x = mprior + Lm*z, z ~ N(0, I). Also returns the Laplace
        % covariance Cpost, z at the MAP and the Gauss-Newton Hessian H.
        obj = @(z, d) 0.5*sum((dObs - d).^2./varErr) + 0.5*(z'*z);
        z = zeros(size(Lm, 2), 1);
        d = fwd(mprior);
        for it = 1:nIter
            x  = mprior + Lm*z;
            Gz = InvUtils.FDJacobian(fwd, x, d)*Lm;
            H  = Gz'*(Gz./varErr) + eye(numel(z));
            step = H \ (Gz'*((dObs - d)./varErr) - z);
            t = 1;  J0 = obj(z, d);
            for ls = 1:12
                zt = z + t*step;  dt = fwd(mprior + Lm*zt);
                if obj(zt, dt) < J0, z = zt;  d = dt;  break; end
                t = t/2;
            end
        end
        xMap  = mprior + Lm*z;
        Cpost = Lm*(H \ Lm');
    end

    function J = FDJacobian(fwd, x, d0)
        % forward finite-difference Jacobian
        J = zeros(numel(d0), numel(x));
        h = 1e-5;
        for j = 1:numel(x)
            xj = x;  xj(j) = xj(j) + h;
            J(:, j) = (fwd(xj) - d0)/h;
        end
    end

    function c = Corr(x, y)
        R = corrcoef(x, y);  c = R(1, 2);
    end

    function [z, acc, U, g] = HMCStep(z, U, g, UG, Lmass, Minv, epsilon, nLeap)
        % One Hamiltonian Monte Carlo transition (leapfrog integrator).
        % z, U, g : current position, potential energy U = -log posterior,
        %           and its gradient
        % UG      : handle, [U, g] = UG(z)
        % Lmass   : Cholesky factor of the mass matrix M (M = Lmass*Lmass')
        % Minv    : inverse mass matrix
        % epsilon, nLeap : step size and number of leapfrog steps
        p  = Lmass*randn(numel(z), 1);                     % p ~ N(0, M)
        H0 = U + 0.5*(p'*(Minv*p));
        zn = z;  pn = p - 0.5*epsilon*g;
        for l = 1:nLeap
            zn = zn + epsilon*(Minv*pn);
            [Un, gn] = UG(zn);
            if l < nLeap, pn = pn - epsilon*gn; end
        end
        pn = pn - 0.5*epsilon*gn;
        H1 = Un + 0.5*(pn'*(Minv*pn));
        acc = isfinite(H1) && log(rand) < H0 - H1;
        if acc, z = zn;  U = Un;  g = gn; end
    end

    function ess = EffectiveSampleSize(X)
        % effective sample size of each row of X (Geyer initial positive sequence)
        [np, n] = size(X);
        ess = zeros(np, 1);
        Xc = X - mean(X, 2);
        nf = 2^nextpow2(2*n);
        F = fft(Xc, nf, 2);
        ac = real(ifft(F.*conj(F), [], 2));
        ac = ac(:, 1:n)./max(ac(:, 1), eps);
        for i = 1:np
            s = 0;
            for k = 1:2:n-1                                % pairs (lag 0 + 1), (lag 2 + 3), ...
                pairSum = ac(i, k) + ac(i, k+1);
                if pairSum < 0, break; end
                s = s + pairSum;
            end
            ess(i) = n/max(1, -1 + 2*s);
        end
    end
end
end
