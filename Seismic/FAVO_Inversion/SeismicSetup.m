function op = SeismicSetup(dt, nd, cfg)
% SEISMICSETUP  Wavelet and operators shared by AVOForward, FAVOForward and
% SpectralDecomposition.
%   op = SeismicSetup(dt, nd, cfg)
%   dt : time sampling (s); nd : number of seismic samples (interfaces)
%   cfg: settings from DefaultConfig (theta, waveletFreq, ntw, f0, fBands,
%        sigmaF, rp)

wavelet = Ricker(cfg.waveletFreq, dt, cfg.ntw);
nfft = 2^nextpow2(2*(nd + numel(wavelet)));
f = (0:nfft-1)'/(nfft*dt);
f(f > 1/(2*dt)) = f(f > 1/(2*dt)) - 1/dt;          % signed frequency axis
Wf = fft(CentredWavelet(wavelet, nfft));            % zero-phase wavelet spectrum

% time-domain convolution matrix (AVO)
lag = mod((1:nd)' - (1:nd), nfft) + 1;
w0 = real(ifft(Wf));
op.W = w0(lag);                                     % nd x nd

% positive frequencies carrying wavelet energy (FAVO)
nf = find(abs(Wf(1:nfft/2)) > 1e-4*max(abs(Wf)), 1, 'last');
op.fpos = f(1:nf)';                                 % 1 x nf
op.Wpos = Wf(1:nf);                                 % nf x 1
op.E    = exp(-1i*2*pi*((0:nd-1)'*dt)*op.fpos);     % nd x nf

% Gaussian bands for spectral decomposition
op.fBands = cfg.fBands;
op.G = exp(-(abs(f) - cfg.fBands).^2/(2*cfg.sigmaF^2));   % nfft x nBands

op.wavelet = wavelet;  op.nfft = nfft;  op.nd = nd;  op.dt = dt;
op.nBands = numel(cfg.fBands);  op.theta = cfg.theta(:)';
op.rp = cfg.rp;  op.f0 = cfg.f0;
end

function w = Ricker(fdom, dt, ntw)
% zero-phase Ricker wavelet, peak (value 1) at sample round(ntw/2) + 1
t = dt*((0:ntw-1)' - round(ntw/2));
a = (pi*fdom*t).^2;
w = (1 - 2*a).*exp(-a);
end

function wc = CentredWavelet(w, nfft)
% wavelet with its peak at sample 1 (zero lag), negative lags wrapped
[~, ic] = max(w);
wc = zeros(nfft, 1);  wc(1:numel(w)) = w(:);
wc = circshift(wc, -(ic - 1));
end
