function dComp = SpectralDecomposition(Seis, op)
% SPECTRALDECOMPOSITION  Iso-frequency components of angle traces.
%   dComp = SpectralDecomposition(Seis, op)
%   Seis : traces (nd x ntheta); op from SeismicSetup
%   dComp: zero-phase Gaussian band-pass components (nd x ntheta x nBands),
%          band centres op.fBands
X = fft(Seis, op.nfft);
dComp = zeros(op.nd, size(Seis, 2), op.nBands);
for k = 1:op.nBands
    y = real(ifft(X .* op.G(:, k)));
    dComp(:, :, k) = y(1:op.nd, :);
end
end
