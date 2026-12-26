function wts = fft2linmx(nfft, sr, nfilts, width, minfreq, maxfreq)
% Function created by Kashan Siddiqui on 12 Dec 2026
% for PLP components ablation study
% [Variation: No Bark-warping]
% This is essentially a linear-frequency version of fft2melmx()

if nargin < 3; nfilts = 0; end
if nargin < 4; width = 1.0; end
if nargin < 5; minfreq = 0; end
if nargin < 6; maxfreq = sr/2; end

if nfilts == 0
    nfilts = 20;
end

wts = zeros(nfilts,nfft);

% FFT-bin frequencies
fftfrqs = (0:nfft/2)/nfft * sr;

% Uniformly spaced filter centers in Hz
binfrqs = linspace(minfreq,maxfreq,nfilts+2);

for i = 1:nfilts

    fs = binfrqs(i:i+2);

    % Apply width scaling
    fs = fs(2) + width*(fs-fs(2));

    loslope = (fftfrqs-fs(1))/(fs(2)-fs(1));
    hislope = (fs(3)-fftfrqs)/(fs(3)-fs(2));

    wts(i,1:(nfft/2+1)) = max(0,min(loslope,hislope));

end

% zero upper FFT half
wts(:,(nfft/2+2):nfft) = 0;

end