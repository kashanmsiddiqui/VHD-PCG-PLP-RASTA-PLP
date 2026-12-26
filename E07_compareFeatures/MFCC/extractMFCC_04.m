%% ========================================================================
% MFCC Extraction from templateHSData on the same lines as PLP/RASTA-PLP 
% coefficients were extracted in the main experiment
% 
% Generates cepDpDD (MFCC features) 
% coefficient + delta + double delta
% Mean, Variance, Skewness and Kurtosis are calculated and flattened into
% the feature matrix as a single column vector
% Features are exported to xlsx file, with folder names as prefix
% 
% 


clearvars -except templateHSData

%% PARAMETERS

numCoeffs  = 9;         % same as in PLP/RASTA-PLP
frameDur   = 0.025;      % 25 ms
frameShift = 0.010;      % 10 ms

N = numel(templateHSData);
fprintf('✔ Loaded %d heart sounds\n', N);

filename = string({templateHSData.filename})';
label = [templateHSData.label]';

features(N) = struct('filename',[],'cepDpDD',[],'label',[]);

%% Feature extraction loop
for k = 1:N
    fprintf('Processing %d of %d files\n', k, N);
    x = single(templateHSData(k).topMatchedConcat);
    x = x - mean(x);
    fs = templateHSData(k).fs;

    cepstra = computeMFCC(x, fs, numCoeffs, frameDur, frameShift); % Calculate features
    delta = deltas(cepstra);                                      % Calculate derivatives
    ddelta  = deltas(deltas(cepstra,5),5);                        % Calculate double-derivatives

    cepDpDD = [cepstra; delta; ddelta];           % Combine the features

    features(k).filename = filename(k);    
    features(k).cepDpDD = cepDpDD;
    features(k).label = label(k);

end

%% ===== SAVE the feature vector =====

% Preallocate table rows

featureRows = cell(N,1);

for k = 1:N
    featMat = features(k).cepDpDD;   % [coeffs x frames]
    
    % Compute summary statistics across frames
    meanFeat = mean(featMat,2)';
    varFeat  = var(featMat,0,2)';
    skewFeat = skewness(featMat,0,2)';
    kurtFeat = kurtosis(featMat,0,2)';
    
    % Concatenate into one row vector
    flatFeat = [meanFeat, varFeat, skewFeat, kurtFeat];
    
    % Store row
    featureRows{k} = flatFeat;
end

X = cell2mat(featureRows);                      % Convert to matrix
numCoeffs = size(features(1).cepDpDD,1);        % Number of coefficients

stats = ["mean","var","skew","kurt"];           % Build descriptive feature names
featureNames = strings(1, numCoeffs * numel(stats));

idx = 1;
for s = stats
    for c = 1:numCoeffs
        featureNames(idx) = s + "Cep" + c;
        idx = idx + 1;
    end
end

% Turn feature matrix into table with descriptive names
T = array2table(X, 'VariableNames', featureNames);

% Add metadata columns
T.filename = filename;
T.label    = single(label);

% Reorder filename/label 
T = [T(:,end-1) T(:,[1:end-2 end])];


%% ======== Save outputs ==========

scriptFullPath = mfilename('fullpath');
scriptFolder   = fileparts(scriptFullPath);
[~, folderName] = fileparts(scriptFolder);

xlsxFileName = [folderName 'cepstra_delta_Ddelta_features.xlsx'];
writetable(T, fullfile(scriptFolder, xlsxFileName));

matFileName = [folderName 'cepstra_delta_Ddelta_features.mat'];
save(fullfile(scriptFolder, matFileName), 'T', '-v7.3');

fprintf('✔ Saved %d MFCC feature vectors\n', height(T));



%% =======================================================================

function mfccFeat = computeMFCC(x,fs,numCoeffs,frameDur,frameShift)

   % Frame Parameters
    frameLength = round(frameDur*fs);
    hopLength   = round(frameShift*fs);

   % Framing
    frames = buffer( ...
        x,...
        frameLength,...
        frameLength-hopLength,...
        'nodelay');

    % Windowing
    w = hamming(frameLength);
    frames = frames .* w;

    % FFT
    NFFT = 64;
    magSpec = abs(fft(frames,NFFT));
    powSpec = magSpec.^2;
    powSpec = powSpec(1:NFFT/2+1,:);

    % Mel Filterbank
    numFilters = 32;
    MFB = createMelFilterbank( ...
        numFilters,...
        NFFT,...
        fs);

    % Filter Energies
    E = MFB * powSpec;
    E(E<=0) = eps;

    % Log Compression
    logE = log(E);

    % DCT
    C = dct(logE);

    mfccFeat = C(1:numCoeffs,:);

end

%% =======================================================================

function MFB = createMelFilterbank(numFilters,NFFT,fs)

    lowFreq  = 0;
    highFreq = fs/2;
    lowMel  = hz2mel(lowFreq);
    highMel = hz2mel(highFreq);

    melPoints = linspace(lowMel, highMel, numFilters+2);
    hzPoints = mel2hz(melPoints);
    bin = floor((NFFT+1)*hzPoints/fs);
    MFB = zeros(numFilters,NFFT/2+1);

    for m = 1:numFilters
        left   = bin(m);
        center = bin(m+1);
        right  = bin(m+2);
        for k = left:center
            MFB(m,k+1) = ...
                (k-left)/(center-left+eps);
        end
        for k = center:right
            MFB(m,k+1) = ...
                (right-k)/(right-center+eps);
        end
    end
end

%% =======================================================================

function mel = hz2mel(f)

    mel = 2595*log10(1 + f/700);

end

%% =======================================================================

function f = mel2hz(mel)

    f = 700*(10.^(mel/2595)-1);

end

%% =======================================================================

% deltas function is from ratamat implementation
% @misc{Ellis05-rastamat,
%       Author = {Daniel P. W. Ellis},
%       Year = {2005},
%       Title = {{PLP} and {RASTA} (and {MFCC}, and inversion) in {M}atlab},
%       Url = {http://www.ee.columbia.edu/~dpwe/resources/matlab/rastamat/},
%       Note = {online web resource}}

function d = deltas(x, w)
    % D = deltas(X,W)  Calculate the deltas (derivatives) of a sequence
    %    Use a W-point window (W odd, default 9) to calculate deltas using a
    %    simple linear slope.  This mirrors the delta calculation performed 
    %    in feacalc etc.  Each row of X is filtered separately.
    % 2003-06-30 dpwe@ee.columbia.edu
    
    if nargin < 2
      w = 9;
    end
    
    [nr,nc] = size(x);
    
    if nc == 0
      % empty vector passed in; return empty vector
      d = x;
    
    else
      % actually calculate deltas
      
      % Define window shape
      hlen = floor(w/2);
      w = 2*hlen + 1;
      win = hlen:-1:-hlen;
    
      % pad data by repeating first and last columns
      xx = [repmat(x(:,1),1,hlen),x,repmat(x(:,end),1,hlen)];
    
      % Apply the delta filter
      d = filter(win, 1, xx, [], 2);  % filter along dim 2 (rows)
    
      % Trim edges
      d = d(:,2*hlen + [1:nc]);
    
    end
end

