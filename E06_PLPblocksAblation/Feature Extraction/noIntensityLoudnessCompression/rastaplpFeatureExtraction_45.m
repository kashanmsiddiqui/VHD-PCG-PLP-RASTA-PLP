% Takes templateMatchingHSData_Physionet from mat file
% Generates cepDpDD1 (PLP features without RASTA filtering) 
% cesptra + delta + double delta
% Mean, Variance, Skewness and Kurtosis are calculated and flattened into
% the feature matrix as a single column vector
% Features are exported to xlsx file, with folder names as prefix
% 
% 
% This code uses RASTAMAT implementation developed by Ellis, D.P.W. 
% PLP and RASTA (and MFCC, and inversion) in Matlab. 2005  13 March 2026]; 
% Available from: http://www.ee.columbia.edu/~dpwe/resources/matlab/rastamat/.
% Some parts of associated scipts (as indicated therein) have been revised 
% by Muhammad Kashan Siddiqui in Dec 2026.
% 
% Please cite as follows when using and re-using:-
% % @misc{Ellis05-rastamat,
%       Author = {Daniel P. W. Ellis},
%       Year = {2005},
%       Title = {{PLP} and {RASTA} (and {MFCC}, and inversion) in {M}atlab},
%       Url = {http://www.ee.columbia.edu/~dpwe/resources/matlab/rastamat/},
%       Note = {online web resource}}
%
% Script modified by Kashan Siddiqui on 12 Dec 2026
% for PLP components ablation study
% [Variation: No Intensity Loudness Compression]

clearvars; clc;

%% Load data
matFilePath = 'D:\Documents\MATLAB files\Matlab files - RASTAPLP paper\First Revision - Matlab RASTA_PLP\E07_PLPcomponentAblation\templateMatchingHSData_physionet.mat';
S = load(matFilePath);
HSData = S.templateHSData;
N = numel(HSData);

fprintf('✔ Loaded %d heart sounds\n', N);

tic;

filename = string({HSData.filename})';
label = [HSData.label]';

features(N) = struct('filename',[],'cepDpDD',[],'label',[]);

%% Feature extraction loop
for k = 1:N
    fprintf('Processing %d of %d files\n', k, N);
    x = single(HSData(k).topMatchedConcat);
    fs = HSData(k).fs;

    [cepstra2, spectra2] = rastaplp(x, fs, 0, 9); % Calculate features without RASTA
    delta2 = deltas(cepstra2);                           % Calculate derivatives
    ddelta2  = deltas(deltas(cepstra2,5),5);             % Calculate double-derivatives

    cepDpDD2 = [cepstra2; delta2; ddelta2];              % Combine the features

    features(k).filename = filename(k);    
    features(k).cepDpDD = cepDpDD2;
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

inferenceTimeSec = toc;
avgInferenceTime = inferenceTimeSec / size(T,1);
fprintf('Total Time = %0.6f\n', inferenceTimeSec);
fprintf('Avg Time per recording = %0.6f\n', avgInferenceTime);

% Save outputs
scriptFullPath = mfilename('fullpath');
scriptFolder   = fileparts(scriptFullPath);
[~, folderName] = fileparts(scriptFolder);

save(fullfile(scriptFolder, [folderName '_features.mat']), 'T');

fprintf('✔ Saved %d feature vectors\n', height(T));