% Takes templateMatchingHSData_Physionet from mat file
% Generates cepDpDD1 (PLP features without RASTA filtering) 
% cesptra + delta + double delta
% Flatten the feature matrix cepDpDD1 of size 27 × N (N frames) 
% into a single column vector of size 27N × 1
% Features are exported to mat file, with folder names as prefix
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
clearvars; clc;

%% Load data
matFilePath = 'D:\Documents\MATLAB files\Matlab files - RASTAPLP paper\feature sets ablations for paper - 10jul2026\readPreprocessTemplatePreset_HS Data\templateMatchingHSData_Physionet.mat';
S = load(matFilePath);
HSData = S.templateHSData;
N = numel(HSData);

fprintf('✔ Loaded %d heart sounds\n', N);

filename = string({HSData.filename})';
label = [HSData.label]';

features(N) = struct('filename',[],'cepDpDD',[],'label',[]);
frameCounts = zeros(N,1);   % store number of frames per file

%% Feature extraction loop
for k = 1:N
    fprintf('Processing %d of %d files\n', k, N);
    x = single(HSData(k).topMatchedConcat);
    fs = HSData(k).fs;

    [cepstra2, spectra2] = rastaplp(x, fs, 0, 9); % Calculate features
    delta2 = deltas(cepstra2);                                      % Calculate derivatives
    ddelta2  = deltas(deltas(cepstra2,5),5);                        % Calculate double-derivatives

    cepDpDD2 = [cepstra2; delta2; ddelta2];           % Combine the features

    features(k).filename = filename(k);    
    features(k).cepDpDD = cepDpDD2;
    features(k).label = label(k);

    frameCounts(k) = size(cepDpDD2,2);
end

%% ===== SAVE the feature vector =====

% Truncate all to minFrames
minFrames = min(frameCounts);
for k = 1:N
    features(k).cepDpDD = features(k).cepDpDD(:,1:minFrames);
end

% Flatten into row vectors
flatFeatures = zeros(N, 27*minFrames);
for k = 1:N
    flatFeatures(k,:) = reshape(features(k).cepDpDD', 1, []);
end

% Build descriptive feature names
numCoeffs = size(features(1).cepDpDD,1); % should be 27
featureNames = strings(1, numCoeffs * minFrames);

idx = 1;
for f = 1:minFrames
    for c = 1:numCoeffs
        featureNames(idx) = "Cep" + c + "_F" + f;
        idx = idx + 1;
    end
end

% Turn feature matrix into table with descriptive names
T = array2table(flatFeatures, 'VariableNames', featureNames);

% Add metadata columns
T.filename = filename;
T.label    = single(label);

% Reorder so filename/label come first
T = [T(:,end-1) T(:,1:end-2) T(:,end)];

% Save outputs
scriptFullPath = mfilename('fullpath');
scriptFolder   = fileparts(scriptFullPath);
[~, folderName] = fileparts(scriptFolder);

save(fullfile(scriptFolder, [folderName '_features.mat']), 'T');

fprintf('✔ Saved %d feature vectors\n', height(T));
