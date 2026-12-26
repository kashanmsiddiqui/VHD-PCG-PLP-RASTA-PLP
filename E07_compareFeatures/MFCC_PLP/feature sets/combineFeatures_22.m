%% ========================================================================
%  Merge Two Feature Tables by Filename
%  Output format:
%  filename | Features from Table 1 | Features from Table 2 | label
%  ========================================================================

clear; clc;

% --- Load both feature tables from files ---
[file1, path1] = uigetfile('*.mat', ...
    'Select First Feature Table');
if isequal(file1,0)
    error('No first MAT file selected.');
end

[file2, path2] = uigetfile('*.mat', ...
    'Select Second Feature Table');
if isequal(file2,0)
    error('No second MAT file selected.');
end

prefix1 = 'MFCC';
prefix2 = 'PLP';

% Load files and tables from structs
S1 = load(fullfile(path1,file1));
S2 = load(fullfile(path2,file2));
T1 = S1.T;
T2 = S2.T;

% --- Sanity check: ensure filename columns match type ---
T1.filename = string(T1.filename);
T2.filename = string(T2.filename);

% Create prefixed feature names
T1_featureNames = strcat(prefix1, "_", ...
    string(T1.Properties.VariableNames(2:end-1)));

T2_featureNames = strcat(prefix2, "_", ...
    string(T2.Properties.VariableNames(2:end-1)));

T1.Properties.VariableNames(2:end-1) = cellstr(T1_featureNames);
T2.Properties.VariableNames(2:end-1) = cellstr(T2_featureNames);

% Verify labels match
T1_labels = T1(:,{'filename','label'});
T2_labels = T2(:,{'filename','label'});

T1_labels.Properties.VariableNames{'label'} = 'label1';
T2_labels.Properties.VariableNames{'label'} = 'label2';

labelCheck = innerjoin(T1_labels,T2_labels,'Keys','filename');

assert(all(labelCheck.label1 == labelCheck.label2), ...
    'Label mismatch detected between matching filenames.');

fprintf('Label consistency check passed.\n');

% Remove label column from second table
T2_featuresOnly = T2(:,1:end-1);

% Merge tables using filename
combinedT = innerjoin( ...
    T1, ...
    T2_featuresOnly, ...
    'Keys','filename');

% Move label column to end
labelCol = combinedT(:,{'label'});
combinedT.label = [];
combinedT = [combinedT labelCol];

% Display merge information
fprintf('\n');
fprintf('Table 1 samples      : %d\n', height(T1));
fprintf('Table 2 samples      : %d\n', height(T2));
fprintf('Merged samples       : %d\n', height(combinedT));
fprintf('Merged feature count : %d\n', width(combinedT)-2);
fprintf('\n');

% Save merged table
outputMatFile = sprintf('combined_%s_%s.mat', prefix1, prefix2);
save(outputMatFile,'combinedT');
fprintf('\nMerged table saved as:\n%s\n', outputMatFile);