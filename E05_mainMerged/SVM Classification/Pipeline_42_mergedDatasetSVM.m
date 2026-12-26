%% Heart Sound ML Pipeline
% ==========================================================
% Ablation : SVM Classification of combined respective training and testing 
% sets from Physionet and Yaseen using Shen, GeMAPS/eGeMAPS and Combined
% feature set
% 
% This script follows this sequence:-
% Step 1:   a)  Loads the already saved readHSData excl 'Unsure' recordings 
%               from Physionet
%           b)  Preprocesses and extracts presetHSData
%           c)  Extracts shenP, gemapsP and combinedP
%           d)  Separates out the respective training and testing sets
%               labelled as trainData_shenP, trainData_gemapsP, 
%               trainData_combinedP, testData_shenP, 
%               testData_gemapsP and testData_combinedP 
% Step 2:   a)  Loads the already saved readHSData from Yaseen
%           b)  Preprocesses and extracts presetHSData
%           c)  Extracts shenY, gemapsY and combinedY
%           d)  Separates out the respective training and testing sets 
%               labelled as trainData_shenY, trainData_gemapsY, 
%               trainData_combinedY, testData_shenY, 
%               testData_gemapsY and testData_combinedY
% Step 3:   Combines and standardizes the corresponding training and 
%           testing data labelled as trainData_shenC, trainData_gemapsC, 
%           trainData_combinedC, testData_shenC, 
%           testData_gemapsC and testData_combinedC 
% Step 4:   Runs 10-fold SVM classifier with best settings
%           on respective training and testing sets and reports results
% ==========================================================
% 

clc; clear; clearvars;
% Assuming shenP, shenY, plpP, plpY, combinedP and combinedY are already 
% loaded in workspace

%% Step 1: Preparation of training and testing sets - Physionet
% =============================================================

[trainData_shenP, testData_shenP]           = splitTrainTest_PhysionetClassBalancedFolders_01(shenP);
[trainData_plpP, testData_plpP]             = splitTrainTest_PhysionetClassBalancedFolders_01(plpP);
[trainData_combinedP, testData_combinedP]   = splitTrainTest_PhysionetClassBalancedFolders_01(combinedP);

save('trainData_shenP.mat',     'trainData_shenP');
save('testData_shenP.mat',      'testData_shenP');
save('trainData_plpP.mat',      'trainData_plpP');
save('testData_plpP.mat',       'testData_plpP');
save('trainData_combinedP.mat', 'trainData_combinedP');
save('testData_combinedP.mat',  'testData_combinedP');

%% Step 2: Preparation of training and testing sets - Yaseen
% ==========================================================

[trainData_shenY, testData_shenY]           = splitTrainTest_Yaseen_02(shenY);
[trainData_plpY, testData_plpY]             = splitTrainTest_Yaseen_02(plpY);
[trainData_combinedY, testData_combinedY]   = splitTrainTest_Yaseen_02(combinedY);

save('trainData_shenY.mat', 'trainData_shenY');
save('testData_shenY.mat', 'testData_shenY');
save('trainData_plpY.mat', 'trainData_plpY');
save('testData_plpY.mat', 'testData_plpY');
save('trainData_combinedY.mat', 'trainData_combinedY');
save('testData_combinedY.mat', 'testData_combinedY');

%% Step 3: Combine and standardize the training and testing sets
% ==============================================================

[trainData_shenC, testData_shenC]           = mergeDatasetTables_01(trainData_shenP, testData_shenP, trainData_shenY, testData_shenY);
[trainData_gemapsC, testData_gemapsC]       = mergeDatasetTables_01(trainData_plpP, testData_plpP, trainData_plpY, testData_plpY);
[trainData_combinedC, testData_combinedC]   = mergeDatasetTables_01(trainData_combinedP, testData_combinedP, trainData_combinedY, testData_combinedY);


%% Step 4: Classify and report results
% ====================================

% Merged-dataset Combined Shen Feature Set
SVMresults = classifySVM_18(trainData_shenC, testData_shenC);

timestamp = string(datetime("now","Format","yyyyMMdd_HHmmss"));
filename = sprintf('SVM_Results_mergedDataset_shen_%s.mat', char(timestamp));
save(filename,'SVMresults');

% Merged-dataset Combined GeMAPS / eGeMAPS Feature Set

SVMresults = classifySVM_18(trainData_gemapsC, testData_gemapsC);

timestamp = string(datetime("now","Format","yyyyMMdd_HHmmss"));
filename = sprintf('SVM_Results_mergedDataset_plp_%s.mat', char(timestamp));
save(filename,'SVMresults');

% Merged-dataset Combined Combined Feature Set

SVMresults = classifySVM_18(trainData_combinedC, testData_combinedC);

timestamp = string(datetime("now","Format","yyyyMMdd_HHmmss"));
filename = sprintf('SVM_Results_mergedDataset_combined_%s.mat', char(timestamp));
save(filename,'SVMresults');

