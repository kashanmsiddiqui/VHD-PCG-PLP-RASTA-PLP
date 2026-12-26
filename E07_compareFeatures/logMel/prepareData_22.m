function [X_train, y_train, X_test, y_test, classNames] = ...
    prepareData_22(trainTable, testTable)

%% =========================================================
% prepareData_21
%
% Shared preprocessing function for acoustic feature sets.
%
% Expected table structure:
% filename | numeric features | label
%
% Processing steps:
% 1. Identify numeric feature columns
% 2. Remove entirely missing training features
% 3. Impute scattered missing values using training medians
% 4. Remove zero-variance features
% 5. Apply optional low-variance filtering
% 6. Normalize using training-set statistics
% 7. Validate processed matrices
% 8. Extract numeric class labels
%
% IMPORTANT:
% All preprocessing parameters are determined exclusively
% from the training data and applied to the test data.
%
%% =========================================================

%% ===== User settings =====

varianceThresholdFactor = 0.01;

% Set true to enable additional low-variance filtering.
% Disabled by default because acoustic features may have
% substantially different numerical scales.
applyLowVarianceFilter = false;

fprintf('\n========================================\n');
fprintf('       FEATURE PREPROCESSING\n');
fprintf('========================================\n');

%% ===== Identify feature columns =====

featureCols = trainTable.Properties.VariableNames;

% Exclude metadata and labels (case-insensitive)
metadataCols = {'filename','label'};

isMetadata = ismember(lower(string(featureCols)), ...
    metadataCols);

featureCols = featureCols(~isMetadata);

%% ===== Keep numeric features =====

isNumeric = varfun(@isnumeric, ...
    trainTable(:,featureCols), ...
    'OutputFormat','uniform');

numericFeatureCols = featureCols(isNumeric);

fprintf('Removed %d non-numeric column(s)\n', ...
    sum(~isNumeric));

if isempty(numericFeatureCols)
    error('No numeric feature columns were found.');
end

%% ===== Convert tables to matrices =====

X_train = double(table2array( ...
    trainTable(:,numericFeatureCols)));

X_test = double(table2array( ...
    testTable(:,numericFeatureCols)));

fprintf('\nInitial feature count: %d\n', ...
    size(X_train,2));

fprintf('Training observations: %d\n', ...
    size(X_train,1));

fprintf('Test observations: %d\n', ...
    size(X_test,1));

%% ===== Check original missing values =====

fprintf('\n===== ORIGINAL DATA CHECK =====\n');

fprintf('Training NaNs: %d\n', ...
    sum(isnan(X_train(:))));

fprintf('Test NaNs: %d\n', ...
    sum(isnan(X_test(:))));

fprintf('Training Infs: %d\n', ...
    sum(isinf(X_train(:))));

fprintf('Test Infs: %d\n', ...
    sum(isinf(X_test(:))));

%% ===== Handle non-finite values =====

% Treat Inf and -Inf as missing values.
% These will be handled using the same training-only
% imputation procedure as NaNs.

X_train(~isfinite(X_train)) = NaN;
X_test(~isfinite(X_test)) = NaN;

%% ===== Remove entirely missing training features =====

fprintf('\n===== ALL-MISSING FEATURE REMOVAL =====\n');

allMissingCols = all(isnan(X_train),1);

nAllMissing = sum(allMissingCols);

fprintf('Entirely missing training features: %d\n', ...
    nAllMissing);

if nAllMissing > 0

    fprintf('\nRemoving the following features:\n');

    disp(numericFeatureCols(allMissingCols)');

end

% Apply the same removal mask to both datasets

X_train(:,allMissingCols) = [];

X_test(:,allMissingCols) = [];

numericFeatureCols(allMissingCols) = [];

if isempty(numericFeatureCols)
    error('No features remain after all-missing removal.');
end

%% ===== Median imputation =====

fprintf('\n===== MISSING VALUE IMPUTATION =====\n');

nanTrain = isnan(X_train);
nanTest = isnan(X_test);

fprintf('Training missing values before: %d\n', ...
    sum(nanTrain(:)));

fprintf('Test missing values before: %d\n', ...
    sum(nanTest(:)));

% Calculate feature medians using training data only

trainMedian = median(X_train,1,'omitnan');

% Validate medians

assert(all(isfinite(trainMedian)), ...
    'Invalid training medians detected.');

% Replace missing values column by column

for j = 1:size(X_train,2)

    X_train(nanTrain(:,j),j) = trainMedian(j);

    X_test(nanTest(:,j),j) = trainMedian(j);

end

fprintf('\nTraining missing values after: %d\n', ...
    sum(isnan(X_train(:))));

fprintf('Test missing values after: %d\n', ...
    sum(isnan(X_test(:))));

%% ===== Identify zero-variance features =====

fprintf('\n===== ZERO-VARIANCE FILTERING =====\n');

sigma = std(X_train,0,1);

zeroVarCols = sigma == 0;

fprintf('Zero-variance features: %d\n', ...
    sum(zeroVarCols));

if any(zeroVarCols)

    fprintf('\nRemoving zero-variance features:\n');

    disp(numericFeatureCols(zeroVarCols)');

end

% Remove from both datasets

X_train(:,zeroVarCols) = [];

X_test(:,zeroVarCols) = [];

numericFeatureCols(zeroVarCols) = [];

if isempty(numericFeatureCols)
    error('No features remain after zero-variance filtering.');
end

%% ===== Optional low-variance filtering =====

fprintf('\n===== LOW-VARIANCE FILTERING =====\n');

if applyLowVarianceFilter

    % Calculate variance before normalization

    featureVar = var(X_train,0,1);

    % Relative threshold based on average variance

    threshold = varianceThresholdFactor * mean(featureVar);

    lowVarCols = featureVar < threshold;

    fprintf('Variance threshold: %.6g\n',threshold);

    fprintf('Low-variance features removed: %d\n', ...
        sum(lowVarCols));

    if any(lowVarCols)

        fprintf('\nRemoving low-variance features:\n');

        disp(numericFeatureCols(lowVarCols)');

    end

    X_train(:,lowVarCols) = [];

    X_test(:,lowVarCols) = [];

    numericFeatureCols(lowVarCols) = [];

else

    fprintf('Additional low-variance filtering disabled.\n');

end

if isempty(numericFeatureCols)
    error('No features remain after variance filtering.');
end

%% ===== Z-score normalization =====

fprintf('\n===== Z-SCORE NORMALIZATION =====\n');

% Calculate parameters from training data only

mu = mean(X_train,1);

sigma = std(X_train,0,1);

% Protect against zero standard deviations

sigma(sigma == 0) = 1;

% Validate parameters

assert(all(isfinite(mu)), ...
    'Non-finite normalization means detected.');

assert(all(isfinite(sigma)), ...
    'Non-finite normalization standard deviations detected.');

% Apply identical transformation

X_train = (X_train - mu) ./ sigma;

X_test = (X_test - mu) ./ sigma;

fprintf('Z-score normalization completed.\n');

%% ===== Final validation =====

fprintf('\n===== FINAL DATA VALIDATION =====\n');

trainNaNs = sum(isnan(X_train(:)));
testNaNs = sum(isnan(X_test(:)));

trainInfs = sum(isinf(X_train(:)));
testInfs = sum(isinf(X_test(:)));

fprintf('Training NaNs: %d\n',trainNaNs);
fprintf('Test NaNs: %d\n',testNaNs);

fprintf('Training Infs: %d\n',trainInfs);
fprintf('Test Infs: %d\n',testInfs);

assert(all(isfinite(X_train(:))), ...
    'Final training matrix contains invalid values.');

assert(all(isfinite(X_test(:))), ...
    'Final test matrix contains invalid values.');

%% ===== Extract labels =====

y_train = labelToNumeric(trainTable.label);

y_test = labelToNumeric(testTable.label);

classNames = unique(y_train);

%% ===== Summary =====

fprintf('\n========================================\n');
fprintf('       PREPROCESSING SUMMARY\n');
fprintf('========================================\n');

fprintf('Final feature count: %d\n', ...
    size(X_train,2));

fprintf('Training observations: %d\n', ...
    size(X_train,1));

fprintf('Test observations: %d\n', ...
    size(X_test,1));

fprintf('Training NaNs: %d\n',trainNaNs);

fprintf('Test NaNs: %d\n',testNaNs);

fprintf('Preprocessing completed successfully.\n');

fprintf('========================================\n\n');

end
