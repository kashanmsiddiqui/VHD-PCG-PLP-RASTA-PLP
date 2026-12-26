% ================================================================
% Script: Permutation Feature Importance Analysis (SVM Classifier)
% 
% Description:
%   This script performs permutation-based feature importance analysis
%   for a Support Vector Machine (SVM) classifier trained on features
%   extracted from table 'T'. The workflow includes:
%     1. Extracting features (all columns except first and last) and labels.
%     2. Training an SVM classifier with RBF kernel.
%     3. Computing baseline Balanced Accuracy on the training dataset.
%     4. Iteratively permuting each feature (shuffling values) and measuring
%        the drop in Balanced Accuracy relative to baseline.
%     5. Ranking features by importance (ΔBalanced Accuracy).
%     6. Visualizing only the top 5 and bottom 5 features for clarity.
%     7. Saving results as a MATLAB table 'permImportance' with feature names
%        as column headers and importance values in the first row.
%     8. Exporting the table to 'permImportanceResults.mat' for later use.
%
% Notes:
%   - Balanced Accuracy is used instead of raw accuracy to account for
%     class imbalance.
%   - Feature names are automatically read from table 'T' for labeling.
%   - Results are reproducible if a random seed is set (e.g., rng(42)).
%   - Importance values may vary slightly due to random shuffling.
% ================================================================

fprintf('Loading feature table...\n');

% --- Step 1: Extract features and labels ---
X = table2array(T(:,2:end-1));   % all columns except first and last
y = T.label;                     % assuming 'label' is categorical or numeric
featureNames = T.Properties.VariableNames(2:end-1);

rng(42);  % Set random seed for reproducibility

fprintf('Training SVM classifier...\n');

% --- Step 2: Train classifier (SVM with RBF kernel) ---
[baseTrainData, baseTestData] = splitTrainTest_PhysionetClassBalancedFolders_01(T);
baseSVMResults = classifySVM_17(baseTrainData, baseTestData);

% --- Step 4: Baseline performance (Balanced Accuracy) ---
baselineBalAcc = baseSVMResults.test.balancedAcc;

fprintf('Baseline Balanced Accuracy = %.4f\n', baselineBalAcc);

% --- Step 5: Permutation importance ---
nFeatures = size(X,2);
permImportanceValues = zeros(1, nFeatures);

fprintf('Starting permutation importance analysis...\n');
for f = 1:nFeatures
    fprintf('   Permuting feature %d of %d (%s)...\n', f, nFeatures, featureNames{f});
    
    Xperm = X;
    classes = categories(categorical(y));
    for c = 1:numel(classes)
        idxClass = find(y == classes{c});
        Xperm(idxClass,f) = Xperm(idxClass(randperm(numel(idxClass))), f);
    end

    % --- Rebuild full table with first and last columns ---
    firstCol = T(:,1);
    lastCol = T(:,end);
    XpermTable = array2table(Xperm, 'VariableNames', featureNames);
    Tperm = [firstCol XpermTable lastCol];

    [permTrainData, permTestData] = splitTrainTest_PhysionetClassBalancedFolders_01(Tperm);
    permSVMResults = classifySVM_17(permTrainData, permTestData);
    permutationBalAcc = permSVMResults.test.balancedAcc;

    permImportanceValues(f) = baselineBalAcc - permutationBalAcc;
    
end

% --- Step 6: Convert to table (feature names as variables, values in first row) ---
permImportance = array2table(permImportanceValues, 'VariableNames', featureNames);

% --- Step 7: Ranking ---
[sortedScores, idx] = sort(permImportanceValues, 'descend');

fprintf('\nTop Features by Permutation Importance (Balanced Accuracy Drop):\n');

for k = 1:min(10, length(idx))
    fprintf('Rank %d: %s (ΔBalAcc = %.4f)\n', k, featureNames{idx(k)}, sortedScores(k));
end

% --- Step 8: Visualization (best 5 and last 5) ---
fprintf('\nPlotting best 5 and last 5 features...\n');
topIdx = idx(1:min(5, length(idx)));
bottomIdx = idx(max(1, end-4):end);

selectedIdx = [topIdx, bottomIdx];
selectedScores = permImportanceValues(selectedIdx);
selectedNames = featureNames(selectedIdx);

figure;
bar(selectedScores);
xlabel('Selected Features');
ylabel('Balanced Accuracy Drop');
title('Permutation Feature Importance (Top 5 & Bottom 5)');
set(gca,'XTickLabel', selectedNames);
xtickangle(45);

fprintf('\nBest feature overall: %s (ΔBalAcc = %.4f)\n', featureNames{idx(1)}, sortedScores(1));
fprintf('Analysis complete. Plot generated.\n');

% --- Step 9: Save results to MAT file ---
save('permImportanceResults.mat','permImportance');
fprintf('Permutation importance table saved to permImportanceResults.mat\n');

% --- Step 10: Export results to Excel file ---
writetable(permImportance,'permImportanceResults.xlsx','WriteRowNames',false);
fprintf('Permutation importance table also exported to permImportanceResults.xlsx\n');

