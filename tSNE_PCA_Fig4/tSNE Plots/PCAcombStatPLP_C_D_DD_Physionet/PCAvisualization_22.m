%% ========================================================================
% PCA-Based Visualization of SVM Hyperplane
%
% Purpose:
% --------
% This script projects the original 245-dimensional feature vectors onto
% the first two principal components (PC1 and PC2). An illustrative SVM
% classifier is then trained in the reduced two-dimensional space in order
% to visualize:
%
% 1) Class distribution
% 2) Decision boundary
% 3) Margins
% 4) Support vectors
%
% NOTE:
% -----
% This visualization is intended for interpretation only.
% The actual classifier used in the study should remain the SVM trained
% in the original high-dimensional feature space.
%
% ========================================================================
 
clear;
clc;
close all;
 
%% ========================================================================
%% 1. LOAD FEATURE MATRIX AND LABELS
% ========================================================================
 
load('Combined Stat PLP C+D+DD Physionet.mat');
T = combinedT;
underSamplingFactor = 1;
rng(42); % reproducibility

% Extract full feature matrix (excluding filename and label)
X = T{:, 2:end-1};

% Extract labels
labels = T{:, end};

% Extract feature names for tracking
featureCols = T.Properties.VariableNames(2:end-1);
 
%% ========================================================================
%% 2. BASIC DATA CHECKS
% ========================================================================
 
fprintf('\n');
fprintf('=====================================================\n');
fprintf('DATA INFORMATION\n');
fprintf('=====================================================\n');
 
fprintf('Samples : %d\n',size(X,1));
fprintf('Features : %d\n',size(X,2));
 
classes = unique(labels);
 
fprintf('Classes : %d\n',length(classes));
 
for k = 1:length(classes)
 
fprintf('Class %d samples = %d\n',...
classes(k),sum(labels==classes(k)));
 
end
 
%% ---------------- DATA CLEANING  ----------------
fprintf('\n--- Data Cleaning ---\n');

% 1. Remove columns that are entirely NaN
    allNanCols = all(isnan(X), 1);
    if any(allNanCols)
        removedFeatures = featureCols(allNanCols);
        fprintf('Removing %d all-NaN column(s): %s\n', sum(allNanCols), strjoin(removedFeatures, ', '));
        featureCols(allNanCols) = [];
        X(:, allNanCols) = [];
    end

% 2. Update columns with scattered NaN values (Imputation approach: 
% NaN replaced with mean of the column)
nanCols = any(isnan(X), 1);
if any(nanCols)
    fprintf('Imputing NaN values in %d column(s) with column mean\n', sum(nanCols));
    % Loop through each column flagged
    for c = find(nanCols)
        colData = X(:, c);
        colMean = mean(colData, 'omitnan');
        colData(isnan(colData)) = colMean;
        X(:, c) = colData;
    end
end

% 3. Update columns with scattered Inf / -Inf values (Imputation approach: 
% Inf / -Inf replaced with mean of the column)
infCols = any(isinf(X), 1);
if any(infCols)
    fprintf('Imputing Inf values in %d column(s)\n', sum(infCols));
    % Loop through each column flagged
    for c = find(infCols)
        colData = X(:, c);
        % Replace Inf/-Inf with NaN first
        colData(isinf(colData)) = NaN;
        % Impute with column mean (omit NaN)
        colMean = mean(colData, 'omitnan');
        colData(isnan(colData)) = colMean;
        X(:, c) = colData;
    end
end

 % 4. Remove zero-variance columns
    varX = var(X, 0, 1);
    threshold = 0.001;
    lowVarCols = (varX <= threshold);
    if any(lowVarCols)
        removedFeatures = featureCols(lowVarCols);
        fprintf('Removing %d column(s) with variance <= %.1e: %s\n', ...
            sum(lowVarCols), threshold, strjoin(removedFeatures, ', '));
        featureCols(lowVarCols) = [];
        X(:, lowVarCols) = [];
    end

X = normalize(X);

fprintf('Clean dataset: %d samples x %d features\n', size(X,1), size(X,2));

%% --- Dataset Balancing through Undersampling ---
idx_normal   = find(labels == -1);
idx_abnormal = find(labels == 1);

nNormal_train   = length(idx_normal);
nAbnormal_train = length(idx_abnormal);

if nNormal_train >= nAbnormal_train
    % Normal is majority → undersample normal
    target_majority = round(nAbnormal_train * underSamplingFactor);
    target_majority = min(target_majority, nNormal_train);
    idx_majority_sampled = idx_normal(randperm(nNormal_train, target_majority));
    idx_minority_sampled = idx_abnormal;
else
    % Abnormal is majority → undersample abnormal
    target_majority = round(nNormal_train * underSamplingFactor);
    target_majority = min(target_majority, nAbnormal_train);
    idx_majority_sampled = idx_abnormal(randperm(nAbnormal_train, target_majority));
    idx_minority_sampled = idx_normal;
end

idx_balanced = [idx_majority_sampled; idx_minority_sampled];
idx_balanced = idx_balanced(randperm(length(idx_balanced)));

X = X(idx_balanced, :);   % balanced training set with idx_balanced
labels = labels(idx_balanced);      % balanced training labels with idx_balanced

fprintf('Balanced dataset: %d samples x %d features\n', size(X,1), size(X,2));


%% ========================================================================
%% 3. FEATURE STANDARDIZATION
% ========================================================================
 
fprintf('\nStandardizing features...\n');
 
Xz = zscore(X);
 
%% ========================================================================
%% 4. PRINCIPAL COMPONENT ANALYSIS (PCA)
% ========================================================================
 
fprintf('Performing PCA...\n');
 
[coeff,score,latent,tsquared,explained] = pca(Xz);
 
%% ========================================================================
%% 4.1 Variance Explained
% ========================================================================
 
variance_PC1 = explained(1);
variance_PC2 = explained(2);
 
variance_2D = variance_PC1 + variance_PC2;
 
fprintf('\n');
fprintf('Variance Explained by PC1 = %.2f %%\n',variance_PC1);
fprintf('Variance Explained by PC2 = %.2f %%\n',variance_PC2);
fprintf('Total Variance (PC1+PC2) = %.2f %%\n',variance_2D);
 
%% ========================================================================
%% 4.2 Create 2D PCA Representation
% ========================================================================
 
X2D = score(:,1:2);
 
PC1 = X2D(:,1);
PC2 = X2D(:,2);
 
%% ========================================================================
%% 5. TRAIN ILLUSTRATIVE SVM IN PCA SPACE
% ========================================================================
 
fprintf('\nTraining illustrative PCA-space SVM...\n');
 
SVMModel = fitcsvm(...
X2D,...
labels,...
'KernelFunction','linear',...
'Standardize',true,...
'ClassNames',unique(labels));
 
%% ========================================================================
%% 5.1 Extract Support Vectors
% ========================================================================
 
SV = SVMModel.SupportVectors;
 
fprintf('Number of support vectors = %d\n',size(SV,1));
 
%% ========================================================================
%% 6. CREATE DECISION SURFACE GRID
% ========================================================================
 
gridStep = 0.1;
 
xMin = min(PC1)-1;
xMax = max(PC1)+1;
 
yMin = min(PC2)-1;
yMax = max(PC2)+1;
 
[xGrid,yGrid] = meshgrid(...
xMin:gridStep:xMax,...
yMin:gridStep:yMax);
 
XYGrid = [xGrid(:), yGrid(:)];
 
%% ========================================================================
%% 6.1 Evaluate SVM Scores Across Grid
% ========================================================================
 
[~,scoreGrid] = predict(SVMModel,XYGrid);
 
scoreGrid = reshape(scoreGrid(:,2),size(xGrid));
 
%% ========================================================================
%% 7. PLOT PCA + SVM VISUALIZATION
% ========================================================================
 
figure(...
'Color','w',...
'Position',[100 100 1200 900]);
 
hold on
 
%% ========================================================================
%% 7.1 Plot Decision Regions
% ========================================================================
 
contourf(...
xGrid,...
yGrid,...
scoreGrid,...
30,...
'LineStyle','none');
 
colormap(parula)

% The background color gradient represents the value of the SVM decision 
% function across the two-dimensional PCA space. Positive and negative 
% regions correspond to the two predicted classes, while increasing color 
% intensity indicates greater distance from the decision boundary and 
% therefore stronger classifier confidence. The solid black contour 
% represents the decision boundary (decision score = 0), and the dashed 
% contours indicate the SVM margins (decision scores = ±1).

%% ========================================================================
%% 7.2 Plot Decision Boundary
% ========================================================================
 
hBoundary = contour(...
xGrid,...
yGrid,...
scoreGrid,...
[0 0],...
'k',...
'LineWidth',3);
 
%% ========================================================================
%% 7.3 Plot Margins
% ========================================================================
 
hMargin1 = contour(...
xGrid,...
yGrid,...
scoreGrid,...
[-1 -1],...
'--k',...
'LineWidth',1.5);
 
hMargin2 = contour(...
xGrid,...
yGrid,...
scoreGrid,...
[1 1],...
'--k',...
'LineWidth',1.5);
 
%% ========================================================================
%% 7.4 Plot Data Samples
% ========================================================================
 
% caxis([-20 20])

class1 = classes(1);
class2 = classes(2);
 
idx1 = labels == class1;
idx2 = labels == class2;
 
scatter(...
X2D(idx1,1),...
X2D(idx1,2),...
30,...
[0.9 0.9 0.1],...
'filled');
 
scatter(...
X2D(idx2,1),...
X2D(idx2,2),...
30,...
[0.4940 0.1840 0.5560],...
'filled');
 
% %% ========================================================================
% %% 7.5 Highlight Support Vectors
% % ========================================================================
%  
% scatter(...
% SV(:,1),...
% SV(:,2),...
% 120,...
% 'ko',...
% 'LineWidth',2);
 
%% ========================================================================
%% 8. FIGURE FORMATTING
% ========================================================================

% Set axis limits
% xlim([-20 20]);
% ylim([-20 20]);
% 
% Control tick marks
xticks([-20 -10 0 10 20]);
yticks([-10 0 10 20]);

xlabel(...
sprintf('PC1 (%.2f%% Variance)',variance_PC1),...
'FontName','Times New Roman',...
'FontSize',32,...
'FontWeight','bold');
 
ylabel(...
sprintf('PC2 (%.2f%% Variance)',variance_PC2),...
'FontName','Times New Roman',...
'FontSize',32,...
'FontWeight','bold');
 
% title({...
% 'PCA-Based Visualization of SVM Class Separation';...
% sprintf('PC1 + PC2 Explain %.2f%% of Total Variance',variance_2D)},...
% 'FontSize',14,...
% 'FontWeight','bold');
 
grid on
box on
 
set(gca,...
'FontName','Times New Roman',...
'FontSize',32,...
'LineWidth',1.2);
 
colorbar
 
%% ========================================================================
%% 8.1 Legend
% ========================================================================
 
% legend({...
% 'Decision Region',...
% 'Decision Boundary',...
% 'Margin',...
% 'Margin',...
% 'Class 1',...
% 'Class 2',...
% 'Support Vectors'},...
% 'Location','best');
 
%% ========================================================================
%% 9. SAVE FIGURE
% ========================================================================
 
exportgraphics(...
gcf,...
'PCA_SVM_DecisionBoundary.png',...
'Resolution',1200);
 
fprintf('\n');
fprintf('Figure saved successfully.\n');
 