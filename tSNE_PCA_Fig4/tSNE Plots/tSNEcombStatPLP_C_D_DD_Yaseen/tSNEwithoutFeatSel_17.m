%% --- MATLAB SCRIPT FOR GENERATING tSNE PLOTS FROM FEATURE SET ---

% The script extracts
% full feature matrix X, i.e., T excluding first (filename) and last
% (label) column from the feature mat file in workspace. Labels are separately extracted.
% Data cleaning updates NaN / Inf values, removes NaN and zero-variance
% columns (threshold 0.001)
% tSNE plots of various perplexity and exaggeration, are generated and
% saved individually as png files

%% ------- FEATURE TABLE EXTRACTION ----------

T = combinedT;              % Load feature .mat file in the workspace and put table name here
baseName = 'CombinedPhysionet';      % Output plots will be saved with this name
underSamplingFactor = 1;

% Extract full feature matrix (excluding filename and label)
X = T{:, 2:end-1};

% Extract labels
labels = T{:, end};

% Extract feature names for tracking
featureCols = T.Properties.VariableNames(2:end-1);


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


%% Run multiple t-SNE plots with different parameters
% perplexities   = [10, 20, 30, 40];
% exaggerations  = [2, 4, 6];

perplexities   = [30];
exaggerations  = [4];

rng(42); % reproducibility

for p = perplexities
    for e = exaggerations
        fprintf('Running t-SNE with Perplexity=%d, Exaggeration=%d...\n', p, e);

        % Run t-SNE
        Y = tsne(X, 'Perplexity', p, 'Exaggeration', e);

        % Create invisible figure (prevents toolbar attachment)
        fig = figure('Visible','off');
        ax = axes(fig);

        % Plot results
        gscatter(ax, Y(:,1), Y(:,2), labels);
        grid(ax, 'on');

        % Set axis limits
        xlim(ax, [-40 40]);
        ylim(ax, [-40 40]);

        % Control tick marks
        ax.XTick = [-40 -20 0 20 40];
        ax.YTick = [-20 0 20 40];
        
        % Optional: adjust tick label font size
        ax.FontName = 'Times New Roman';
        ax.FontSize = 14;

        xlabel(...
        sprintf('t-SNE Dimension 1'),...
        'FontName','Times New Roman',...
        'FontSize',16,...
        'FontWeight','bold');
         
        ylabel(...
        sprintf('t-SNE Dimension 2'),...
        'FontName','Times New Roman',...
        'FontSize',16,...
        'FontWeight','bold');

        % Disable toolbars explicitly
        ax.Toolbar.Visible = 'off';
        set(fig, 'Toolbar', 'none', 'Menubar', 'none');

        pngFilename = sprintf('tSNEplot_%s_P%d_E%d.png', baseName, p, e);

        exportgraphics(gcf, pngFilename, 'Resolution', 1200);
        fprintf('Plot saved as: %s\n', pngFilename);

        close(gcf); % optional: close figure to avoid clutter
    end
end
