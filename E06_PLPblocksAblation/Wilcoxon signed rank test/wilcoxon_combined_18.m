%% --- Heart Sound SVM Classification Feature Set Comparison ----
% --- Pairwise Statistical Comparison with Excel Heatmap + Embedded Text ----

% This script prompts for a folder containing mat files with SVM results
% Loads all SVM results from the folder, choose one metric at a time, i.e., 
% Mean+-SD of both schemes being compared, Mean Difference, Cohen's d
% and p=value, and builds a square matrix (size = number of files) for 
% each metric, reporting d and p values in each comparison cell with 
% conditional formatting
% Export each metric’s matrix to Excel (one sheet per metric).
% 
% Added: Benjamini–Hochberg (FDR) correction


clc; clear, clear variables;

% Select folder containing MAT files
folderPath = uigetdir(pwd, 'Select folder containing MAT files');
files = dir(fullfile(folderPath, '*.mat'));
nFiles = numel(files);

% Extract identifiers and load results
pattern = 'SVM_Results_(.*?)_2026';
ids = cell(nFiles,1);
Tables = struct();

for k = 1:nFiles
    fname = files(k).name;
    tokens = regexp(fname, pattern, 'tokens');
    if isempty(tokens)
        error('File %s does not match expected pattern.', fname);
    end
    ids{k} = tokens{1}{1};
    tmp = load(fullfile(folderPath, fname), 'SVMresults');
    r = tmp.SVMresults;
    folds = r.cv.folds;  % struct array, one per fold
    % Extract metrics from each fold
    balAcc  = arrayfun(@(f) f.balancedAcc,  folds(:));
    acc     = arrayfun(@(f) f.accuracy,     folds(:));
    sens    = arrayfun(@(f) f.sensitivity,  folds(:));
    spec    = arrayfun(@(f) f.specificity,  folds(:));
    prec    = arrayfun(@(f) f.precision,    folds(:));
    f1      = arrayfun(@(f) f.f1,           folds(:));
    mcc     = arrayfun(@(f) f.mcc,          folds(:));
    kappa   = arrayfun(@(f) f.kappa,        folds(:));
    auc     = arrayfun(@(f) f.auc,          folds(:));
    
    % Build table
    Tables.(ids{k}) = table(balAcc, acc, sens, spec, prec, f1, ...
                        mcc, kappa, auc, ...
                     'VariableNames', {'BalAcc','Acc', 'Se', 'Sp', ...
                     'Pr','F1','mcc', 'kappa','AUC'});
    
end

metrics = Tables.(ids{1}).Properties.VariableNames;
nMetrics = numel(metrics);

% Output Excel file
outExcelFile = fullfile(folderPath, 'pairwise_step_table.xlsx');

% Loop over metrics
for m = 1:nMetrics
    metric = metrics{m};
    CellText = cell(nFiles,nFiles); 
    pvals = [];       % collect raw p-values
    idxMap = [];      % track positions for later replacement
    dVals = [];       % store Cohen's d for reuse
    
    for i = 1:nFiles
        for j = 1:nFiles
            if i == j
                CellText{i,j} = '-';
            else
                x1 = Tables.(ids{i}).(metric);
                x2 = Tables.(ids{j}).(metric);

                % Cohen's d
                diffVals = x1 - x2;
                cohen_d = mean(diffVals) / std(diffVals);

                % Wilcoxon signed-rank test
                p = signrank(x1, x2);

                % Save values
                pvals(end+1) = p;
                idxMap(end+1,:) = [i,j];
                dVals(end+1) = cohen_d;

                % Temporarily store raw
                CellText{i,j} = sprintf('d=%.3f, p=%.4f', cohen_d, p);
            end
        end
    end
    
    % --- Apply Benjamini–Hochberg FDR correction ---
    adj_pvals = benjamini_hochberg(pvals);
    
    % Replace text with adjusted p-values
    for k = 1:length(pvals)
        i = idxMap(k,1); j = idxMap(k,2);
        CellText{i,j} = sprintf('d=%.3f, p=%.4f, adjp=%.4f', dVals(k), pvals(k), adj_pvals(k));
    end
    
    % Convert to table with row/col labels
    MetricTable = cell2table(CellText, 'VariableNames', ids, 'RowNames', ids);
    
    % Write to Excel
    writetable(MetricTable, outExcelFile, 'Sheet', metric, 'WriteRowNames', true);
end

fprintf('Pairwise step-table with Cohen''s d, raw p-values, and FDR-adjusted p-values exported to %s\n', outExcelFile);

% --- Benjamini–Hochberg function ---
function adj_p = benjamini_hochberg(pvals)
    m = length(pvals);
    [sorted_p, sort_idx] = sort(pvals);
    adj_sorted = zeros(size(sorted_p));
    
    for i = 1:m
        adj_sorted(i) = sorted_p(i) * m / i;
    end
    
    % Ensure monotonicity
    for i = m-1:-1:1
        adj_sorted(i) = min(adj_sorted(i), adj_sorted(i+1));
    end
    
    % Cap at 1
    adj_sorted = min(adj_sorted, 1);
    
    % Reorder to original order
    adj_p = zeros(size(pvals));
    adj_p(sort_idx) = adj_sorted;
end