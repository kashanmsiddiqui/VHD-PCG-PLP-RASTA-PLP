%% ==========================================================
% Uncertainty Analysis Using 10-Fold Cross-Validation Results
% Computes 95% Confidence Intervals (t-distribution)
% ===========================================================

clearvars -except SVMresults

%% ==========================================================
% Extract Fold-Level Metrics
% ===========================================================

cvBA  = [SVMresults.cv.folds.balancedAcc];
cvSe  = [SVMresults.cv.folds.sensitivity];
cvSp  = [SVMresults.cv.folds.specificity];
cvMCC = [SVMresults.cv.folds.mcc];
cvF1  = [SVMresults.cv.folds.f1];
cvAUC = [SVMresults.cv.folds.auc];

%% ==========================================================
% Basic Statistics
% ===========================================================

n = numel(cvBA);

tCrit = tinv(0.975,n-1);      % Critical t-value for 95% CI

%% ==========================================================
% Means
% ===========================================================

meanBA  = mean(cvBA);
meanSe  = mean(cvSe);
meanSp  = mean(cvSp);
meanMCC = mean(cvMCC);
meanF1  = mean(cvF1);
meanAUC = mean(cvAUC);

%% ==========================================================
% Standard Deviations
% ===========================================================

stdBA  = std(cvBA);
stdSe  = std(cvSe);
stdSp  = std(cvSp);
stdMCC = std(cvMCC);
stdF1  = std(cvF1);
stdAUC = std(cvAUC);

%% ==========================================================
% Standard Errors
% ===========================================================

seBA  = stdBA  / sqrt(n);
seSe  = stdSe  / sqrt(n);
seSp  = stdSp  / sqrt(n);
seMCC = stdMCC / sqrt(n);
seF1  = stdF1  / sqrt(n);
seAUC = stdAUC / sqrt(n);

%% ==========================================================
% 95% Confidence Intervals
% ===========================================================

CI_BA  = meanBA  + [-1 1]*tCrit*seBA;
CI_Se  = meanSe  + [-1 1]*tCrit*seSe;
CI_Sp  = meanSp  + [-1 1]*tCrit*seSp;
CI_MCC = meanMCC + [-1 1]*tCrit*seMCC;
CI_F1  = meanF1  + [-1 1]*tCrit*seF1;
CI_AUC = meanAUC + [-1 1]*tCrit*seAUC;

%% ==========================================================
% Store Results in Structure
% ===========================================================

Uncertainty.BalancedAccuracy.mean = meanBA;
Uncertainty.BalancedAccuracy.std  = stdBA;
Uncertainty.BalancedAccuracy.CI95 = CI_BA;

Uncertainty.Sensitivity.mean = meanSe;
Uncertainty.Sensitivity.std  = stdSe;
Uncertainty.Sensitivity.CI95 = CI_Se;

Uncertainty.Specificity.mean = meanSp;
Uncertainty.Specificity.std  = stdSp;
Uncertainty.Specificity.CI95 = CI_Sp;

Uncertainty.MCC.mean = meanMCC;
Uncertainty.MCC.std  = stdMCC;
Uncertainty.MCC.CI95 = CI_MCC;

Uncertainty.F1.mean = meanF1;
Uncertainty.F1.std  = stdF1;
Uncertainty.F1.CI95 = CI_F1;

Uncertainty.AUC.mean = meanAUC;
Uncertainty.AUC.std  = stdAUC;
Uncertainty.AUC.CI95 = CI_AUC;

%% ==========================================================
% Create Publication-Ready Table
% ===========================================================

Metric = {
    'Balanced Accuracy'
    'Sensitivity'
    'Specificity'
    'MCC'
    'F1 Score'
    'AUC'
    };

Mean = [
    meanBA
    meanSe
    meanSp
    meanMCC
    meanF1
    meanAUC
    ];

SD = [
    stdBA
    stdSe
    stdSp
    stdMCC
    stdF1
    stdAUC
    ];

CI_Lower = [
    CI_BA(1)
    CI_Se(1)
    CI_Sp(1)
    CI_MCC(1)
    CI_F1(1)
    CI_AUC(1)
    ];

CI_Upper = [
    CI_BA(2)
    CI_Se(2)
    CI_Sp(2)
    CI_MCC(2)
    CI_F1(2)
    CI_AUC(2)
    ];

UncertaintyTable = table( ...
    Metric,...
    Mean,...
    SD,...
    CI_Lower,...
    CI_Upper);

%% ==========================================================
% Display Results
% ===========================================================

disp(UncertaintyTable)

%% ==========================================================
% Manuscript-Ready Text Output
% ===========================================================

fprintf('\n========================================\n');
fprintf('95%% Confidence Intervals\n');
fprintf('========================================\n\n');

for i = 1:height(UncertaintyTable)

    fprintf('%s\n',UncertaintyTable.Metric{i});

    fprintf('Mean ± SD = %.4f ± %.4f\n',...
        UncertaintyTable.Mean(i),...
        UncertaintyTable.SD(i));

    fprintf('95%% CI = [%.4f, %.4f]\n\n',...
        UncertaintyTable.CI_Lower(i),...
        UncertaintyTable.CI_Upper(i));

end

%% ==========================================================
% Save Results
% ===========================================================

save('UncertaintyAnalysis.mat',...
    'Uncertainty',...
    'UncertaintyTable');

writetable(UncertaintyTable,...
    'UncertaintyAnalysis.xlsx');
