%% ==========================================================
% Bootstrap Uncertainty Analysis
%
% Computes 95% Bootstrap Confidence Intervals for:
%   - Accuracy
%   - Balanced Accuracy
%   - Sensitivity
%   - Specificity
%   - Precision
%   - F1 Score
%   - MCC
%   - AUC
%
% Input:
%   SVMresults.test.predictions
%
% Author: Muhammad Kashan Siddiqui
% ===========================================================

clearvars -except SVMresults
clc

%% ==========================================================
% Extract Test Predictions
% ===========================================================

T = SVMresults.test.predictions;

yTrue  = T.TrueLabel;
yPred  = T.PredictedLabel;
scores = T.Score;

N = numel(yTrue);

fprintf('\n');
fprintf('Test samples: %d\n',N);

%% ==========================================================
% Bootstrap Parameters
% ===========================================================

nBoot = 1000;

rng(42);          % Reproducibility

fprintf('Bootstrap iterations: %d\n\n',nBoot);

%% ==========================================================
% Original Test Metrics
% ===========================================================

Orig.Accuracy        = SVMresults.test.accuracy;
Orig.BalancedAcc     = SVMresults.test.balancedAcc;
Orig.Sensitivity     = SVMresults.test.sensitivity;
Orig.Specificity     = SVMresults.test.specificity;
Orig.Precision       = SVMresults.test.precision;
Orig.F1              = SVMresults.test.f1;
Orig.MCC             = SVMresults.test.mcc;
Orig.AUC             = SVMresults.test.auc;

%% ==========================================================
% Storage
% ===========================================================

Acc_boot = nan(nBoot,1);
Bal_boot = nan(nBoot,1);
Se_boot  = nan(nBoot,1);
Sp_boot  = nan(nBoot,1);
Pr_boot  = nan(nBoot,1);
F1_boot  = nan(nBoot,1);
MCC_boot = nan(nBoot,1);
AUC_boot = nan(nBoot,1);

%% ==========================================================
% Bootstrap Loop
% ===========================================================

for b = 1:nBoot

    % --------------------------------------------
    % Resample With Replacement
    % --------------------------------------------

    idx = randsample(N,N,true);

    yt = yTrue(idx);
    yp = yPred(idx);
    sc = scores(idx);

    % --------------------------------------------
    % Confusion Matrix
    % --------------------------------------------

    TP = sum(yt==1  & yp==1);
    TN = sum(yt==-1 & yp==-1);
    FP = sum(yt==-1 & yp==1);
    FN = sum(yt==1  & yp==-1);

    % --------------------------------------------
    % Accuracy
    % --------------------------------------------

    Acc_boot(b) = (TP+TN)/(TP+TN+FP+FN);

    % --------------------------------------------
    % Sensitivity
    % --------------------------------------------

    if TP+FN > 0
        Se_boot(b) = TP/(TP+FN);
    end

    % --------------------------------------------
    % Specificity
    % --------------------------------------------

    if TN+FP > 0
        Sp_boot(b) = TN/(TN+FP);
    end

    % --------------------------------------------
    % Balanced Accuracy
    % --------------------------------------------

    if ~isnan(Se_boot(b)) && ~isnan(Sp_boot(b))

        Bal_boot(b) = ...
            (Se_boot(b)+Sp_boot(b))/2;

    end

    % --------------------------------------------
    % Precision
    % --------------------------------------------

    if TP+FP > 0

        Pr_boot(b) = TP/(TP+FP);

    end

    % --------------------------------------------
    % F1 Score
    % --------------------------------------------

    if ~isnan(Pr_boot(b)) && ...
       ~isnan(Se_boot(b)) && ...
       (Pr_boot(b)+Se_boot(b))>0

        F1_boot(b) = ...
            2*(Pr_boot(b)*Se_boot(b))/ ...
            (Pr_boot(b)+Se_boot(b));

    end

    % --------------------------------------------
    % MCC
    % --------------------------------------------

    denom = sqrt( ...
        (TP+FP)* ...
        (TP+FN)* ...
        (TN+FP)* ...
        (TN+FN));

    if denom > 0

        MCC_boot(b) = ...
            ((TP*TN)-(FP*FN))/denom;

    end

    % --------------------------------------------
    % AUC
    % --------------------------------------------

    try

        [~,~,~,AUC_boot(b)] = ...
            perfcurve(yt,sc,1);

    catch

        AUC_boot(b) = NaN;

    end

end

%% ==========================================================
% Remove NaNs
% ===========================================================

Acc_boot = Acc_boot(~isnan(Acc_boot));
Bal_boot = Bal_boot(~isnan(Bal_boot));
Se_boot  = Se_boot(~isnan(Se_boot));
Sp_boot  = Sp_boot(~isnan(Sp_boot));
Pr_boot  = Pr_boot(~isnan(Pr_boot));
F1_boot  = F1_boot(~isnan(F1_boot));
MCC_boot = MCC_boot(~isnan(MCC_boot));
AUC_boot = AUC_boot(~isnan(AUC_boot));

%% ==========================================================
% Bootstrap Confidence Intervals
% ===========================================================

CI.Accuracy    = prctile(Acc_boot,[2.5 97.5]);

CI.BalAcc      = prctile(Bal_boot,[2.5 97.5]);

CI.Sensitivity = prctile(Se_boot,[2.5 97.5]);

CI.Specificity = prctile(Sp_boot,[2.5 97.5]);

CI.Precision   = prctile(Pr_boot,[2.5 97.5]);

CI.F1          = prctile(F1_boot,[2.5 97.5]);

CI.MCC         = prctile(MCC_boot,[2.5 97.5]);

CI.AUC         = prctile(AUC_boot,[2.5 97.5]);

%% ==========================================================
% Build Results Table
% ===========================================================

Metric = {
    'Accuracy'
    'Balanced Accuracy'
    'Sensitivity'
    'Specificity'
    'Precision'
    'F1 Score'
    'MCC'
    'AUC'
    };

Value = [
    Orig.Accuracy
    Orig.BalancedAcc
    Orig.Sensitivity
    Orig.Specificity
    Orig.Precision
    Orig.F1
    Orig.MCC
    Orig.AUC
    ];

CI_Lower = [
    CI.Accuracy(1)
    CI.BalAcc(1)
    CI.Sensitivity(1)
    CI.Specificity(1)
    CI.Precision(1)
    CI.F1(1)
    CI.MCC(1)
    CI.AUC(1)
    ];

CI_Upper = [
    CI.Accuracy(2)
    CI.BalAcc(2)
    CI.Sensitivity(2)
    CI.Specificity(2)
    CI.Precision(2)
    CI.F1(2)
    CI.MCC(2)
    CI.AUC(2)
    ];

BootstrapTable = table( ...
    Metric,...
    Value,...
    CI_Lower,...
    CI_Upper);

%% ==========================================================
% Display Results
% ===========================================================

disp(BootstrapTable)

%% ==========================================================
% Manuscript-Ready Output
% ===========================================================

fprintf('\n');
fprintf('======================================\n');
fprintf('BOOTSTRAP 95%% CONFIDENCE INTERVALS\n');
fprintf('======================================\n\n');

for i = 1:height(BootstrapTable)

    fprintf('%s\n', ...
        BootstrapTable.Metric{i});

    fprintf('%.4f [%.4f, %.4f]\n\n', ...
        BootstrapTable.Value(i), ...
        BootstrapTable.CI_Lower(i), ...
        BootstrapTable.CI_Upper(i));

end

%% ==========================================================
% Save Results
% ===========================================================

BootstrapResults.OriginalMetrics = Orig;
BootstrapResults.CI95 = CI;
BootstrapResults.Table = BootstrapTable;

save('BootstrapCI_Results.mat',...
    'BootstrapResults');

writetable( ...
    BootstrapTable,...
    'BootstrapCI_Results.xlsx');

fprintf('Bootstrap results saved.\n');