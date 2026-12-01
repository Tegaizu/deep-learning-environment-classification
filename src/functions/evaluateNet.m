function [testAccuracy, confMat, predictedLabels] = evaluateNet(net, augTest, imdsTest, modelName)

    % True labels
    trueLabels = imdsTest.Labels;

    % Predict class scores
    scores = minibatchpredict(net, augTest);

    % Convert scores to class labels
    classNames = categories(trueLabels);
    [~,idx] = max(scores,[],2);
    predictedLabels = categorical(classNames(idx));

    % Accuracy
    testAccuracy = mean(predictedLabels == trueLabels);

    % Confusion matrix
    confMat = confusionmat(trueLabels, predictedLabels);

    % Print result
    fprintf("\n%s Test Accuracy: %.2f %%\n", modelName, testAccuracy*100);
    disp("Confusion Matrix:");
    disp(array2table(confMat, ...
        'VariableNames', classNames, ...
        'RowNames', classNames));

    % Plot confusion matrix - counts, not percentages
    figure;
    confusionchart(trueLabels, predictedLabels, ...
        'Normalization','absolute');
    title(modelName + " - Test Confusion Matrix");

end

