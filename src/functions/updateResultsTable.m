function Results = updateResultsTable(modelName, bestValAcc, testAcc)

   projectRoot = fileparts(fileparts( ...
    fileparts(mfilename('fullpath'))));

resultsFile = fullfile(projectRoot, ...
    'results','ResultsTable.mat');

    newRow = table( ...
        string(modelName), ...
        bestValAcc, ...
        testAcc, ...
        'VariableNames', {'Model','BestValidationAccuracy','TestAccuracy'});

    if isfile(resultsFile)
        load(resultsFile,"Results")
        Results = [Results; newRow];
    else
        Results = newRow;
    end

    save(resultsFile,"Results")

    disp("Updated Results Table:")
    disp(Results)

end