%% Project Setup
% Deep Learning Environment Classification

projectRoot = fileparts(mfilename('fullpath'));

% Configure MATLAB search paths
addpath(fullfile(projectRoot, 'src', 'training'));
addpath(fullfile(projectRoot, 'src', 'classification'));
addpath(fullfile(projectRoot, 'src', 'functions'));
addpath(fullfile(projectRoot, 'models'));

% Define project directories
dataDir = fullfile(projectRoot, 'data');
modelsDir = fullfile(projectRoot, 'models');
resultsDir = fullfile(projectRoot, 'results');

% Define dataset directories
trainDir = fullfile(dataDir, 'Training');
valDir = fullfile(dataDir, 'Validation');
testDir = fullfile(dataDir, 'Test');

fprintf('Project paths configured successfully.\n');
fprintf('Project root: %s\n', projectRoot);

% Check dataset availability
if ~isfolder(trainDir) || ...
   ~isfolder(valDir) || ...
   ~isfolder(testDir)

    warning(['Dataset folders are missing. ', ...
        'See data/README.md for instructions.']);
end
