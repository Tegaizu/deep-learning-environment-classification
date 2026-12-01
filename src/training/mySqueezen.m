%% Transfer Learning with SqueezeNet - TartanAir Dataset

clear
close all
clc

%% Load data

setup;

imdsTrain = imageDatastore(trainDir, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');

imdsVal = imageDatastore(valDir, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');

imdsTest = imageDatastore(testDir, ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');

classNames = categories(imdsTrain.Labels);
numClasses = numel(classNames);

%% Load pretrained SqueezeNet

netSqueeze = imagePretrainedNetwork("squeezenet",NumClasses=numClasses); %NumClasses = 3

inputSize = netSqueeze.Layers(1).InputSize;

augTrain = augmentedImageDatastore(inputSize,imdsTrain);
augVal   = augmentedImageDatastore(inputSize,imdsVal);
augTest  = augmentedImageDatastore(inputSize,imdsTest);

%% Training options

options = trainingOptions('sgdm', ...
    Shuffle="every-epoch", ...
    Metrics="accuracy", ...
    MaxEpochs=40, ...
    InitialLearnRate=0.001, ...
    ValidationData=augVal, ...
    ValidationFrequency=10, ...
    ValidationPatience=5, ...
    Plots='training-progress', ...
    ExecutionEnvironment="auto");

%% Train SqueezeNet

netSqueeze = trainnet(augTrain,netSqueeze,"crossentropy",options);

%% Evaluate on test set

[testAccSqueeze, confMatSqueeze, predSqueeze] = evaluateNet( ...
    netSqueeze, augTest, imdsTest, "SqueezeNet");

save(fullfile(modelsDir,"netSqueeze.mat"), ...
    "netSqueeze");

save(fullfile(resultsDir,"resultsSqueeze.mat"), ...
    "testAccSqueeze","confMatSqueeze","predSqueeze");