%% Transfer Learning with NASNet-Large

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

%% Load pretrained netNASNet

netNASNet = nasnetlarge;
lgraph = layerGraph(netNASNet);

numClasses = numel(categories(imdsTrain.Labels));

newLayers = [
    fullyConnectedLayer(numClasses, ...
        'Name','new_predictions', ...
        'WeightLearnRateFactor',10, ...
        'BiasLearnRateFactor',10)
    softmaxLayer('Name','new_softmax')
    classificationLayer('Name','new_classoutput')
];

lgraph = replaceLayer(lgraph,'predictions',newLayers(1));
lgraph = replaceLayer(lgraph,'predictions_softmax',newLayers(2));
lgraph = replaceLayer(lgraph,'ClassificationLayer_predictions',newLayers(3));

%% Training options
inputSize = netNASNet.Layers(1).InputSize;

augTrain = augmentedImageDatastore(inputSize,imdsTrain);
augVal   = augmentedImageDatastore(inputSize,imdsVal);
augTest  = augmentedImageDatastore(inputSize,imdsTest);

options = trainingOptions('sgdm', ...
    Shuffle="every-epoch", ...
    MaxEpochs=20, ...
    MiniBatchSize=2, ...
    InitialLearnRate=1e-4, ...
    ValidationData=augVal, ...
    ValidationFrequency=20, ...
    ValidationPatience=5, ...
    Plots='training-progress', ...
    ExecutionEnvironment="auto");

%% Train SqueezeNet

netNASNet = trainNetwork(augTrain,lgraph,options);

%% Evaluate on test set

% [testAccSqueeze, confMatSqueeze, predSqueeze] = evaluateNet( ...
%     netSqueeze, augTest, imdsTest, "SqueezeNet");
% 
% save("netSqueeze.mat","netSqueeze")
% save("resultsSqueeze.mat","testAccSqueeze","confMatSqueeze","predSqueeze")
YPredNASNet = classify(netNASNet,augTest);
YTest = imdsTest.Labels;

testAccNASNet = mean(YPredNASNet == YTest);

fprintf("NASNet-Large Test Accuracy: %.2f %%\n",testAccNASNet*100)

figure
confusionchart(YTest,YPredNASNet,'Normalization','absolute')
title("NASNet-Large - Test Confusion Matrix")
confMatNASNet = confusionmat(YTest, YPredNASNet);
save(fullfile(modelsDir,"net1NASNet.mat"), ...
    "netNASNet");

save(fullfile(resultsDir,"resultsNASNet.mat"), ...
    "testAccNASNet","confMatNASNet","YPredNASNet");
% Results = updateResultsTable("NASNet-Large",68.06,testAccNASNet*100);

