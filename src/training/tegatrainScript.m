clear
close all

setup;

dirname_train = trainDir;
dirname_val   = valDir;
dirname_test  = testDir;

imdsTrain = imageDatastore(dirname_train,...
    'IncludeSubfolders',true,...
    'LabelSource','foldernames');

imdsVal = imageDatastore(dirname_val,...
    'IncludeSubfolders',true,...
    'LabelSource','foldernames');

imdsTest = imageDatastore(dirname_test,...
    'IncludeSubfolders',true,...
    'LabelSource','foldernames');

disp("Training set:")
countEachLabel(imdsTrain)

disp("Validation set:")
countEachLabel(imdsVal)

disp("Test set:")
countEachLabel(imdsTest)

categories(imdsTrain.Labels)

figure
tiledlayout("flow");
perm = randperm(numel(imdsTrain.Files),20);
for i = 1:20
    nexttile
    imshow(imdsTrain.Files{perm(i)});
end

im = read(imdsTrain);

layers = [
imageInputLayer([300 300 3],'Normalization','rescale-zero-one') 
convolution2dLayer(3,16,'Padding','same')
batchNormalizationLayer()
reluLayer()

maxPooling2dLayer(2,'Stride',2)

convolution2dLayer(3,32,'Padding','same')
batchNormalizationLayer()
reluLayer()

maxPooling2dLayer(2,'Stride',2)

convolution2dLayer(3,64,'Padding','same')
batchNormalizationLayer()
reluLayer()

maxPooling2dLayer(2,'Stride',2)

convolution2dLayer(3,128,'Padding','same')
batchNormalizationLayer()
reluLayer()

globalAveragePooling2dLayer

fullyConnectedLayer(3)
softmaxLayer()
 %classificationLayer()

];

% imageAugmenter = imageDataAugmenter( ...
%     'RandXReflection',true,...
%     'RandXTranslation',[-10 10],...
%     'RandYTranslation',[-10 10],...
%     'RandScale',[0.9 1.1]);

inputSize = [300 300 3];

augTrain = augmentedImageDatastore(inputSize, imdsTrain);
augVal   = augmentedImageDatastore(inputSize, imdsVal);
augTest  = augmentedImageDatastore(inputSize, imdsTest);

options = trainingOptions('sgdm', ...
    Shuffle="every-epoch", ...
    Metrics="accuracy", ...
    MaxEpochs=60, ...
    InitialLearnRate=0.001, ...
    ValidationData=augVal, ...
    ValidationFrequency=10, ...
    Plots='training-progress', ...
    ValidationPatience=10, ...
    ExecutionEnvironment="auto");

netScratch = trainnet(augTrain,layers,"crossentropy",options);

[testAccScratch, confMatScratch, predScratch] = evaluateNet(netScratch, augTest, imdsTest, "Scratch CNN");