%% Load data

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

load(fullfile(modelsDir,"net1Squeeze.mat"))  % loads netSqueeze

inputSize = netSqueeze.Layers(1).InputSize;

augTrain = augmentedImageDatastore(inputSize,imdsTrain);
augVal   = augmentedImageDatastore(inputSize,imdsVal);
augTest  = augmentedImageDatastore(inputSize,imdsTest);

featLayer = "fire9-concat";
featTrain = minibatchpredict(netSqueeze, augTrain, Outputs=featLayer);
featVal   = minibatchpredict(netSqueeze, augVal, Outputs=featLayer);
featTest  = minibatchpredict(netSqueeze, augTest, Outputs=featLayer);

featTrain = squeeze(mean(featTrain,[1 2]))';
featVal   = squeeze(mean(featVal,[1 2]))';
featTest  = squeeze(mean(featTest,[1 2]))';


size(featTrain)
size(featVal)
size(featTest)

%% Normalize

[featTrainNorm,mu,sd] = normalize(featTrain);
sd(sd==0) = 1;

featValNorm  = (featVal-mu)./sd;
featTestNorm = (featTest-mu)./sd;

%% MRMR ranking

idx = fscmrmr(featTrainNorm,imdsTrain.Labels);

featureNumbers = 10:10:300;
valAccuracyQDA = zeros(size(featureNumbers));

for k = 1:length(featureNumbers)

    m = featureNumbers(k);

    selected = idx(1:m);

    Mdl = fitcdiscr( ...
        featTrainNorm(:,selected), ...
        imdsTrain.Labels, ...
        'DiscrimType','pseudoquadratic');

    YPred = predict(Mdl,featValNorm(:,selected));

    valAccuracyQDA(k) = mean(YPred == imdsVal.Labels);

end

figure
plot(featureNumbers,valAccuracyQDA*100,'-o','LineWidth',2)
grid on
xlabel('Number of selected features')
ylabel('Validation Accuracy (%)')
title('QDA + MRMR')

[bestAcc,bestIdx] = max(valAccuracyQDA);

bestNumFeatures = featureNumbers(bestIdx);

fprintf("Best number of features = %d\n",bestNumFeatures);
fprintf("Validation accuracy = %.2f %%\n",bestAcc*100);

%% Train classifier

featTrainFinalRaw = [featTrain; featVal];
YTrainFinal = [imdsTrain.Labels; imdsVal.Labels];

[featTrainFinal,muFinal,sdFinal] = normalize(featTrainFinalRaw);
sdFinal(sdFinal==0) = 1;

featTestFinal = (featTest-muFinal)./sdFinal;

selected = idx(1:bestNumFeatures);

MdlQDA = fitcdiscr( ...
    featTrainFinal(:,selected), ...
    YTrainFinal, ...
    'DiscrimType','pseudoquadratic');

YPredTest = predict(MdlQDA,featTestFinal(:,selected));

testAccQDA = mean(YPredTest == imdsTest.Labels);

fprintf("Final Test Accuracy = %.2f %%\n",testAccQDA*100);

figure
confusionchart(imdsTest.Labels,YPredTest,'Normalization','absolute')
title("QDA using Deep Features")

confMatSqQDA = confusionmat(imdsTest.Labels,YPredTest);

save(fullfile(resultsDir,"resultsSqueezeQDA.mat")


Results = updateResultsTable( ...
    "SqueezeNet Features + QDA", ...
    bestAcc*100, ...
    testAccQDA*100);