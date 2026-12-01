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

%% Load trained NASNet-Large

load(fullfile(modelsDir,"net1NASNet.mat"), ...
    "netNASNet");

inputSize = netNASNet.Layers(1).InputSize;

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

%% Normalize using training set

[featTrainNorm,mu,sd] = normalize(featTrain);
sd(sd==0) = 1;

featValNorm  = (featVal-mu)./sd;
featTestNorm = (featTest-mu)./sd;

%% MRMR ranking

idx = fscmrmr(featTrainNorm,imdsTrain.Labels);

featureNumbers = 10:10:300;

%% LDA validation search

valAccuracyLDA = zeros(size(featureNumbers));

for k = 1:length(featureNumbers)

    m = featureNumbers(k);
    selected = idx(1:m);

    Mdl = fitcdiscr( ...
        featTrainNorm(:,selected), ...
        imdsTrain.Labels, ...
        'DiscrimType','linear');

    YPred = predict(Mdl,featValNorm(:,selected));
    valAccuracyLDA(k) = mean(YPred == imdsVal.Labels);

end

[bestAccLDA,bestIdxLDA] = max(valAccuracyLDA);
bestNumFeaturesLDA = featureNumbers(bestIdxLDA);

fprintf("NASNet LDA best features = %d\n",bestNumFeaturesLDA);
fprintf("NASNet LDA validation accuracy = %.2f %%\n",bestAccLDA*100);

figure
plot(featureNumbers,valAccuracyLDA*100,'-o','LineWidth',2)
grid on
xlabel('Number of selected features')
ylabel('Validation Accuracy (%)')
title('NASNet Features + LDA + MRMR')

%% Final LDA model

featTrainFinalRaw = [featTrain; featVal];
YTrainFinal = [imdsTrain.Labels; imdsVal.Labels];

[featTrainFinal,muFinal,sdFinal] = normalize(featTrainFinalRaw);
sdFinal(sdFinal==0) = 1;

featTestFinal = (featTest-muFinal)./sdFinal;

idxFinal = fscmrmr(featTrainFinal,YTrainFinal);
selectedLDA = idxFinal(1:bestNumFeaturesLDA);

MdlLDA_NASNet = fitcdiscr( ...
    featTrainFinal(:,selectedLDA), ...
    YTrainFinal, ...
    'DiscrimType','linear');

YPredLDA_NASNet = predict(MdlLDA_NASNet,featTestFinal(:,selectedLDA));

testAccLDA_NASNet = mean(YPredLDA_NASNet == imdsTest.Labels);

fprintf("NASNet Features + LDA Test Accuracy = %.2f %%\n",testAccLDA_NASNet*100);

confMatNASLDA = confusionmat(imdsTest.Labels,YPredLDA_NASNet);

figure
confusionchart(imdsTest.Labels,YPredLDA_NASNet,'Normalization','absolute')
title("NASNet Features + LDA")

%% QDA validation search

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

[bestAccQDA,bestIdxQDA] = max(valAccuracyQDA);
bestNumFeaturesQDA = featureNumbers(bestIdxQDA);

fprintf("NASNet QDA best features = %d\n",bestNumFeaturesQDA);
fprintf("NASNet QDA validation accuracy = %.2f %%\n",bestAccQDA*100);

figure
plot(featureNumbers,valAccuracyQDA*100,'-o','LineWidth',2)
grid on
xlabel('Number of selected features')
ylabel('Validation Accuracy (%)')
title('NASNet Features + QDA + MRMR')

%% Final QDA model

selectedQDA = idxFinal(1:bestNumFeaturesQDA);

MdlQDA_NASNet = fitcdiscr( ...
    featTrainFinal(:,selectedQDA), ...
    YTrainFinal, ...
    'DiscrimType','pseudoquadratic');

YPredQDA_NASNet = predict(MdlQDA_NASNet,featTestFinal(:,selectedQDA));

testAccQDA_NASNet = mean(YPredQDA_NASNet == imdsTest.Labels);

fprintf("NASNet Features + QDA Test Accuracy = %.2f %%\n",testAccQDA_NASNet*100);

confMatNASQDA = confusionmat(imdsTest.Labels,YPredQDA_NASNet);

figure
confusionchart(imdsTest.Labels,YPredQDA_NASNet,'Normalization','absolute')
title("NASNet Features + QDA")

%% Save results
save(fullfile(resultsDir,"resultsNASNetFeatures.mat"),

Results = updateResultsTable("NASNet Features + LDA",bestAccLDA*100,testAccLDA_NASNet*100);
Results = updateResultsTable("NASNet Features + QDA",bestAccQDA*100,testAccQDA_NASNet*100);