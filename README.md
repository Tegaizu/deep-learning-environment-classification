# Deep Learning Environment Classification

A comparative study of deep learning architectures and classical machine learning classifiers for visual environment recognition using a customized subset of the TartanAir dataset.

## Project Overview

The objective of this project is to classify RGB images into three environmental categories:

- Nature
- Rural
- Urban

The project investigates three approaches to image classification: training a convolutional neural network from scratch, transfer learning with pretrained architectures, and deep feature extraction combined with discriminant classifiers.

## Technologies

- MATLAB
- Deep Learning Toolbox
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox
- Convolutional Neural Networks
- Transfer Learning
- MRMR Feature Selection
- Linear and Quadratic Discriminant Analysis

## Methodology

### 1. Custom CNN

A convolutional neural network was designed and trained from scratch using 300 × 300 RGB images.

The architecture consists of:

- Four convolutional blocks with 16, 32, 64 and 128 filters
- Batch normalization
- ReLU activation functions
- Max pooling
- Global average pooling
- Fully connected classification layer
- Softmax output

The model was trained using stochastic gradient descent with momentum (SGDM), validation monitoring and early stopping.

### 2. Transfer Learning

Two pretrained architectures were adapted to the three-class classification task:

- SqueezeNet
- NASNet-Large

The networks were fine-tuned and evaluated on a separate test dataset.

### 3. Deep Feature Extraction and Classical Classification

Deep feature representations were extracted from trained CNNs and used to investigate classical discriminant classifiers.

The SqueezeNet-LDA pipeline includes:

- Feature extraction from the fire9-concat layer
- Spatial feature averaging
- Feature normalization
- Minimum Redundancy Maximum Relevance (MRMR) feature ranking
- Validation-based feature selection
- Final classifier training
- Independent test-set evaluation

Additional experiments compare Linear Discriminant Analysis (LDA) and Quadratic Discriminant Analysis (QDA).

## Experimental Results

| Model | Test Accuracy |
|---|---:|
| Scratch CNN | 70.70% |
| SqueezeNet | 73.31% |
| NASNet-Large | **77.30%** |
| SqueezeNet Features + LDA | 65.47% |
| SqueezeNet Features + QDA | 72.35% |
| NASNet Features + LDA | 67.95% |
| NASNet Features + QDA | 73.04% |
![Model Performance Comparison](docs/model_comparison.png)

## Key Findings

- NASNet-Large achieved the highest reported test accuracy.
- Transfer learning improved classification performance compared with the custom CNN.
- SqueezeNet provided competitive performance with a smaller model size.
- QDA outperformed LDA for both deep feature extractors.
- Validation performance did not consistently translate into improved test performance.

## Repository Structure

- src/training/ — CNN training and transfer learning scripts
- src/classification/ — Deep feature extraction and discriminant classification
- src/functions/ — Evaluation and results management utilities
- models/ — Directory for trained networks
- results/ — Experimental results and performance comparisons
- data/ — Dataset configuration and instructions
- docs/ — Additional project documentation
- setup.m — Project path configuration

## Getting Started

### Requirements

- MATLAB with support for trainnet and imagePretrainedNetwork
- Deep Learning Toolbox
- Image Processing Toolbox
- Statistics and Machine Learning Toolbox
- Pretrained model support packages for SqueezeNet and NASNet-Large

GPU acceleration is recommended for network training.

### Running the Project

1. Clone the repository.
2. Open the repository root in MATLAB.
3. Configure the dataset according to data/README.md.
4. Execute setup.m.
5. Run the desired training or classification script.

The original NASNet-Large checkpoint is not distributed with this repository due to its file size.

## Reproducibility and Limitations

The original customized dataset is not included in this repository. The reported results correspond to the original experimental dataset splits.

Exact reproducibility depends on dataset availability, network initialization, software versions and training configuration.

The repository has been reorganized for portfolio presentation. Full end-to-end execution of the reorganized scripts has not yet been verified.

## Future Improvements

- Automated experiment configuration
- Reproducible random seed management
- Hyperparameter optimization
- Additional data augmentation
- Automated performance visualization
- Model inference interface
- Deployment using an inference API

## Author

Izu Oghenetega

Mechatronics Engineering MSc Candidate