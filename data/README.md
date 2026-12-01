# Dataset

This project uses a customized subset of the TartanAir dataset for three-class environment classification:

- Nature
- Rural
- Urban

The dataset is not distributed with this repository.

## Expected Directory Structure

```text
data/
├── Training/
│   ├── Nature/
│   ├── Rural/
│   └── Urban/
├── Validation/
│   ├── Nature/
│   ├── Rural/
│   └── Urban/
└── Test/
    ├── Nature/
    ├── Rural/
    └── Urban/
```

## Usage

Place the corresponding image datasets in the directories shown above.

Run `setup.m` from the repository root before executing the training and evaluation scripts.

## Original Dataset

TartanAir – A Simulation Dataset for Visual SLAM and Related Research.

Official project website: https://theairlab.org/tartanair-dataset/

Users should comply with the applicable dataset licensing and usage requirements.

The customized dataset split used in the original experiments is not included in this repository. Therefore, reproducing the exact reported results requires access to the original split.