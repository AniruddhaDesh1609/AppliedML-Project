# Residual Learning, Depth, and Optimization on CIFAR-10

This repository is a master's-level Applied Machine Learning course project inspired by **Deep Residual Learning for Image Recognition**. The project studies more than a simple accuracy gap between a plain CNN and a ResNet-style model. Its central goal is to test whether increasing depth alone helps on CIFAR-10, or whether residual connections are needed to make deeper models train effectively.

The project is organized around one main notebook:

`notebook/resnet_cifar10_project.ipynb`

No pretrained models are used, and no architecture is imported from `torchvision.models` or any other model library. All networks are implemented manually in student-style PyTorch code.

## Project Motivation

The original ResNet paper argues that deeper plain networks can suffer from degradation: adding layers does not automatically improve optimization or accuracy, and may even make training harder. Residual learning addresses this with shortcut connections that let the network learn `F(x)` and return `F(x) + x`.

This project recreates that question at CIFAR-10 scale with a practical local training budget.

## Research Questions

1. Does increasing depth alone improve performance on CIFAR-10?
2. What happens when a plain CNN becomes deeper without shortcut connections?
3. Do residual connections improve optimization stability or convergence speed?
4. Does residual learning improve final validation and test performance over a depth-matched plain network?

## Methodology

The notebook performs the full workflow end to end:

- downloads CIFAR-10 automatically
- creates a stratified train/validation split from the official training set
- applies standard normalization and light data augmentation
- implements and trains multiple manually built architectures
- tracks loss, accuracy, gradient norms, parameter counts, and training time
- evaluates best checkpoints on the untouched official test set
- saves comparison tables, plots, confusion matrices, reports, and prediction examples
- powers a Streamlit app that reads saved outputs only

## Models Implemented

- `Shallow Plain CNN`
  - a compact baseline with standard convolutional stages
- `Deep Plain CNN`
  - a deeper plain network with stage structure matched to the residual model, but without shortcuts
- `ResNet-style CNN`
  - a manually implemented residual architecture for CIFAR-10
- optional `Deeper ResNet-style CNN`
  - available in the notebook for extended experiments if compute budget allows

## Evaluation and Analysis

The notebook produces:

- train loss vs epoch
- validation loss vs epoch
- train accuracy vs epoch
- validation accuracy vs epoch
- gradient norm curves
- parameter count comparison
- training time comparison
- validation and test comparison tables
- confusion matrix for each model
- per-class accuracy comparison
- misclassification distribution by true class
- classification report for each model
- confidence distribution
- correct and misclassified prediction grids

## Folder Structure

```text
.
├── data/
├── notebook/
│   └── resnet_cifar10_project.ipynb
├── src/
│   ├── app_helpers.py
│   ├── eval_utils.py
│   ├── models.py
│   ├── plotting_utils.py
│   └── train_utils.py
├── saved_models/
├── results/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
├── streamlit_app/
│   └── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

From the project directory:

```bash
cd "/Users/aniruddha/Courses/2nd. Semester /Applied ML/Project/Code"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Notebook

Start Jupyter:

```bash
jupyter notebook
```

Open:

```text
notebook/resnet_cifar10_project.ipynb
```

Run all cells from top to bottom. The notebook downloads CIFAR-10 automatically, trains the configured models from scratch, saves checkpoints into `saved_models/`, and writes all metrics and plots into `results/`.

Important notebook toggles near the top:

- `EPOCHS`
- `RUN_EXTRA_RESIDUAL`
- `REUSE_EXISTING_ARTIFACTS`

For a quick smoke run, reduce `EPOCHS`. For a stronger final report, keep the default or increase it on a GPU-capable machine.

## Launch Streamlit

After the notebook has generated artifacts:

```bash
streamlit run streamlit_app/app.py
```

The app does not retrain models. It reads saved plots, saved metrics, and saved checkpoints only.

## Streamlit Demo Features

- project objective and research questions
- dataset summary
- model-design table
- live prediction on built-in CIFAR-10 samples
- optional custom image upload
- multi-model side-by-side prediction comparison
- comparison tables and major plots
- confusion matrices and evaluation plots
- prediction example grids
- key findings and final takeaway

## Key Findings

The notebook writes findings into:

- `results/metrics/model_comparison.csv`
- `results/metrics/interpretation.md`
- `results/metrics/project_narrative.json`
- `results/metrics/final_summary.json`

These files are derived from actual notebook outputs. No metrics or plots should be treated as valid unless they were produced by running the notebook.

## Limitations

- CIFAR-10 is much smaller than the ImageNet setting used in the original ResNet paper.
- The project uses student-scale training budgets and moderate model sizes.
- Results depend on one run unless the notebook is repeated across multiple random seeds.

## Future Work

- repeat the study across several seeds and summarize variance
- run a wider residual depth sweep
- add stronger regularization and calibration analysis
- compare shortcut variants or bottleneck residual blocks
