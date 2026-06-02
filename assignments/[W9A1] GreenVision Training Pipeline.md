## Overview
Implement the complete training pipeline for GreenVision — from data loading through model fine-tuning to MLflow model registry. Your trained model must be registered as Production and ready to serve.

Repository structure and fine-tuning strategy are yours to design and justify.

GreenVision Training Pipeline Hints.docxDownload GreenVision Training Pipeline Hints.docx

## Instructions
# Part 1 — Data loading and preprocessing
Implement a data pipeline that loads PlantVillage and prepares it for training.

Requirements:

Train/val split that preserves class distribution across all classes
Two separate transform pipelines: training (with augmentation) and validation (deterministic only)
ImageNet normalization applied consistently: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
Class names extracted and preserved in the order your model expects
DataLoaders return batches shaped [batch_size, 3, 224, 224]
Document in your implementation guide: split strategy, which augmentations you're using and why, how you're ensuring validation has no randomness.

# Part 2 — Model architecture
Load EfficientNet-B0 with pre-trained ImageNet weights and modify it for 39-class classification.

Requirements:

Replace the original 1000-class ImageNet head with a 39-class head
Support your chosen fine-tuning strategy (ability to freeze/unfreeze layers as needed)
Forward pass: input [batch, 3, 224, 224] → output [batch, 39]
Document in your implementation guide: how you're replacing the head, which parts of the network you plan to train, and how you'll verify freezing worked if you use it.

# Part 3 — Fine-tuning strategy and training
Design and implement your own fine-tuning strategy for EfficientNet-B0 on PlantVillage.

Your strategy choices to make:

What to train: Freeze all features and train head only? Freeze initially then unfreeze layers? Train everything from the start?
Learning rates: What value(s) for which layers? How did you choose these?
Training duration: How many epochs? How will you know when to stop?
Optimization: Which optimizer? Any learning rate scheduling?
Requirements:

Justify your strategy in your implementation guide — explain why this approach for PlantVillage specifically
Learning rate(s) must be appropriate for layers being trained (pre-trained layers need lower lr than new layers)
Train until convergence — val loss plateaus or accuracy stops improving
Track metrics per epoch: train loss, train accuracy, val loss, val accuracy

# Part 4 — MLflow experiment tracking
Log all training experiments to MLflow with enough detail to compare runs and reproduce results.

Requirements:

Every run logged with parameters: model architecture, learning rate(s), epochs, batch size, augmentation strategy
Metrics logged per epoch for training curves
Model saved as MLflow artifact using mlflow.pytorch.log_model
Class names saved as artifact in the same run as the model
Best model registered in MLflow Model Registry as "GreenVision"
Document in your implementation guide: your MLflow naming conventions, what makes a run "best," and how you're organizing experiments.

# Part 5 — Model promotion
Promote your best trained model to Production stage in MLflow Model Registry.

Verify: mlflow.pytorch.load_model("models:/GreenVision/Production") loads your model without error.

This is required for Assignment W10A1 — the serving layer loads from Production.

Learning Outcomes
Build and evaluate end-to-end machine learning pipelines that transform raw data into deployed, business-facing predictions.
Apply supervised learning algorithms, feature engineering techniques, and model evaluation methods to real-world datasets.
Design and automate production ML workflows that ingest, validate, transform, and retrain models.
Communicate model results, technical decisions, and system limitations in plain language to non-technical stakeholders.
Assess the operational risks of deployed ML systems and apply appropriate monitoring strategies.
Deliverables
Submit your aml-greenvision GitHub repository containing:

Item	Requirement
Training pipeline	Complete and runnable — data loading → training → MLflow logging → model registration
Trained model	Val accuracy >80%, registered as "GreenVision" @ Production in MLflow Registry
IMPLEMENTATION_GUIDE.md	All architecture and design decisions documented, fine-tuning strategy justified, updated with any changes made during implementation
.github/copilot-instructions.md	Complete with critical constants, conventions, and architecture notes
.github/agent.md	Guardrails defined for what Copilot Agent can/cannot do
docs/TRAINING_REPORT.md	Final val accuracy, strategy choice with reasoning, training time, one surprising finding
MLflow screenshots	(1) Val accuracy curve from best run, (2) GreenVision model @ Production in Registry


Training report template:

markdown
# GreenVision Training Report

## Results
- Final val accuracy: X.XX%
- Naive baseline (random): 2.6% (1/38 classes)
- Improvement over baseline: +X.XX percentage points

## Fine-tuning strategy
- Approach used: [describe your strategy]
- Why this strategy: [reasoning based on dataset size, accuracy goals, time constraints]
- Learning rate(s): [list all values used]
- Total epochs: N
- Training time: ~X minutes

## What changed during implementation
[Any design decisions from Assignment 8 that you revised and why]

## Most surprising finding
[One thing about training behavior, accuracy, or the dataset you didn't expect]

## Ready for Assignment 10
- Model in Production: ✓
- Class names artifact saved: ✓
- Next: Build serving layer 



## Grading Rubric
Total Points: 50
# ================================================================

CRITERION 1: Pipeline Correctness                          15 pts
# ----------------------------------------------------------------
Code runs end-to-end, model trains to >80% val accuracy,
all components work together.

  Exceeds       15.00 pts
  Mastery       11.25 pts
  Near           7.50 pts
  Below          3.75 pts
  No Evidence    0.00 pts

# ================================================================

CRITERION 2: Strategy Justification                       12.5 pts
# ----------------------------------------------------------------
Fine-tuning approach is clearly explained with reasoning,
alternatives considered, tradeoffs articulated.

  Exceeds       12.50 pts
  Mastery        9.37 pts
  Near           6.25 pts
  Below          3.12 pts
  No Evidence    0.00 pts

# ================================================================

CRITERION 3: Design Consistency                           12.5 pts
# ----------------------------------------------------------------
ImageNet normalization everywhere, class names preserved
correctly, strategy implementation matches documentation.

  Exceeds       12.50 pts
  Mastery        9.37 pts
  Near           6.25 pts
  Below          3.12 pts
  No Evidence    0.00 pts

# ================================================================

CRITERION 4: MLflow + Context Files                        10 pts
# ----------------------------------------------------------------
Experiments well-tracked, model artifacts complete,
copilot-instructions and agent.md are specific and actionable.

  Exceeds       10.00 pts
  Mastery        7.50 pts
  Near           5.00 pts
  Below          2.50 pts
  No Evidence    0.00 pts

# ================================================================
TOTAL: 50 pts