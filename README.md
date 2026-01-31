# Decision Tree Predictive Analysis Project

## Overview
This project implements comprehensive decision tree analysis for both classification and regression tasks, including entropy/Gini index comparison, pruning techniques, and visualization.

## Project Structure
```
├── decision_tree_project.py      # Main implementation
├── pruning_optimization.py       # Pruning analysis and optimization
├── Decision_Tree_Report.md       # Comprehensive theory report
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## Features
- **Classification & Regression**: Complete implementation for both tasks
- **Splitting Criteria**: Comparison of Gini index vs Entropy
- **Pruning Techniques**: Pre-pruning and post-pruning methods
- **Visualization**: Tree structure and feature importance plots
- **Model Optimization**: Grid search and cross-validation

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### Run Main Analysis
```python
python decision_tree_project.py
```

### Run Pruning Optimization
```python
python pruning_optimization.py
```

## Deliverables

### 1. Decision Tree Construction Report
- **File**: `Decision_Tree_Report.md`
- **Content**: Theory, entropy/Gini concepts, algorithms

### 2. Model Implementation
- **File**: `decision_tree_project.py`
- **Features**: 
  - Classification (Iris dataset)
  - Regression (Boston Housing dataset)
  - Training and testing pipelines

### 3. Model Optimization
- **File**: `pruning_optimization.py`
- **Features**:
  - Pre-pruning parameter analysis
  - Post-pruning (cost complexity)
  - Grid search optimization

### 4. Visualization & Feature Importance
- **Outputs**:
  - `decision_tree_classification.png`
  - `decision_tree_regression.png`
  - `feature_importance.png`
  - `pre_pruning_analysis.png`
  - `post_pruning_analysis.png`

## Key Results
- Entropy vs Gini comparison
- Optimal pruning parameters
- Feature importance rankings
- Model performance metrics

## Datasets Used
- **Iris**: Classification (4 features, 3 classes)
- **Boston Housing**: Regression (13 features)
- **Wine**: Pruning analysis (13 features, 3 classes)

## Performance Metrics
- **Classification**: Accuracy, Precision, Recall, F1-score
- **Regression**: MSE, RMSE, R²