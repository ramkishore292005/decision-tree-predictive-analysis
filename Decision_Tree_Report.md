i# Decision Tree Construction Report

## 1. Introduction to Decision Trees

Decision trees are supervised learning algorithms used for both classification and regression tasks. They create a model that predicts target values by learning simple decision rules inferred from data features.

### Key Characteristics:
- **Interpretability**: Easy to understand and visualize
- **Non-parametric**: No assumptions about data distribution
- **Handles both numerical and categorical data**
- **Can capture non-linear relationships**

## 2. Tree Construction Process

### 2.1 Splitting Criteria

Decision trees use splitting criteria to determine the best feature and threshold for dividing data at each node.

#### Entropy (Information Gain)
- **Formula**: H(S) = -Σ(p_i * log2(p_i))
- **Range**: 0 to log2(c) where c is number of classes
- **Interpretation**: Measures randomness/impurity in dataset
- **Lower entropy = more homogeneous data**

#### Gini Index
- **Formula**: Gini(S) = 1 - Σ(p_i)²
- **Range**: 0 to 0.5 (for binary classification)
- **Interpretation**: Measures probability of misclassification
- **Lower Gini = more pure node**

### 2.2 Information Gain Calculation
Information Gain = H(parent) - Σ(|S_v|/|S| * H(S_v))

Where:
- H(parent): Entropy of parent node
- S_v: Subset of samples for value v
- |S|: Total number of samples

## 3. Overfitting and Pruning Techniques

### 3.1 Overfitting Problem
- **Cause**: Tree grows too deep, memorizing training data
- **Symptoms**: High training accuracy, poor test accuracy
- **Solution**: Pruning techniques

### 3.2 Pre-pruning (Early Stopping)
Stops tree growth during construction:

#### Parameters:
- **max_depth**: Maximum tree depth
- **min_samples_split**: Minimum samples required to split
- **min_samples_leaf**: Minimum samples in leaf node
- **max_features**: Maximum features to consider for splitting

### 3.3 Post-pruning
Removes branches after tree construction:

#### Methods:
- **Reduced Error Pruning**: Remove subtrees that don't improve validation accuracy
- **Cost Complexity Pruning**: Balance tree size and accuracy using complexity parameter

## 4. Algorithm Steps

### Classification Tree Construction:
1. **Start with root node** containing all training samples
2. **For each node**:
   - Calculate impurity (Gini/Entropy) for all possible splits
   - Choose split with highest information gain
   - Create child nodes
3. **Repeat** until stopping criteria met
4. **Assign class labels** to leaf nodes (majority class)

### Regression Tree Construction:
1. **Similar to classification** but uses MSE/MAE for splitting
2. **Leaf nodes** contain mean/median of target values
3. **Splitting criterion**: Minimize sum of squared errors

## 5. Advantages and Disadvantages

### Advantages:
- Easy to interpret and visualize
- Requires little data preparation
- Handles missing values well
- Can model non-linear relationships
- Feature selection is automatic

### Disadvantages:
- Prone to overfitting
- Unstable (small data changes can result in different trees)
- Biased toward features with more levels
- Can create overly complex trees

## 6. Best Practices

### Model Selection:
- Use cross-validation for hyperparameter tuning
- Compare different splitting criteria
- Monitor training vs validation performance

### Pruning Strategy:
- Start with unpruned tree
- Apply pre-pruning for computational efficiency
- Use post-pruning for optimal performance
- Validate pruning decisions on separate dataset

### Feature Engineering:
- Handle missing values appropriately
- Consider feature scaling for distance-based splits
- Create meaningful categorical encodings

## 7. Performance Metrics

### Classification:
- **Accuracy**: Overall correctness
- **Precision/Recall**: Class-specific performance
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve

### Regression:
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination

## 8. Conclusion

Decision trees provide an excellent balance between interpretability and predictive power. Proper application of pruning techniques is crucial for preventing overfitting and ensuring good generalization. The choice between Gini index and entropy often has minimal impact on final performance, but understanding both concepts is essential for tree-based algorithm comprehension.