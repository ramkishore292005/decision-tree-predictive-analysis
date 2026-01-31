import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report
import seaborn as sns

class DecisionTreeAnalysis:
    def __init__(self):
        self.clf_model = None
        self.reg_model = None
        
    def load_data(self):
        """Load datasets for classification and regression"""
        # Classification dataset
        iris = load_iris()
        self.X_clf, self.y_clf = iris.data, iris.target
        self.feature_names_clf = iris.feature_names
        self.target_names_clf = iris.target_names
        
        # Regression dataset
        california = fetch_california_housing()
        self.X_reg, self.y_reg = california.data, california.target
        self.feature_names_reg = california.feature_names
        
    def split_data(self):
        """Split data into training and testing sets"""
        self.X_train_clf, self.X_test_clf, self.y_train_clf, self.y_test_clf = train_test_split(
            self.X_clf, self.y_clf, test_size=0.3, random_state=42)
        
        self.X_train_reg, self.X_test_reg, self.y_train_reg, self.y_test_reg = train_test_split(
            self.X_reg, self.y_reg, test_size=0.3, random_state=42)
    
    def train_classification_tree(self, criterion='gini', max_depth=None, min_samples_split=2):
        """Train decision tree for classification"""
        self.clf_model = DecisionTreeClassifier(
            criterion=criterion, 
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        self.clf_model.fit(self.X_train_clf, self.y_train_clf)
        
    def train_regression_tree(self, max_depth=None, min_samples_split=2):
        """Train decision tree for regression"""
        self.reg_model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        self.reg_model.fit(self.X_train_reg, self.y_train_reg)
    
    def evaluate_classification(self):
        """Evaluate classification model"""
        y_pred = self.clf_model.predict(self.X_test_clf)
        accuracy = accuracy_score(self.y_test_clf, y_pred)
        
        print("Classification Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_test_clf, y_pred, target_names=self.target_names_clf))
        
        return accuracy
    
    def evaluate_regression(self):
        """Evaluate regression model"""
        y_pred = self.reg_model.predict(self.X_test_reg)
        mse = mean_squared_error(self.y_test_reg, y_pred)
        rmse = np.sqrt(mse)
        
        print("Regression Results:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        
        return mse
    
    def compare_splitting_criteria(self):
        """Compare Gini vs Entropy for classification"""
        criteria = ['gini', 'entropy']
        results = {}
        
        for criterion in criteria:
            model = DecisionTreeClassifier(criterion=criterion, random_state=42)
            scores = cross_val_score(model, self.X_clf, self.y_clf, cv=5)
            results[criterion] = scores.mean()
            
        print("Splitting Criteria Comparison:")
        for criterion, score in results.items():
            print(f"{criterion.capitalize()}: {score:.4f}")
            
        return results
    
    def pruning_analysis(self):
        """Analyze effect of pruning parameters"""
        max_depths = [None, 10, 5, 3, 2]
        min_samples_splits = [2, 5, 10, 20]
        
        print("Pruning Analysis - Classification:")
        print("Max Depth Analysis:")
        for depth in max_depths:
            model = DecisionTreeClassifier(max_depth=depth, random_state=42)
            scores = cross_val_score(model, self.X_clf, self.y_clf, cv=5)
            print(f"Max Depth {depth}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        print("\nMin Samples Split Analysis:")
        for min_split in min_samples_splits:
            model = DecisionTreeClassifier(min_samples_split=min_split, random_state=42)
            scores = cross_val_score(model, self.X_clf, self.y_clf, cv=5)
            print(f"Min Samples Split {min_split}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    def visualize_tree(self, model_type='classification', max_depth=3):
        """Visualize decision tree"""
        plt.figure(figsize=(15, 10))
        
        if model_type == 'classification':
            if self.clf_model is None:
                self.train_classification_tree(max_depth=max_depth)
            plot_tree(self.clf_model, 
                     feature_names=self.feature_names_clf,
                     class_names=self.target_names_clf,
                     filled=True, rounded=True, fontsize=10)
            plt.title("Decision Tree - Classification (Iris Dataset)")
        else:
            if self.reg_model is None:
                self.train_regression_tree(max_depth=max_depth)
            plot_tree(self.reg_model,
                     feature_names=self.feature_names_reg,
                     filled=True, rounded=True, fontsize=8)
            plt.title("Decision Tree - Regression (California Housing Dataset)")
        
        plt.tight_layout()
        plt.savefig(f'decision_tree_{model_type}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def feature_importance_analysis(self):
        """Analyze and visualize feature importance"""
        if self.clf_model is None:
            self.train_classification_tree()
        if self.reg_model is None:
            self.train_regression_tree()
        
        # Classification feature importance
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        importance_clf = self.clf_model.feature_importances_
        indices_clf = np.argsort(importance_clf)[::-1]
        plt.bar(range(len(importance_clf)), importance_clf[indices_clf])
        plt.xticks(range(len(importance_clf)), [self.feature_names_clf[i] for i in indices_clf], rotation=45)
        plt.title('Feature Importance - Classification')
        plt.ylabel('Importance')
        
        # Regression feature importance
        plt.subplot(1, 2, 2)
        importance_reg = self.reg_model.feature_importances_
        indices_reg = np.argsort(importance_reg)[::-1][:10]  # Top 10 features
        plt.bar(range(len(indices_reg)), importance_reg[indices_reg])
        plt.xticks(range(len(indices_reg)), [self.feature_names_reg[i] for i in indices_reg], rotation=45)
        plt.title('Feature Importance - Regression (Top 10)')
        plt.ylabel('Importance')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return importance_clf, importance_reg

def main():
    """Main execution function"""
    dt_analysis = DecisionTreeAnalysis()
    
    # Load and split data
    dt_analysis.load_data()
    dt_analysis.split_data()
    
    # Compare splitting criteria
    dt_analysis.compare_splitting_criteria()
    
    # Train models
    dt_analysis.train_classification_tree(criterion='gini')
    dt_analysis.train_regression_tree()
    
    # Evaluate models
    dt_analysis.evaluate_classification()
    dt_analysis.evaluate_regression()
    
    # Pruning analysis
    dt_analysis.pruning_analysis()
    
    # Visualizations
    dt_analysis.visualize_tree('classification')
    dt_analysis.visualize_tree('regression')
    
    # Feature importance
    dt_analysis.feature_importance_analysis()

if __name__ == "__main__":
    main()