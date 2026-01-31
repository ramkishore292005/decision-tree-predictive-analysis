import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split, validation_curve, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import seaborn as sns

class PruningOptimizer:
    def __init__(self):
        self.model = None
        self.best_params = None
        
    def load_data(self):
        """Load dataset for pruning analysis"""
        wine = load_wine()
        self.X, self.y = wine.data, wine.target
        self.feature_names = wine.feature_names
        self.target_names = wine.target_names
        
    def split_data(self):
        """Split data into train, validation, and test sets"""
        self.X_train, self.X_temp, self.y_train, self.y_temp = train_test_split(
            self.X, self.y, test_size=0.4, random_state=42)
        self.X_val, self.X_test, self.y_val, self.y_test = train_test_split(
            self.X_temp, self.y_temp, test_size=0.5, random_state=42)
    
    def pre_pruning_analysis(self):
        """Analyze different pre-pruning parameters"""
        # Max depth analysis
        max_depths = range(1, 21)
        train_scores, val_scores = validation_curve(
            DecisionTreeClassifier(random_state=42), 
            self.X_train, self.y_train,
            param_name='max_depth', 
            param_range=max_depths,
            cv=5, scoring='accuracy'
        )
        
        plt.figure(figsize=(15, 5))
        
        # Plot max_depth analysis
        plt.subplot(1, 3, 1)
        plt.plot(max_depths, train_scores.mean(axis=1), 'o-', label='Training')
        plt.plot(max_depths, val_scores.mean(axis=1), 'o-', label='Validation')
        plt.xlabel('Max Depth')
        plt.ylabel('Accuracy')
        plt.title('Max Depth vs Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Min samples split analysis
        min_samples_splits = range(2, 21)
        train_scores2, val_scores2 = validation_curve(
            DecisionTreeClassifier(random_state=42),
            self.X_train, self.y_train,
            param_name='min_samples_split',
            param_range=min_samples_splits,
            cv=5, scoring='accuracy'
        )
        
        plt.subplot(1, 3, 2)
        plt.plot(min_samples_splits, train_scores2.mean(axis=1), 'o-', label='Training')
        plt.plot(min_samples_splits, val_scores2.mean(axis=1), 'o-', label='Validation')
        plt.xlabel('Min Samples Split')
        plt.ylabel('Accuracy')
        plt.title('Min Samples Split vs Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Min samples leaf analysis
        min_samples_leafs = range(1, 21)
        train_scores3, val_scores3 = validation_curve(
            DecisionTreeClassifier(random_state=42),
            self.X_train, self.y_train,
            param_name='min_samples_leaf',
            param_range=min_samples_leafs,
            cv=5, scoring='accuracy'
        )
        
        plt.subplot(1, 3, 3)
        plt.plot(min_samples_leafs, train_scores3.mean(axis=1), 'o-', label='Training')
        plt.plot(min_samples_leafs, val_scores3.mean(axis=1), 'o-', label='Validation')
        plt.xlabel('Min Samples Leaf')
        plt.ylabel('Accuracy')
        plt.title('Min Samples Leaf vs Accuracy')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('pre_pruning_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return max_depths, val_scores.mean(axis=1)
    
    def post_pruning_analysis(self):
        """Analyze cost complexity pruning (post-pruning)"""
        # Train full tree
        clf = DecisionTreeClassifier(random_state=42)
        clf.fit(self.X_train, self.y_train)
        
        # Get cost complexity path
        path = clf.cost_complexity_pruning_path(self.X_train, self.y_train)
        ccp_alphas, impurities = path.ccp_alphas, path.impurities
        
        # Train trees with different alpha values
        clfs = []
        for ccp_alpha in ccp_alphas:
            clf = DecisionTreeClassifier(random_state=42, ccp_alpha=ccp_alpha)
            clf.fit(self.X_train, self.y_train)
            clfs.append(clf)
        
        # Calculate scores
        train_scores = [clf.score(self.X_train, self.y_train) for clf in clfs]
        val_scores = [clf.score(self.X_val, self.y_val) for clf in clfs]
        
        plt.figure(figsize=(12, 4))
        
        # Plot alpha vs accuracy
        plt.subplot(1, 2, 1)
        plt.plot(ccp_alphas, train_scores, marker='o', label='Training')
        plt.plot(ccp_alphas, val_scores, marker='o', label='Validation')
        plt.xlabel('Alpha (Cost Complexity Parameter)')
        plt.ylabel('Accuracy')
        plt.title('Post-pruning: Alpha vs Accuracy')
        plt.legend()
        plt.grid(True)
        
        # Plot number of nodes vs alpha
        node_counts = [clf.tree_.node_count for clf in clfs]
        plt.subplot(1, 2, 2)
        plt.plot(ccp_alphas, node_counts, marker='o')
        plt.xlabel('Alpha')
        plt.ylabel('Number of Nodes')
        plt.title('Tree Complexity vs Alpha')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('post_pruning_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find best alpha
        best_alpha_idx = np.argmax(val_scores)
        best_alpha = ccp_alphas[best_alpha_idx]
        
        print(f"Best alpha: {best_alpha:.6f}")
        print(f"Best validation accuracy: {val_scores[best_alpha_idx]:.4f}")
        
        return best_alpha, clfs[best_alpha_idx]
    
    def grid_search_optimization(self):
        """Use grid search for optimal hyperparameters"""
        param_grid = {
            'max_depth': [3, 5, 7, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion': ['gini', 'entropy']
        }
        
        grid_search = GridSearchCV(
            DecisionTreeClassifier(random_state=42),
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        self.best_params = grid_search.best_params_
        self.model = grid_search.best_estimator_
        
        print("Grid Search Results:")
        print(f"Best parameters: {self.best_params}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return grid_search
    
    def compare_models(self):
        """Compare unpruned vs optimally pruned models"""
        # Unpruned model
        unpruned = DecisionTreeClassifier(random_state=42)
        unpruned.fit(self.X_train, self.y_train)
        
        # Optimally pruned model (from grid search)
        if self.model is None:
            self.grid_search_optimization()
        
        # Evaluate on test set
        unpruned_pred = unpruned.predict(self.X_test)
        pruned_pred = self.model.predict(self.X_test)
        
        unpruned_acc = accuracy_score(self.y_test, unpruned_pred)
        pruned_acc = accuracy_score(self.y_test, pruned_pred)
        
        print("\nModel Comparison on Test Set:")
        print(f"Unpruned Tree Accuracy: {unpruned_acc:.4f}")
        print(f"Pruned Tree Accuracy: {pruned_acc:.4f}")
        print(f"Improvement: {pruned_acc - unpruned_acc:.4f}")
        
        # Tree complexity comparison
        print(f"\nTree Complexity:")
        print(f"Unpruned nodes: {unpruned.tree_.node_count}")
        print(f"Pruned nodes: {self.model.tree_.node_count}")
        print(f"Reduction: {unpruned.tree_.node_count - self.model.tree_.node_count} nodes")
        
        return unpruned_acc, pruned_acc

def main():
    """Main execution for pruning optimization"""
    optimizer = PruningOptimizer()
    
    # Load and split data
    optimizer.load_data()
    optimizer.split_data()
    
    # Pre-pruning analysis
    print("Performing pre-pruning analysis...")
    optimizer.pre_pruning_analysis()
    
    # Post-pruning analysis
    print("\nPerforming post-pruning analysis...")
    optimizer.post_pruning_analysis()
    
    # Grid search optimization
    print("\nPerforming grid search optimization...")
    optimizer.grid_search_optimization()
    
    # Compare models
    print("\nComparing models...")
    optimizer.compare_models()

if __name__ == "__main__":
    main()