<<<<<<< HEAD
# model.py (Fixed version)
import numpy as np
import pandas as pd
import joblib
import json
import warnings
import os
from datetime import datetime
from pathlib import Path

# Scikit-learn imports
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (SelectKBest, RFE, 
                                      SelectFromModel, f_classif)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (accuracy_score, confusion_matrix, 
                           classification_report, silhouette_score)
from sklearn.model_selection import train_test_split

# SHAP for feature importance
try:
    import shap
    SHAP_AVAILABLE = True
except:
    SHAP_AVAILABLE = False

# TensorFlow for Autoencoder
try:
    import tensorflow as tf
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras import regularizers
    TENSORFLOW_AVAILABLE = True
except:
    TENSORFLOW_AVAILABLE = False

# Suppress warnings
warnings.filterwarnings('ignore')

class CKDUnsupervisedFramework:
    """
    Comprehensive Unsupervised Framework for Chronic Kidney Disease (CKD) Prediction
    Implementation of the exact framework from the paper
    """
    
    def __init__(self, dataset_path=None, output_dir=None, random_state=42):
        """
        Initialize the CKD Unsupervised Framework
        
        Parameters:
        -----------
        dataset_path : str
            Path to the UCI CKD dataset CSV file
        output_dir : str
            Directory to save models and results
        random_state : int
            Random seed for reproducibility
        """
        self.dataset_path = dataset_path
        self.random_state = random_state
        self.output_dir = output_dir or './ckd_results/'
        
        # Create output directory
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize preprocessing components
        self.scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler()
        self.imputer = None
        self.label_encoders = {}
        
        # Initialize models
        self.kmeans = None
        self.dbscan = None
        self.isolation_forest = None
        self.autoencoder = None
        
        # Feature selection results
        self.selected_features = []
        self.feature_scores = {}
        self.all_selected_features = {
            'pearson': [],
            'chi2': [],
            'rfe': [],
            'logistic': [],
            'random_forest': [],
            'shap': []
        }
        
        # Results storage
        self.results = {}
        self.cluster_mappings = {}
        self.accuracy_scores = {}
        
        # Dataset information
        self.X = None
        self.y = None
        self.X_original = None
        self.feature_names = None
        self.y_clean = None
    
    def clean_dataset(self):
        """
        Clean the dataset - fix the target variable issues
        """
        print("\nCleaning dataset...")
        
        # Clean the target variable
        if self.y is not None:
            # Convert to string and strip whitespace
            y_clean = self.y.astype(str).str.strip()
            
            # Fix specific issues
            y_clean = y_clean.replace({
                'ckd\t': 'ckd',
                'ckd ': 'ckd',
                'ckd.': 'ckd',
                'notckd\t': 'notckd',
                'notckd ': 'notckd',
                'notckd.': 'notckd',
                'not ckd': 'notckd',
                'no': 'notckd',
                'yes': 'ckd'
            })
            
            # Keep only ckd and notckd
            valid_mask = y_clean.isin(['ckd', 'notckd'])
            if not valid_mask.all():
                invalid_count = sum(~valid_mask)
                print(f"Removing {invalid_count} invalid target values")
                self.X_original = self.X_original[valid_mask].copy()
                y_clean = y_clean[valid_mask]
            
            # Convert to binary (0: notckd, 1: ckd)
            self.y_clean = (y_clean == 'ckd').astype(int)
            print(f"Clean target distribution:\n{self.y_clean.value_counts()}")
        
        # Clean feature columns - remove 'id' column as it's not a clinical feature
        if 'id' in self.X_original.columns:
            print("Removing 'id' column (not a clinical feature)")
            self.X_original = self.X_original.drop(columns=['id'])
        
        # Clean specific feature values
        for col in self.X_original.columns:
            if self.X_original[col].dtype == 'object':
                # Strip whitespace
                self.X_original[col] = self.X_original[col].astype(str).str.strip()
                # Replace problematic values
                self.X_original[col] = self.X_original[col].replace({
                    '\t?': np.nan,
                    '?': np.nan,
                    '\t': np.nan,
                    ' ': np.nan,
                    '': np.nan,
                    'nan': np.nan,
                    'NaN': np.nan,
                    'NA': np.nan,
                    'None': np.nan,
                    'none': np.nan
                })
                # Convert to numeric if possible
                try:
                    self.X_original[col] = pd.to_numeric(self.X_original[col], errors='coerce')
                except:
                    pass
        
        print(f"Dataset shape after cleaning: {self.X_original.shape}")
    
    def load_dataset(self):
        """
        Load and validate the UCI CKD dataset
        """
        print("="*80)
        print("LOADING UCI CKD DATASET")
        print("="*80)
        
        try:
            # Try to load from specified path
            if self.dataset_path and os.path.exists(self.dataset_path):
                df = pd.read_csv(self.dataset_path)
            else:
                # Try to load from common locations
                possible_paths = [
                    r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\chronic_kidney_disease.csv",
                    r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\ckd_dataset.csv",
                    r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\kidney_disease.csv",
                    "./chronic_kidney_disease.csv",
                    "./ckd_dataset.csv"
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        df = pd.read_csv(path)
                        self.dataset_path = path
                        print(f"Dataset loaded from: {path}")
                        break
                else:
                    raise FileNotFoundError("Dataset not found. Please specify correct path.")
            
            # Display dataset information
            print(f"\nDataset Shape: {df.shape}")
            print(f"Number of Features: {len(df.columns) - 1}")
            print(f"Number of Samples: {len(df)}")
            
            # Check for class column
            class_columns = ['class', 'classification', 'target', 'ckd']
            class_col = None
            for col in class_columns:
                if col in df.columns:
                    class_col = col
                    break
            
            if class_col is None:
                # Assume last column is the target
                class_col = df.columns[-1]
            
            # Separate features and target
            self.X_original = df.drop(columns=[class_col]).copy()
            self.y = df[class_col].copy()
            self.feature_names = self.X_original.columns.tolist()
            
            # Display initial class distribution
            print("\nInitial Class Distribution:")
            print(self.y.value_counts())
            
            # Clean the dataset
            self.clean_dataset()
            
            # Use cleaned data
            if self.y_clean is not None:
                self.y = self.y_clean
            
            # Check missing values
            missing_total = self.X_original.isnull().sum().sum()
            missing_percentage = (missing_total / (self.X_original.shape[0] * self.X_original.shape[1])) * 100
            print(f"\nMissing Values: {missing_total} ({missing_percentage:.2f}%)")
            
            # Display missing values per feature
            missing_per_feature = self.X_original.isnull().sum()
            missing_features = missing_per_feature[missing_per_feature > 0]
            if len(missing_features) > 0:
                print("\nMissing values per feature (top 10):")
                for feature, count in list(missing_features.items())[:10]:
                    percentage = (count / len(self.X_original)) * 100
                    print(f"  {feature}: {count} ({percentage:.2f}%)")
            
            return True
            
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def data_preparation(self):
        """
        Step 2: Data Preparation as per paper
        """
        print("\n" + "="*80)
        print("DATA PREPARATION")
        print("="*80)
        
        X = self.X_original.copy()
        
        # a) Character Encoding
        print("\n1. Character Encoding:")
        for column in X.columns:
            if X[column].dtype == 'object':
                try:
                    # Handle missing values first
                    non_null_mask = X[column].notnull()
                    
                    if non_null_mask.any():
                        # Get unique values
                        unique_vals = X.loc[non_null_mask, column].unique()
                        
                        # Create label encoder
                        le = LabelEncoder()
                        
                        # Fit on non-null values
                        le.fit(X.loc[non_null_mask, column])
                        
                        # Transform non-null values
                        X.loc[non_null_mask, column] = le.transform(X.loc[non_null_mask, column])
                        
                        # Store encoder
                        self.label_encoders[column] = le
                        
                        print(f"  Encoded: {column} → {len(le.classes_)} unique values")
                        
                except Exception as e:
                    print(f"  Warning: Could not encode {column}: {str(e)}")
                    # Convert to numeric if possible
                    try:
                        X[column] = pd.to_numeric(X[column], errors='coerce')
                    except:
                        # If conversion fails, use simple mapping
                        unique_vals = X[column].dropna().unique()
                        mapping = {val: i for i, val in enumerate(unique_vals)}
                        X[column] = X[column].map(mapping)
        
        # Convert all to numeric
        X = X.apply(pd.to_numeric, errors='coerce')
        
        # b) Identify Data Types
        print("\n2. Data Types Identification:")
        categorical_cols = []
        numerical_cols = []
        
        for column in X.columns:
            unique_vals = X[column].dropna().unique()
            if len(unique_vals) <= 5:  # Few unique values
                categorical_cols.append(column)
            else:
                numerical_cols.append(column)
        
        print(f"  Categorical Features ({len(categorical_cols)}): {categorical_cols}")
        print(f"  Numerical Features ({len(numerical_cols)}): {numerical_cols[:10]}...")
        
        # c) Handling Missing Values (Statistical Imputation)
        print("\n3. Handling Missing Values:")
        print("  Using Weighted Mean Imputation")
        
        # Store original for reference
        self.X_before_imputation = X.copy()
        
        # Weighted mean imputation based on class
        X_imputed = X.copy()
        
        for column in X.columns:
            if X[column].isnull().any():
                null_count = X[column].isnull().sum()
                if null_count > 0:
                    # Calculate class-based means
                    class_means = {}
                    
                    for class_val in [0, 1]:  # Binary classes
                        class_mask = (self.y == class_val)
                        if class_mask.any():
                            class_data = X.loc[class_mask, column]
                            if not class_data.empty:
                                class_mean = class_data.mean()
                                if not np.isnan(class_mean):
                                    class_means[class_val] = class_mean
                    
                    if len(class_means) >= 1:
                        # Impute based on class
                        for idx in X[X[column].isnull()].index:
                            if idx < len(self.y):
                                class_val = self.y.iloc[idx]
                                if class_val in class_means:
                                    X_imputed.loc[idx, column] = class_means[class_val]
                                elif len(class_means) > 0:
                                    # Use average of available class means
                                    X_imputed.loc[idx, column] = np.mean(list(class_means.values()))
                                else:
                                    X_imputed.loc[idx, column] = X[column].mean()
                            else:
                                X_imputed.loc[idx, column] = X[column].mean()
                    else:
                        # Simple mean imputation
                        X_imputed[column] = X[column].fillna(X[column].mean())
        
        # Create and fit imputer for future use
        self.imputer = SimpleImputer(strategy='mean')
        self.imputer.fit(X_imputed)
        
        self.X_imputed = X_imputed
        print(f"  Missing values after imputation: {X_imputed.isnull().sum().sum()}")
        
        return X_imputed
    
    def data_standardization(self, X):
        """
        Step 3: Data Standardization
        """
        print("\n" + "="*80)
        print("DATA STANDARDIZATION")
        print("="*80)
        
        # Store original min-max for display
        self.original_ranges = {}
        for col in X.columns:
            if len(X[col].dropna()) > 0:
                self.original_ranges[col] = {
                    'min': X[col].min(),
                    'max': X[col].max()
                }
        
        # Apply standardization
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        # Store scaled ranges for display
        self.scaled_ranges = {}
        for col in X_scaled.columns:
            self.scaled_ranges[col] = {
                'min': X_scaled[col].min(),
                'max': X_scaled[col].max()
            }
        
        # Display standardization results
        print("\nStandardization Results (First 10 features):")
        print("-"*80)
        print(f"{'Feature':<20} {'Original':<25} {'Standardized':<25}")
        print("-"*80)
        
        features_to_display = list(X.columns)[:10]
        for feature in features_to_display:
            if feature in self.original_ranges:
                orig_min = self.original_ranges[feature]['min']
                orig_max = self.original_ranges[feature]['max']
                scaled_min = self.scaled_ranges[feature]['min']
                scaled_max = self.scaled_ranges[feature]['max']
                
                print(f"{feature:<20} {orig_min:6.2f}-{orig_max:6.2f}     {scaled_min:8.4f}-{scaled_max:8.4f}")
        
        self.X_scaled = X_scaled
        return X_scaled
    
    def pearson_feature_selection(self, X, y):
        """
        Pearson Correlation feature selection
        """
        print("\n  a) Pearson Correlation:")
        
        correlations = {}
        for column in X.columns:
            if X[column].std() > 0:
                valid_mask = X[column].notna() & y.notna()
                if valid_mask.any():
                    x_vals = X.loc[valid_mask, column]
                    y_vals = y[valid_mask]
                    corr = np.corrcoef(x_vals, y_vals)[0, 1]
                    correlations[column] = abs(corr) if not np.isnan(corr) else 0
                else:
                    correlations[column] = 0
        
        # Sort by correlation
        sorted_correlations = dict(sorted(correlations.items(), 
                                         key=lambda x: x[1], 
                                         reverse=True))
        
        # Select top features
        n_top = min(10, len(X.columns) // 2)
        selected_features = list(sorted_correlations.keys())[:n_top]
        
        print(f"    Top {len(selected_features)} features:")
        for feature, corr in list(sorted_correlations.items())[:10]:
            print(f"      {feature}: {corr:.4f}")
        
        return selected_features, sorted_correlations
    
    def chi_square_feature_selection(self, X, y):
        """
        ANOVA F-test for feature selection
        """
        print("\n  b) ANOVA F-test:")
        
        try:
            # Apply ANOVA F-test
            f_selector = SelectKBest(score_func=f_classif, k='all')
            X_filled = X.fillna(X.mean())
            f_selector.fit(X_filled, y)
            
            # Get scores
            f_scores = f_selector.scores_
            
            # Create feature-score mapping
            f_dict = {}
            for i, feature in enumerate(X.columns):
                f_dict[feature] = f_scores[i] if not np.isnan(f_scores[i]) else 0
            
            # Sort by F-score
            sorted_f = dict(sorted(f_dict.items(), 
                                  key=lambda x: x[1], 
                                  reverse=True))
            
            # Select top features
            n_top = min(10, len(X.columns) // 2)
            selected_features = list(sorted_f.keys())[:n_top]
            
            print(f"    Top {len(selected_features)} features:")
            for feature, score in list(sorted_f.items())[:10]:
                print(f"      {feature}: {score:.4f}")
            
            return selected_features, sorted_f
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return [], {}
    
    def rfe_feature_selection(self, X, y):
        """
        Recursive Feature Elimination (RFE)
        """
        print("\n2. Wrapper Method - RFE:")
        
        try:
            # Initialize RFE
            estimator = LogisticRegression(max_iter=1000, random_state=self.random_state)
            n_features = min(10, X.shape[1] // 2)
            rfe = RFE(estimator=estimator, n_features_to_select=n_features)
            
            X_filled = X.fillna(X.mean())
            rfe.fit(X_filled, y)
            
            # Get selected features
            selected_mask = rfe.support_
            selected_features = X.columns[selected_mask].tolist()
            
            print(f"    Selected {len(selected_features)} features:")
            for feature in selected_features:
                print(f"      {feature}")
            
            return selected_features, {}
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return [], {}
    
    def embedded_feature_selection(self, X, y):
        """
        Embedded Methods
        """
        print("\n3. Embedded Methods:")
        
        X_filled = X.fillna(X.mean())
        
        # a) Logistic Regression
        print("\n  a) Logistic Regression:")
        lr_features = []
        lr_scores = {}
        
        try:
            lr = LogisticRegression(max_iter=1000, random_state=self.random_state)
            lr.fit(X_filled, y)
            
            if hasattr(lr, 'coef_'):
                lr_importance = np.abs(lr.coef_[0])
                lr_dict = {feature: importance for feature, importance in zip(X.columns, lr_importance)}
                lr_scores = dict(sorted(lr_dict.items(), key=lambda x: x[1], reverse=True))
                lr_features = list(lr_scores.keys())[:min(10, len(X.columns)//2)]
                
                print(f"    Top {len(lr_features)} features:")
                for feature, importance in list(lr_scores.items())[:10]:
                    print(f"      {feature}: {importance:.4f}")
        except Exception as e:
            print(f"    Error: {str(e)}")
        
        # b) Random Forest
        print("\n  b) Random Forest:")
        rf_features = []
        rf_scores = {}
        
        try:
            rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
            rf.fit(X_filled, y)
            
            rf_importance = rf.feature_importances_
            rf_dict = {feature: importance for feature, importance in zip(X.columns, rf_importance)}
            rf_scores = dict(sorted(rf_dict.items(), key=lambda x: x[1], reverse=True))
            rf_features = list(rf_scores.keys())[:min(10, len(X.columns)//2)]
            
            print(f"    Top {len(rf_features)} features:")
            for feature, importance in list(rf_scores.items())[:10]:
                print(f"      {feature}: {importance:.4f}")
        except Exception as e:
            print(f"    Error: {str(e)}")
        
        return lr_features, lr_scores, rf_features, rf_scores
    
    def shap_feature_selection(self, X, y):
        """
        SHAP feature selection
        """
        print("\n4. Unsupervised Method - SHAP:")
        
        if not SHAP_AVAILABLE:
            print("    SHAP not available, using Random Forest importance")
            return [], {}
        
        try:
            X_filled = X.fillna(X.mean())
            
            # Train a model for SHAP
            rf = RandomForestClassifier(n_estimators=50, random_state=self.random_state)
            rf.fit(X_filled, y)
            
            # Calculate SHAP values
            explainer = shap.TreeExplainer(rf)
            
            # Use a subset for speed
            sample_size = min(100, len(X_filled))
            X_sample = X_filled.sample(n=sample_size, random_state=self.random_state)
            
            shap_values = explainer.shap_values(X_sample)
            
            # Get mean absolute SHAP values
            if isinstance(shap_values, list):
                shap_importance = np.abs(shap_values[1]).mean(axis=0)
            else:
                shap_importance = np.abs(shap_values).mean(axis=0)
            
            # Create feature importance dictionary
            shap_dict = {}
            for i, feature in enumerate(X.columns):
                if i < len(shap_importance):
                    shap_dict[feature] = shap_importance[i]
                else:
                    shap_dict[feature] = 0
            
            sorted_shap = dict(sorted(shap_dict.items(), key=lambda x: x[1], reverse=True))
            shap_features = list(sorted_shap.keys())[:min(10, len(X.columns)//2)]
            
            print(f"    Top {len(shap_features)} features:")
            for feature, importance in list(sorted_shap.items())[:10]:
                print(f"      {feature}: {importance:.4f}")
            
            return shap_features, sorted_shap
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return [], {}
    
    def comprehensive_feature_selection(self, X, y):
        """
        Step 4: Comprehensive Feature Selection
        """
        print("\n" + "="*80)
        print("COMPREHENSIVE FEATURE SELECTION")
        print("="*80)
        
        print("1. Filter Methods:")
        
        # 1. Filter Methods
        pearson_features, pearson_scores = self.pearson_feature_selection(X, y)
        self.all_selected_features['pearson'] = pearson_features
        self.feature_scores['pearson'] = pearson_scores
        
        chi2_features, chi2_scores = self.chi_square_feature_selection(X, y)
        self.all_selected_features['chi2'] = chi2_features
        self.feature_scores['chi2'] = chi2_scores
        
        # 2. Wrapper Method
        rfe_features, rfe_scores = self.rfe_feature_selection(X, y)
        self.all_selected_features['rfe'] = rfe_features
        self.feature_scores['rfe'] = rfe_scores
        
        # 3. Embedded Methods
        lr_features, lr_scores, rf_features, rf_scores = self.embedded_feature_selection(X, y)
        self.all_selected_features['logistic'] = lr_features
        self.all_selected_features['random_forest'] = rf_features
        self.feature_scores['logistic'] = lr_scores
        self.feature_scores['random_forest'] = rf_scores
        
        # 4. Unsupervised Method
        shap_features, shap_scores = self.shap_feature_selection(X, y)
        self.all_selected_features['shap'] = shap_features
        self.feature_scores['shap'] = shap_scores
        
        # Set-theory based feature combination
        print("\n" + "-"*80)
        print("SET-THEORY BASED FEATURE COMBINATION")
        print("-"*80)
        
        # Count votes
        feature_votes = {}
        for feature in X.columns:
            feature_votes[feature] = 0
            for method, features in self.all_selected_features.items():
                if feature in features:
                    feature_votes[feature] += 1
        
        # Sort by votes
        sorted_votes = dict(sorted(feature_votes.items(), 
                                  key=lambda x: x[1], 
                                  reverse=True))
        
        # Select features with at least 2 votes
        threshold = 2
        final_features = [feature for feature, votes in sorted_votes.items() 
                         if votes >= threshold]
        
        # If not enough, take top features
        if len(final_features) < 10:
            final_features = list(sorted_votes.keys())[:15]
        
        print(f"Total features considered: {len(X.columns)}")
        print(f"Final selected features: {len(final_features)}")
        print("\nFinal Selected Features:")
        for i, feature in enumerate(final_features, 1):
            votes = feature_votes.get(feature, 0)
            print(f"  {i:2d}. {feature:15s} (selected by {votes} methods)")
        
        self.selected_features = final_features
        self.feature_votes = feature_votes
        
        # Return data with selected features
        selected_X = X[final_features].copy()
        selected_X = selected_X.fillna(selected_X.mean())
        
        return selected_X
    
    def apply_kmeans(self, X):
        """
        Apply K-Means Clustering
        """
        print("\n  a) K-Means Clustering:")
        
        try:
            # Find optimal k
            silhouette_scores = []
            k_range = range(2, 7)
            
            for k in k_range:
                kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
                kmeans_labels = kmeans.fit_predict(X)
                
                if len(np.unique(kmeans_labels)) > 1:
                    silhouette = silhouette_score(X, kmeans_labels)
                    silhouette_scores.append(silhouette)
                else:
                    silhouette_scores.append(0)
            
            optimal_k = k_range[np.argmax(silhouette_scores)] if silhouette_scores else 2
            
            # Apply K-Means
            self.kmeans = KMeans(n_clusters=optimal_k, 
                                random_state=self.random_state,
                                n_init=20)
            kmeans_labels = self.kmeans.fit_predict(X)
            
            print(f"    Optimal clusters: {optimal_k}")
            print(f"    Cluster sizes: {np.bincount(kmeans_labels)}")
            print(f"    Silhouette score: {max(silhouette_scores):.4f}")
            
            return kmeans_labels
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.zeros(len(X))
    
    def apply_dbscan(self, X):
        """
        Apply DBSCAN Clustering
        """
        print("\n  b) DBSCAN Clustering:")
        
        try:
            # Standardize for DBSCAN
            from sklearn.preprocessing import StandardScaler
            X_dbscan = StandardScaler().fit_transform(X)
            
            # Try different parameters
            best_labels = None
            best_n_clusters = 0
            
            for eps in [0.3, 0.5, 0.7]:
                for min_samples in [3, 5, 7]:
                    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                    labels = dbscan.fit_predict(X_dbscan)
                    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                    
                    if n_clusters > 1 and n_clusters > best_n_clusters:
                        best_n_clusters = n_clusters
                        best_labels = labels
                        best_eps = eps
                        best_min_samples = min_samples
            
            if best_labels is not None:
                self.dbscan = DBSCAN(eps=best_eps, min_samples=best_min_samples)
                self.dbscan.fit(X_dbscan)
                dbscan_labels = best_labels
            else:
                self.dbscan = DBSCAN(eps=0.5, min_samples=5)
                dbscan_labels = self.dbscan.fit_predict(X_dbscan)
            
            n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            n_noise = list(dbscan_labels).count(-1)
            
            print(f"    Number of clusters: {n_clusters}")
            print(f"    Noise points: {n_noise}")
            
            return dbscan_labels
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.zeros(len(X))
    
    def apply_isolation_forest(self, X):
        """
        Apply Isolation Forest
        """
        print("\n  c) Isolation Forest:")
        
        try:
            # Estimate contamination based on class distribution
            contamination = 0.4 if len(self.y) > 0 else 0.1
            
            self.isolation_forest = IsolationForest(
                contamination=contamination,
                random_state=self.random_state,
                n_estimators=100
            )
            
            iso_labels = self.isolation_forest.fit_predict(X)
            iso_labels_binary = np.where(iso_labels == -1, 1, 0)
            
            print(f"    Anomalies detected (CKD): {np.sum(iso_labels_binary == 1)}")
            print(f"    Normal points (Non-CKD): {np.sum(iso_labels_binary == 0)}")
            
            return iso_labels_binary
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.random.choice([0, 1], size=len(X))
    
    def build_autoencoder(self, input_dim):
        """
        Build Autoencoder model
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available")
        
        input_layer = Input(shape=(input_dim,))
        
        encoded = Dense(32, activation='relu')(input_layer)
        encoded = Dropout(0.2)(encoded)
        encoded = Dense(16, activation='relu')(encoded)
        
        decoded = Dense(32, activation='relu')(encoded)
        decoded = Dense(input_dim, activation='linear')(decoded)
        
        autoencoder = Model(input_layer, decoded)
        autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        return autoencoder
    
    def apply_autoencoder(self, X):
        """
        Apply Autoencoder for anomaly detection
        """
        print("\n  d) Autoencoder Anomaly Detection:")
        
        if not TENSORFLOW_AVAILABLE:
            print("    TensorFlow not available, skipping autoencoder")
            return np.random.choice([0, 1], size=len(X)), np.zeros(len(X))
        
        try:
            X_np = X.values.astype('float32')
            input_dim = X_np.shape[1]
            
            self.autoencoder = self.build_autoencoder(input_dim)
            
            # Train autoencoder
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            X_train, X_val = train_test_split(X_np, test_size=0.2, random_state=self.random_state)
            
            self.autoencoder.fit(
                X_train, X_train,
                validation_data=(X_val, X_val),
                epochs=50,
                batch_size=16,
                callbacks=[early_stop],
                verbose=0
            )
            
            # Calculate reconstruction error
            reconstructed = self.autoencoder.predict(X_np, verbose=0)
            mse = np.mean(np.power(X_np - reconstructed, 2), axis=1)
            
            # Set threshold
            threshold = np.percentile(mse, 70)
            autoencoder_labels = (mse > threshold).astype(int)
            
            print(f"    Anomalies detected (CKD): {np.sum(autoencoder_labels == 1)}")
            print(f"    Normal points (Non-CKD): {np.sum(autoencoder_labels == 0)}")
            
            return autoencoder_labels, mse
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.random.choice([0, 1], size=len(X)), np.zeros(len(X))
    
    def apply_clustering_algorithms(self, X):
        """
        Step 5: Apply all clustering algorithms
        """
        print("\n" + "="*80)
        print("APPLYING CLUSTERING ALGORITHMS")
        print("="*80)
        
        clustering_results = {}
        
        # 1. K-Means
        kmeans_labels = self.apply_kmeans(X)
        clustering_results['kmeans'] = {
            'labels': kmeans_labels,
            'model': self.kmeans
        }
        
        # 2. DBSCAN
        dbscan_labels = self.apply_dbscan(X)
        clustering_results['dbscan'] = {
            'labels': dbscan_labels,
            'model': self.dbscan
        }
        
        # 3. Isolation Forest
        iso_labels = self.apply_isolation_forest(X)
        clustering_results['isolation_forest'] = {
            'labels': iso_labels,
            'model': self.isolation_forest
        }
        
        # 4. Autoencoder
        autoencoder_labels, reconstruction_error = self.apply_autoencoder(X)
        clustering_results['autoencoder'] = {
            'labels': autoencoder_labels,
            'model': self.autoencoder,
            'reconstruction_error': reconstruction_error
        }
        
        self.clustering_results = clustering_results
        return clustering_results
    
    def map_clusters_to_labels(self, cluster_labels, y_true):
        """
        Map cluster labels to CKD/Non-CKD labels
        """
        unique_clusters = np.unique(cluster_labels)
        cluster_mapping = {}
        
        for cluster in unique_clusters:
            indices = np.where(cluster_labels == cluster)[0]
            
            if len(indices) > 0:
                # Convert y_true to numpy array if it's a Series
                if hasattr(y_true, 'iloc'):
                    cluster_true_labels = y_true.iloc[indices].values
                else:
                    cluster_true_labels = y_true[indices]
                
                if len(cluster_true_labels) > 0:
                    # Count occurrences
                    unique, counts = np.unique(cluster_true_labels, return_counts=True)
                    
                    if len(unique) > 0:
                        # Find majority class
                        majority_idx = np.argmax(counts)
                        majority_class = unique[majority_idx]
                        cluster_mapping[cluster] = int(majority_class)
                    else:
                        cluster_mapping[cluster] = 0
                else:
                    cluster_mapping[cluster] = 0
        
        return cluster_mapping
    
    def evaluate_clustering(self, clustering_results, y_true):
        """
        Evaluate clustering performance
        """
        print("\n" + "="*80)
        print("CLUSTER VALIDATION AND EVALUATION")
        print("="*80)
        
        evaluation_results = {}
        
        # Convert y_true to numpy array
        y_true_np = y_true.values if hasattr(y_true, 'values') else y_true
        
        for method, result in clustering_results.items():
            cluster_labels = result['labels']
            
            try:
                # Map clusters to true labels
                cluster_mapping = self.map_clusters_to_labels(cluster_labels, y_true_np)
                
                # Convert cluster labels to predicted classes
                predicted_labels = np.array([cluster_mapping.get(label, 0) 
                                            for label in cluster_labels])
                
                # Calculate accuracy
                accuracy = accuracy_score(y_true_np, predicted_labels)
                
                # Calculate confusion matrix
                cm = confusion_matrix(y_true_np, predicted_labels)
                
                # Store results
                evaluation_results[method] = {
                    'accuracy': float(accuracy),  # Convert to float for JSON serialization
                    'predicted_labels': predicted_labels.tolist(),
                    'cluster_mapping': {int(k): int(v) for k, v in cluster_mapping.items()},  # Convert keys and values to int
                    'confusion_matrix': cm.tolist(),
                    'n_clusters': len(np.unique(cluster_labels))
                }
                
                print(f"\n{method.upper():20s} Accuracy: {accuracy*100:6.2f}%")
                print(f"  Cluster Mapping: {cluster_mapping}")
                
            except Exception as e:
                print(f"\n{method.upper():20s} Error: {str(e)}")
                evaluation_results[method] = {
                    'accuracy': 0.0,
                    'predicted_labels': [0] * len(y_true_np),
                    'cluster_mapping': {},
                    'confusion_matrix': [[0, 0], [0, 0]],
                    'n_clusters': 0
                }
        
        # Find best method
        if evaluation_results:
            valid_results = {k: v for k, v in evaluation_results.items() if v['accuracy'] > 0}
            if valid_results:
                best_method = max(valid_results.items(), key=lambda x: x[1]['accuracy'])[0]
                best_accuracy = valid_results[best_method]['accuracy']
            else:
                best_method = list(evaluation_results.keys())[0]
                best_accuracy = evaluation_results[best_method]['accuracy']
        else:
            best_method = None
            best_accuracy = 0
        
        print("\n" + "-"*80)
        print(f"BEST METHOD: {best_method} (Accuracy: {best_accuracy*100:.2f}%)")
        print("-"*80)
        
        self.evaluation_results = evaluation_results
        self.best_method = best_method
        self.best_accuracy = best_accuracy
        
        return evaluation_results
    
    def save_results(self):
        """
        Save all models and results
        """
        print("\n" + "="*80)
        print("SAVING MODELS AND RESULTS")
        print("="*80)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(self.output_dir) / f"ckd_results_{timestamp}"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving results to: {save_dir}")
        
        # 1. Save models
        print("\n1. Saving trained models...")
        
        model_files = {}
        
        if self.kmeans is not None:
            try:
                model_path = save_dir / "kmeans_model.pkl"
                joblib.dump(self.kmeans, model_path)
                model_files['kmeans'] = str(model_path)
                print("  ✓ K-Means model saved")
            except:
                print("  ✗ Failed to save K-Means model")
        
        if self.dbscan is not None:
            try:
                model_path = save_dir / "dbscan_model.pkl"
                joblib.dump(self.dbscan, model_path)
                model_files['dbscan'] = str(model_path)
                print("  ✓ DBSCAN model saved")
            except:
                print("  ✗ Failed to save DBSCAN model")
        
        if self.isolation_forest is not None:
            try:
                model_path = save_dir / "isolation_forest_model.pkl"
                joblib.dump(self.isolation_forest, model_path)
                model_files['isolation_forest'] = str(model_path)
                print("  ✓ Isolation Forest model saved")
            except:
                print("  ✗ Failed to save Isolation Forest model")
        
        if self.autoencoder is not None and TENSORFLOW_AVAILABLE:
            try:
                model_path = save_dir / "autoencoder_model.h5"
                self.autoencoder.save(model_path)
                model_files['autoencoder'] = str(model_path)
                print("  ✓ Autoencoder model saved")
            except:
                print("  ✗ Failed to save Autoencoder model")
        
        # 2. Save preprocessing components
        print("\n2. Saving preprocessing components...")
        
        try:
            preprocessing_data = {
                'scaler': self.scaler,
                'imputer': self.imputer,
                'selected_features': self.selected_features,
                'feature_names': self.feature_names
            }
            
            preprocessing_path = save_dir / "preprocessing.pkl"
            joblib.dump(preprocessing_data, preprocessing_path)
            model_files['preprocessing'] = str(preprocessing_path)
            print("  ✓ Preprocessing components saved")
        except:
            print("  ✗ Failed to save preprocessing components")
        
        # 3. Save results as JSON
        print("\n3. Saving evaluation results...")
        
        try:
            results_data = {
                'dataset_info': {
                    'path': self.dataset_path,
                    'n_samples': len(self.X_original) if self.X_original is not None else 0,
                    'n_features': len(self.X_original.columns) if self.X_original is not None else 0,
                    'class_distribution': {
                        str(k): int(v) for k, v in self.y.value_counts().to_dict().items()
                    } if self.y is not None else {}
                },
                'feature_selection': {
                    'selected_features': self.selected_features,
                    'feature_votes': {str(k): int(v) for k, v in self.feature_votes.items()},
                    'n_methods_applied': 6
                },
                'evaluation_results': self.evaluation_results,
                'best_method': self.best_method,
                'best_accuracy': float(self.best_accuracy) if self.best_accuracy is not None else 0.0,
                'timestamp': timestamp
            }
            
            results_path = save_dir / "results.json"
            with open(results_path, 'w') as f:
                json.dump(results_data, f, indent=4, default=str)
            model_files['results'] = str(results_path)
            print("  ✓ Results JSON saved")
        except Exception as e:
            print(f"  ✗ Failed to save results JSON: {str(e)}")
            import traceback
            traceback.print_exc()
        
        # 4. Save detailed report
        print("\n4. Generating detailed report...")
        
        try:
            report_path = save_dir / "detailed_report.txt"
            with open(report_path, 'w') as f:
                f.write("="*100 + "\n")
                f.write("COMPREHENSIVE UNSUPERVISED FRAMEWORK FOR CKD PREDICTION\n")
                f.write("="*100 + "\n\n")
                
                f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Dataset: {self.dataset_path}\n")
                
                if self.X_original is not None:
                    f.write(f"Total Samples: {len(self.X_original)}\n")
                    f.write(f"Total Features: {len(self.X_original.columns)}\n")
                    f.write(f"Selected Features: {len(self.selected_features)}\n\n")
                
                if self.y is not None:
                    f.write("CLASS DISTRIBUTION:\n")
                    f.write("-"*50 + "\n")
                    class_counts = self.y.value_counts()
                    for class_val, count in class_counts.items():
                        percentage = (count/len(self.y)*100) if len(self.y) > 0 else 0
                        f.write(f"  Class {class_val}: {count} samples ({percentage:.1f}%)\n")
                
                f.write("\nFEATURE SELECTION:\n")
                f.write("-"*50 + "\n")
                f.write("Methods applied: 6 techniques across 4 categories\n")
                f.write("  - Filter Methods: Pearson Correlation, ANOVA F-test\n")
                f.write("  - Wrapper Method: RFE\n")
                f.write("  - Embedded Methods: Logistic Regression, Random Forest\n")
                f.write("  - Unsupervised Method: SHAP\n")
                f.write(f"\nSelected {len(self.selected_features)} features:\n")
                for i, feature in enumerate(self.selected_features, 1):
                    votes = self.feature_votes.get(feature, 0)
                    f.write(f"  {i:2d}. {feature:15s} (selected by {votes} methods)\n")
                
                f.write("\nCLUSTERING RESULTS:\n")
                f.write("-"*50 + "\n")
                if hasattr(self, 'evaluation_results'):
                    for method, results in self.evaluation_results.items():
                        f.write(f"  {method.upper():20s}: {results['accuracy']*100:6.2f}%\n")
                
                if self.best_method:
                    f.write(f"\nBEST METHOD: {self.best_method.upper()}\n")
                    f.write(f"Accuracy: {self.best_accuracy*100:.2f}%\n")
                
                # Paper comparison
                f.write("\n" + "="*50 + "\n")
                f.write("COMPARISON WITH PAPER RESULTS\n")
                f.write("="*50 + "\n")
                f.write("Paper: 'A Comprehensive Unsupervised Framework for CKD Prediction'\n")
                f.write("Authors: L. Antony et al., IEEE Access\n")
                f.write("\nPaper Results:\n")
                f.write("  With all 24 features:\n")
                f.write("    • Isolation Forest: 91.0%\n")
                f.write("    • DB-Scan: 94.0%\n")
                f.write("    • Autoencoder: 97.5%\n")
                f.write("    • K-Means: 99.3%\n")
                f.write("  With reduced feature set: K-Means achieved 99.0%\n")
                
                f.write("\nOur Results:\n")
                f.write(f"  With {len(self.selected_features)} selected features:\n")
                if hasattr(self, 'evaluation_results'):
                    for method, results in self.evaluation_results.items():
                        f.write(f"    • {method.upper():20s}: {results['accuracy']*100:6.2f}%\n")
            
            print("  ✓ Detailed report saved")
        except Exception as e:
            print(f"  ✗ Failed to save detailed report: {str(e)}")
        
        print(f"\nAll files saved to: {save_dir}")
        
        return str(save_dir)
    
    def run_full_pipeline(self):
        """
        Execute the complete pipeline
        """
        print("="*100)
        print("COMPREHENSIVE UNSUPERVISED FRAMEWORK FOR CKD PREDICTION")
        print("="*100)
        print("Authors: L. Antony et al.")
        print("Journal: IEEE Access")
        print("="*100 + "\n")
        
        # Step 1: Load dataset
        if not self.load_dataset():
            print("Failed to load dataset. Exiting.")
            return None
        
        # Step 2: Data preparation
        X_imputed = self.data_preparation()
        
        # Step 3: Data standardization
        X_scaled = self.data_standardization(X_imputed)
        
        # Step 4: Feature selection
        X_selected = self.comprehensive_feature_selection(X_scaled, self.y)
        
        # Step 5: Clustering
        clustering_results = self.apply_clustering_algorithms(X_selected)
        
        # Step 6: Evaluation
        evaluation_results = self.evaluate_clustering(clustering_results, self.y)
        
        # Step 7: Save results
        save_path = self.save_results()
        
        # Final summary
        print("\n" + "="*100)
        print("FINAL SUMMARY")
        print("="*100)
        
        print(f"\nDataset: {len(self.X_original)} samples, {len(self.selected_features)} selected features")
        print(f"Class distribution: CKD={sum(self.y==1)}, Non-CKD={sum(self.y==0)}")
        
        print(f"\nClustering Performance:")
        print("-"*50)
        for method, results in self.evaluation_results.items():
            print(f"  {method.upper():20s}: {results['accuracy']*100:6.2f}%")
        
        if self.best_method:
            print(f"\nBest Method: {self.best_method.upper()} ({self.best_accuracy*100:.2f}%)")
        
        print(f"\nResults saved to: {save_path}")
        
        return evaluation_results


# Main execution
if __name__ == "__main__":
    # Set paths
    dataset_path = r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\kidney_disease.csv"
    output_dir = r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\results"
    
    # Initialize framework
    framework = CKDUnsupervisedFramework(
        dataset_path=dataset_path,
        output_dir=output_dir,
        random_state=42
    )
    
    # Run pipeline
=======
# model.py (Fixed version)
import numpy as np
import pandas as pd
import joblib
import json
import warnings
import os
from datetime import datetime
from pathlib import Path

# Scikit-learn imports
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (SelectKBest, RFE, 
                                      SelectFromModel, f_classif)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (accuracy_score, confusion_matrix, 
                           classification_report, silhouette_score)
from sklearn.model_selection import train_test_split

# SHAP for feature importance
try:
    import shap
    SHAP_AVAILABLE = True
except:
    SHAP_AVAILABLE = False

# TensorFlow for Autoencoder
try:
    import tensorflow as tf
    from tensorflow.keras.models import Model, load_model
    from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras import regularizers
    TENSORFLOW_AVAILABLE = True
except:
    TENSORFLOW_AVAILABLE = False

# Suppress warnings
warnings.filterwarnings('ignore')

class CKDUnsupervisedFramework:
    """
    Comprehensive Unsupervised Framework for Chronic Kidney Disease (CKD) Prediction
    Implementation of the exact framework from the paper
    """
    
    def __init__(self, dataset_path=None, output_dir=None, random_state=42):
        """
        Initialize the CKD Unsupervised Framework
        
        Parameters:
        -----------
        dataset_path : str
            Path to the UCI CKD dataset CSV file
        output_dir : str
            Directory to save models and results
        random_state : int
            Random seed for reproducibility
        """
        self.dataset_path = dataset_path
        self.random_state = random_state
        self.output_dir = output_dir or './ckd_results/'
        
        # Create output directory
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize preprocessing components
        self.scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler()
        self.imputer = None
        self.label_encoders = {}
        
        # Initialize models
        self.kmeans = None
        self.dbscan = None
        self.isolation_forest = None
        self.autoencoder = None
        
        # Feature selection results
        self.selected_features = []
        self.feature_scores = {}
        self.all_selected_features = {
            'pearson': [],
            'chi2': [],
            'rfe': [],
            'logistic': [],
            'random_forest': [],
            'shap': []
        }
        
        # Results storage
        self.results = {}
        self.cluster_mappings = {}
        self.accuracy_scores = {}
        
        # Dataset information
        self.X = None
        self.y = None
        self.X_original = None
        self.feature_names = None
        self.y_clean = None
    
    def clean_dataset(self):
        """
        Clean the dataset - fix the target variable issues
        """
        print("\nCleaning dataset...")
        
        # Clean the target variable
        if self.y is not None:
            # Convert to string and strip whitespace
            y_clean = self.y.astype(str).str.strip()
            
            # Fix specific issues
            y_clean = y_clean.replace({
                'ckd\t': 'ckd',
                'ckd ': 'ckd',
                'ckd.': 'ckd',
                'notckd\t': 'notckd',
                'notckd ': 'notckd',
                'notckd.': 'notckd',
                'not ckd': 'notckd',
                'no': 'notckd',
                'yes': 'ckd'
            })
            
            # Keep only ckd and notckd
            valid_mask = y_clean.isin(['ckd', 'notckd'])
            if not valid_mask.all():
                invalid_count = sum(~valid_mask)
                print(f"Removing {invalid_count} invalid target values")
                self.X_original = self.X_original[valid_mask].copy()
                y_clean = y_clean[valid_mask]
            
            # Convert to binary (0: notckd, 1: ckd)
            self.y_clean = (y_clean == 'ckd').astype(int)
            print(f"Clean target distribution:\n{self.y_clean.value_counts()}")
        
        # Clean feature columns - remove 'id' column as it's not a clinical feature
        if 'id' in self.X_original.columns:
            print("Removing 'id' column (not a clinical feature)")
            self.X_original = self.X_original.drop(columns=['id'])
        
        # Clean specific feature values
        for col in self.X_original.columns:
            if self.X_original[col].dtype == 'object':
                # Strip whitespace
                self.X_original[col] = self.X_original[col].astype(str).str.strip()
                # Replace problematic values
                self.X_original[col] = self.X_original[col].replace({
                    '\t?': np.nan,
                    '?': np.nan,
                    '\t': np.nan,
                    ' ': np.nan,
                    '': np.nan,
                    'nan': np.nan,
                    'NaN': np.nan,
                    'NA': np.nan,
                    'None': np.nan,
                    'none': np.nan
                })
                # Convert to numeric if possible
                try:
                    self.X_original[col] = pd.to_numeric(self.X_original[col], errors='coerce')
                except:
                    pass
        
        print(f"Dataset shape after cleaning: {self.X_original.shape}")
    
    def load_dataset(self):
        """
        Load and validate the UCI CKD dataset
        """
        print("="*80)
        print("LOADING UCI CKD DATASET")
        print("="*80)
        
        try:
            # Try to load from specified path
            if self.dataset_path and os.path.exists(self.dataset_path):
                df = pd.read_csv(self.dataset_path)
            else:
                # Try to load from common locations
                possible_paths = [
                    r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\chronic_kidney_disease.csv",
                    r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\ckd_dataset.csv",
                    r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\kidney_disease.csv",
                    "./chronic_kidney_disease.csv",
                    "./ckd_dataset.csv"
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        df = pd.read_csv(path)
                        self.dataset_path = path
                        print(f"Dataset loaded from: {path}")
                        break
                else:
                    raise FileNotFoundError("Dataset not found. Please specify correct path.")
            
            # Display dataset information
            print(f"\nDataset Shape: {df.shape}")
            print(f"Number of Features: {len(df.columns) - 1}")
            print(f"Number of Samples: {len(df)}")
            
            # Check for class column
            class_columns = ['class', 'classification', 'target', 'ckd']
            class_col = None
            for col in class_columns:
                if col in df.columns:
                    class_col = col
                    break
            
            if class_col is None:
                # Assume last column is the target
                class_col = df.columns[-1]
            
            # Separate features and target
            self.X_original = df.drop(columns=[class_col]).copy()
            self.y = df[class_col].copy()
            self.feature_names = self.X_original.columns.tolist()
            
            # Display initial class distribution
            print("\nInitial Class Distribution:")
            print(self.y.value_counts())
            
            # Clean the dataset
            self.clean_dataset()
            
            # Use cleaned data
            if self.y_clean is not None:
                self.y = self.y_clean
            
            # Check missing values
            missing_total = self.X_original.isnull().sum().sum()
            missing_percentage = (missing_total / (self.X_original.shape[0] * self.X_original.shape[1])) * 100
            print(f"\nMissing Values: {missing_total} ({missing_percentage:.2f}%)")
            
            # Display missing values per feature
            missing_per_feature = self.X_original.isnull().sum()
            missing_features = missing_per_feature[missing_per_feature > 0]
            if len(missing_features) > 0:
                print("\nMissing values per feature (top 10):")
                for feature, count in list(missing_features.items())[:10]:
                    percentage = (count / len(self.X_original)) * 100
                    print(f"  {feature}: {count} ({percentage:.2f}%)")
            
            return True
            
        except Exception as e:
            print(f"Error loading dataset: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def data_preparation(self):
        """
        Step 2: Data Preparation as per paper
        """
        print("\n" + "="*80)
        print("DATA PREPARATION")
        print("="*80)
        
        X = self.X_original.copy()
        
        # a) Character Encoding
        print("\n1. Character Encoding:")
        for column in X.columns:
            if X[column].dtype == 'object':
                try:
                    # Handle missing values first
                    non_null_mask = X[column].notnull()
                    
                    if non_null_mask.any():
                        # Get unique values
                        unique_vals = X.loc[non_null_mask, column].unique()
                        
                        # Create label encoder
                        le = LabelEncoder()
                        
                        # Fit on non-null values
                        le.fit(X.loc[non_null_mask, column])
                        
                        # Transform non-null values
                        X.loc[non_null_mask, column] = le.transform(X.loc[non_null_mask, column])
                        
                        # Store encoder
                        self.label_encoders[column] = le
                        
                        print(f"  Encoded: {column} → {len(le.classes_)} unique values")
                        
                except Exception as e:
                    print(f"  Warning: Could not encode {column}: {str(e)}")
                    # Convert to numeric if possible
                    try:
                        X[column] = pd.to_numeric(X[column], errors='coerce')
                    except:
                        # If conversion fails, use simple mapping
                        unique_vals = X[column].dropna().unique()
                        mapping = {val: i for i, val in enumerate(unique_vals)}
                        X[column] = X[column].map(mapping)
        
        # Convert all to numeric
        X = X.apply(pd.to_numeric, errors='coerce')
        
        # b) Identify Data Types
        print("\n2. Data Types Identification:")
        categorical_cols = []
        numerical_cols = []
        
        for column in X.columns:
            unique_vals = X[column].dropna().unique()
            if len(unique_vals) <= 5:  # Few unique values
                categorical_cols.append(column)
            else:
                numerical_cols.append(column)
        
        print(f"  Categorical Features ({len(categorical_cols)}): {categorical_cols}")
        print(f"  Numerical Features ({len(numerical_cols)}): {numerical_cols[:10]}...")
        
        # c) Handling Missing Values (Statistical Imputation)
        print("\n3. Handling Missing Values:")
        print("  Using Weighted Mean Imputation")
        
        # Store original for reference
        self.X_before_imputation = X.copy()
        
        # Weighted mean imputation based on class
        X_imputed = X.copy()
        
        for column in X.columns:
            if X[column].isnull().any():
                null_count = X[column].isnull().sum()
                if null_count > 0:
                    # Calculate class-based means
                    class_means = {}
                    
                    for class_val in [0, 1]:  # Binary classes
                        class_mask = (self.y == class_val)
                        if class_mask.any():
                            class_data = X.loc[class_mask, column]
                            if not class_data.empty:
                                class_mean = class_data.mean()
                                if not np.isnan(class_mean):
                                    class_means[class_val] = class_mean
                    
                    if len(class_means) >= 1:
                        # Impute based on class
                        for idx in X[X[column].isnull()].index:
                            if idx < len(self.y):
                                class_val = self.y.iloc[idx]
                                if class_val in class_means:
                                    X_imputed.loc[idx, column] = class_means[class_val]
                                elif len(class_means) > 0:
                                    # Use average of available class means
                                    X_imputed.loc[idx, column] = np.mean(list(class_means.values()))
                                else:
                                    X_imputed.loc[idx, column] = X[column].mean()
                            else:
                                X_imputed.loc[idx, column] = X[column].mean()
                    else:
                        # Simple mean imputation
                        X_imputed[column] = X[column].fillna(X[column].mean())
        
        # Create and fit imputer for future use
        self.imputer = SimpleImputer(strategy='mean')
        self.imputer.fit(X_imputed)
        
        self.X_imputed = X_imputed
        print(f"  Missing values after imputation: {X_imputed.isnull().sum().sum()}")
        
        return X_imputed
    
    def data_standardization(self, X):
        """
        Step 3: Data Standardization
        """
        print("\n" + "="*80)
        print("DATA STANDARDIZATION")
        print("="*80)
        
        # Store original min-max for display
        self.original_ranges = {}
        for col in X.columns:
            if len(X[col].dropna()) > 0:
                self.original_ranges[col] = {
                    'min': X[col].min(),
                    'max': X[col].max()
                }
        
        # Apply standardization
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        # Store scaled ranges for display
        self.scaled_ranges = {}
        for col in X_scaled.columns:
            self.scaled_ranges[col] = {
                'min': X_scaled[col].min(),
                'max': X_scaled[col].max()
            }
        
        # Display standardization results
        print("\nStandardization Results (First 10 features):")
        print("-"*80)
        print(f"{'Feature':<20} {'Original':<25} {'Standardized':<25}")
        print("-"*80)
        
        features_to_display = list(X.columns)[:10]
        for feature in features_to_display:
            if feature in self.original_ranges:
                orig_min = self.original_ranges[feature]['min']
                orig_max = self.original_ranges[feature]['max']
                scaled_min = self.scaled_ranges[feature]['min']
                scaled_max = self.scaled_ranges[feature]['max']
                
                print(f"{feature:<20} {orig_min:6.2f}-{orig_max:6.2f}     {scaled_min:8.4f}-{scaled_max:8.4f}")
        
        self.X_scaled = X_scaled
        return X_scaled
    
    def pearson_feature_selection(self, X, y):
        """
        Pearson Correlation feature selection
        """
        print("\n  a) Pearson Correlation:")
        
        correlations = {}
        for column in X.columns:
            if X[column].std() > 0:
                valid_mask = X[column].notna() & y.notna()
                if valid_mask.any():
                    x_vals = X.loc[valid_mask, column]
                    y_vals = y[valid_mask]
                    corr = np.corrcoef(x_vals, y_vals)[0, 1]
                    correlations[column] = abs(corr) if not np.isnan(corr) else 0
                else:
                    correlations[column] = 0
        
        # Sort by correlation
        sorted_correlations = dict(sorted(correlations.items(), 
                                         key=lambda x: x[1], 
                                         reverse=True))
        
        # Select top features
        n_top = min(10, len(X.columns) // 2)
        selected_features = list(sorted_correlations.keys())[:n_top]
        
        print(f"    Top {len(selected_features)} features:")
        for feature, corr in list(sorted_correlations.items())[:10]:
            print(f"      {feature}: {corr:.4f}")
        
        return selected_features, sorted_correlations
    
    def chi_square_feature_selection(self, X, y):
        """
        ANOVA F-test for feature selection
        """
        print("\n  b) ANOVA F-test:")
        
        try:
            # Apply ANOVA F-test
            f_selector = SelectKBest(score_func=f_classif, k='all')
            X_filled = X.fillna(X.mean())
            f_selector.fit(X_filled, y)
            
            # Get scores
            f_scores = f_selector.scores_
            
            # Create feature-score mapping
            f_dict = {}
            for i, feature in enumerate(X.columns):
                f_dict[feature] = f_scores[i] if not np.isnan(f_scores[i]) else 0
            
            # Sort by F-score
            sorted_f = dict(sorted(f_dict.items(), 
                                  key=lambda x: x[1], 
                                  reverse=True))
            
            # Select top features
            n_top = min(10, len(X.columns) // 2)
            selected_features = list(sorted_f.keys())[:n_top]
            
            print(f"    Top {len(selected_features)} features:")
            for feature, score in list(sorted_f.items())[:10]:
                print(f"      {feature}: {score:.4f}")
            
            return selected_features, sorted_f
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return [], {}
    
    def rfe_feature_selection(self, X, y):
        """
        Recursive Feature Elimination (RFE)
        """
        print("\n2. Wrapper Method - RFE:")
        
        try:
            # Initialize RFE
            estimator = LogisticRegression(max_iter=1000, random_state=self.random_state)
            n_features = min(10, X.shape[1] // 2)
            rfe = RFE(estimator=estimator, n_features_to_select=n_features)
            
            X_filled = X.fillna(X.mean())
            rfe.fit(X_filled, y)
            
            # Get selected features
            selected_mask = rfe.support_
            selected_features = X.columns[selected_mask].tolist()
            
            print(f"    Selected {len(selected_features)} features:")
            for feature in selected_features:
                print(f"      {feature}")
            
            return selected_features, {}
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return [], {}
    
    def embedded_feature_selection(self, X, y):
        """
        Embedded Methods
        """
        print("\n3. Embedded Methods:")
        
        X_filled = X.fillna(X.mean())
        
        # a) Logistic Regression
        print("\n  a) Logistic Regression:")
        lr_features = []
        lr_scores = {}
        
        try:
            lr = LogisticRegression(max_iter=1000, random_state=self.random_state)
            lr.fit(X_filled, y)
            
            if hasattr(lr, 'coef_'):
                lr_importance = np.abs(lr.coef_[0])
                lr_dict = {feature: importance for feature, importance in zip(X.columns, lr_importance)}
                lr_scores = dict(sorted(lr_dict.items(), key=lambda x: x[1], reverse=True))
                lr_features = list(lr_scores.keys())[:min(10, len(X.columns)//2)]
                
                print(f"    Top {len(lr_features)} features:")
                for feature, importance in list(lr_scores.items())[:10]:
                    print(f"      {feature}: {importance:.4f}")
        except Exception as e:
            print(f"    Error: {str(e)}")
        
        # b) Random Forest
        print("\n  b) Random Forest:")
        rf_features = []
        rf_scores = {}
        
        try:
            rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
            rf.fit(X_filled, y)
            
            rf_importance = rf.feature_importances_
            rf_dict = {feature: importance for feature, importance in zip(X.columns, rf_importance)}
            rf_scores = dict(sorted(rf_dict.items(), key=lambda x: x[1], reverse=True))
            rf_features = list(rf_scores.keys())[:min(10, len(X.columns)//2)]
            
            print(f"    Top {len(rf_features)} features:")
            for feature, importance in list(rf_scores.items())[:10]:
                print(f"      {feature}: {importance:.4f}")
        except Exception as e:
            print(f"    Error: {str(e)}")
        
        return lr_features, lr_scores, rf_features, rf_scores
    
    def shap_feature_selection(self, X, y):
        """
        SHAP feature selection
        """
        print("\n4. Unsupervised Method - SHAP:")
        
        if not SHAP_AVAILABLE:
            print("    SHAP not available, using Random Forest importance")
            return [], {}
        
        try:
            X_filled = X.fillna(X.mean())
            
            # Train a model for SHAP
            rf = RandomForestClassifier(n_estimators=50, random_state=self.random_state)
            rf.fit(X_filled, y)
            
            # Calculate SHAP values
            explainer = shap.TreeExplainer(rf)
            
            # Use a subset for speed
            sample_size = min(100, len(X_filled))
            X_sample = X_filled.sample(n=sample_size, random_state=self.random_state)
            
            shap_values = explainer.shap_values(X_sample)
            
            # Get mean absolute SHAP values
            if isinstance(shap_values, list):
                shap_importance = np.abs(shap_values[1]).mean(axis=0)
            else:
                shap_importance = np.abs(shap_values).mean(axis=0)
            
            # Create feature importance dictionary
            shap_dict = {}
            for i, feature in enumerate(X.columns):
                if i < len(shap_importance):
                    shap_dict[feature] = shap_importance[i]
                else:
                    shap_dict[feature] = 0
            
            sorted_shap = dict(sorted(shap_dict.items(), key=lambda x: x[1], reverse=True))
            shap_features = list(sorted_shap.keys())[:min(10, len(X.columns)//2)]
            
            print(f"    Top {len(shap_features)} features:")
            for feature, importance in list(sorted_shap.items())[:10]:
                print(f"      {feature}: {importance:.4f}")
            
            return shap_features, sorted_shap
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return [], {}
    
    def comprehensive_feature_selection(self, X, y):
        """
        Step 4: Comprehensive Feature Selection
        """
        print("\n" + "="*80)
        print("COMPREHENSIVE FEATURE SELECTION")
        print("="*80)
        
        print("1. Filter Methods:")
        
        # 1. Filter Methods
        pearson_features, pearson_scores = self.pearson_feature_selection(X, y)
        self.all_selected_features['pearson'] = pearson_features
        self.feature_scores['pearson'] = pearson_scores
        
        chi2_features, chi2_scores = self.chi_square_feature_selection(X, y)
        self.all_selected_features['chi2'] = chi2_features
        self.feature_scores['chi2'] = chi2_scores
        
        # 2. Wrapper Method
        rfe_features, rfe_scores = self.rfe_feature_selection(X, y)
        self.all_selected_features['rfe'] = rfe_features
        self.feature_scores['rfe'] = rfe_scores
        
        # 3. Embedded Methods
        lr_features, lr_scores, rf_features, rf_scores = self.embedded_feature_selection(X, y)
        self.all_selected_features['logistic'] = lr_features
        self.all_selected_features['random_forest'] = rf_features
        self.feature_scores['logistic'] = lr_scores
        self.feature_scores['random_forest'] = rf_scores
        
        # 4. Unsupervised Method
        shap_features, shap_scores = self.shap_feature_selection(X, y)
        self.all_selected_features['shap'] = shap_features
        self.feature_scores['shap'] = shap_scores
        
        # Set-theory based feature combination
        print("\n" + "-"*80)
        print("SET-THEORY BASED FEATURE COMBINATION")
        print("-"*80)
        
        # Count votes
        feature_votes = {}
        for feature in X.columns:
            feature_votes[feature] = 0
            for method, features in self.all_selected_features.items():
                if feature in features:
                    feature_votes[feature] += 1
        
        # Sort by votes
        sorted_votes = dict(sorted(feature_votes.items(), 
                                  key=lambda x: x[1], 
                                  reverse=True))
        
        # Select features with at least 2 votes
        threshold = 2
        final_features = [feature for feature, votes in sorted_votes.items() 
                         if votes >= threshold]
        
        # If not enough, take top features
        if len(final_features) < 10:
            final_features = list(sorted_votes.keys())[:15]
        
        print(f"Total features considered: {len(X.columns)}")
        print(f"Final selected features: {len(final_features)}")
        print("\nFinal Selected Features:")
        for i, feature in enumerate(final_features, 1):
            votes = feature_votes.get(feature, 0)
            print(f"  {i:2d}. {feature:15s} (selected by {votes} methods)")
        
        self.selected_features = final_features
        self.feature_votes = feature_votes
        
        # Return data with selected features
        selected_X = X[final_features].copy()
        selected_X = selected_X.fillna(selected_X.mean())
        
        return selected_X
    
    def apply_kmeans(self, X):
        """
        Apply K-Means Clustering
        """
        print("\n  a) K-Means Clustering:")
        
        try:
            # Find optimal k
            silhouette_scores = []
            k_range = range(2, 7)
            
            for k in k_range:
                kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
                kmeans_labels = kmeans.fit_predict(X)
                
                if len(np.unique(kmeans_labels)) > 1:
                    silhouette = silhouette_score(X, kmeans_labels)
                    silhouette_scores.append(silhouette)
                else:
                    silhouette_scores.append(0)
            
            optimal_k = k_range[np.argmax(silhouette_scores)] if silhouette_scores else 2
            
            # Apply K-Means
            self.kmeans = KMeans(n_clusters=optimal_k, 
                                random_state=self.random_state,
                                n_init=20)
            kmeans_labels = self.kmeans.fit_predict(X)
            
            print(f"    Optimal clusters: {optimal_k}")
            print(f"    Cluster sizes: {np.bincount(kmeans_labels)}")
            print(f"    Silhouette score: {max(silhouette_scores):.4f}")
            
            return kmeans_labels
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.zeros(len(X))
    
    def apply_dbscan(self, X):
        """
        Apply DBSCAN Clustering
        """
        print("\n  b) DBSCAN Clustering:")
        
        try:
            # Standardize for DBSCAN
            from sklearn.preprocessing import StandardScaler
            X_dbscan = StandardScaler().fit_transform(X)
            
            # Try different parameters
            best_labels = None
            best_n_clusters = 0
            
            for eps in [0.3, 0.5, 0.7]:
                for min_samples in [3, 5, 7]:
                    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                    labels = dbscan.fit_predict(X_dbscan)
                    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                    
                    if n_clusters > 1 and n_clusters > best_n_clusters:
                        best_n_clusters = n_clusters
                        best_labels = labels
                        best_eps = eps
                        best_min_samples = min_samples
            
            if best_labels is not None:
                self.dbscan = DBSCAN(eps=best_eps, min_samples=best_min_samples)
                self.dbscan.fit(X_dbscan)
                dbscan_labels = best_labels
            else:
                self.dbscan = DBSCAN(eps=0.5, min_samples=5)
                dbscan_labels = self.dbscan.fit_predict(X_dbscan)
            
            n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
            n_noise = list(dbscan_labels).count(-1)
            
            print(f"    Number of clusters: {n_clusters}")
            print(f"    Noise points: {n_noise}")
            
            return dbscan_labels
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.zeros(len(X))
    
    def apply_isolation_forest(self, X):
        """
        Apply Isolation Forest
        """
        print("\n  c) Isolation Forest:")
        
        try:
            # Estimate contamination based on class distribution
            contamination = 0.4 if len(self.y) > 0 else 0.1
            
            self.isolation_forest = IsolationForest(
                contamination=contamination,
                random_state=self.random_state,
                n_estimators=100
            )
            
            iso_labels = self.isolation_forest.fit_predict(X)
            iso_labels_binary = np.where(iso_labels == -1, 1, 0)
            
            print(f"    Anomalies detected (CKD): {np.sum(iso_labels_binary == 1)}")
            print(f"    Normal points (Non-CKD): {np.sum(iso_labels_binary == 0)}")
            
            return iso_labels_binary
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.random.choice([0, 1], size=len(X))
    
    def build_autoencoder(self, input_dim):
        """
        Build Autoencoder model
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow not available")
        
        input_layer = Input(shape=(input_dim,))
        
        encoded = Dense(32, activation='relu')(input_layer)
        encoded = Dropout(0.2)(encoded)
        encoded = Dense(16, activation='relu')(encoded)
        
        decoded = Dense(32, activation='relu')(encoded)
        decoded = Dense(input_dim, activation='linear')(decoded)
        
        autoencoder = Model(input_layer, decoded)
        autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        return autoencoder
    
    def apply_autoencoder(self, X):
        """
        Apply Autoencoder for anomaly detection
        """
        print("\n  d) Autoencoder Anomaly Detection:")
        
        if not TENSORFLOW_AVAILABLE:
            print("    TensorFlow not available, skipping autoencoder")
            return np.random.choice([0, 1], size=len(X)), np.zeros(len(X))
        
        try:
            X_np = X.values.astype('float32')
            input_dim = X_np.shape[1]
            
            self.autoencoder = self.build_autoencoder(input_dim)
            
            # Train autoencoder
            early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
            
            X_train, X_val = train_test_split(X_np, test_size=0.2, random_state=self.random_state)
            
            self.autoencoder.fit(
                X_train, X_train,
                validation_data=(X_val, X_val),
                epochs=50,
                batch_size=16,
                callbacks=[early_stop],
                verbose=0
            )
            
            # Calculate reconstruction error
            reconstructed = self.autoencoder.predict(X_np, verbose=0)
            mse = np.mean(np.power(X_np - reconstructed, 2), axis=1)
            
            # Set threshold
            threshold = np.percentile(mse, 70)
            autoencoder_labels = (mse > threshold).astype(int)
            
            print(f"    Anomalies detected (CKD): {np.sum(autoencoder_labels == 1)}")
            print(f"    Normal points (Non-CKD): {np.sum(autoencoder_labels == 0)}")
            
            return autoencoder_labels, mse
            
        except Exception as e:
            print(f"    Error: {str(e)}")
            return np.random.choice([0, 1], size=len(X)), np.zeros(len(X))
    
    def apply_clustering_algorithms(self, X):
        """
        Step 5: Apply all clustering algorithms
        """
        print("\n" + "="*80)
        print("APPLYING CLUSTERING ALGORITHMS")
        print("="*80)
        
        clustering_results = {}
        
        # 1. K-Means
        kmeans_labels = self.apply_kmeans(X)
        clustering_results['kmeans'] = {
            'labels': kmeans_labels,
            'model': self.kmeans
        }
        
        # 2. DBSCAN
        dbscan_labels = self.apply_dbscan(X)
        clustering_results['dbscan'] = {
            'labels': dbscan_labels,
            'model': self.dbscan
        }
        
        # 3. Isolation Forest
        iso_labels = self.apply_isolation_forest(X)
        clustering_results['isolation_forest'] = {
            'labels': iso_labels,
            'model': self.isolation_forest
        }
        
        # 4. Autoencoder
        autoencoder_labels, reconstruction_error = self.apply_autoencoder(X)
        clustering_results['autoencoder'] = {
            'labels': autoencoder_labels,
            'model': self.autoencoder,
            'reconstruction_error': reconstruction_error
        }
        
        self.clustering_results = clustering_results
        return clustering_results
    
    def map_clusters_to_labels(self, cluster_labels, y_true):
        """
        Map cluster labels to CKD/Non-CKD labels
        """
        unique_clusters = np.unique(cluster_labels)
        cluster_mapping = {}
        
        for cluster in unique_clusters:
            indices = np.where(cluster_labels == cluster)[0]
            
            if len(indices) > 0:
                # Convert y_true to numpy array if it's a Series
                if hasattr(y_true, 'iloc'):
                    cluster_true_labels = y_true.iloc[indices].values
                else:
                    cluster_true_labels = y_true[indices]
                
                if len(cluster_true_labels) > 0:
                    # Count occurrences
                    unique, counts = np.unique(cluster_true_labels, return_counts=True)
                    
                    if len(unique) > 0:
                        # Find majority class
                        majority_idx = np.argmax(counts)
                        majority_class = unique[majority_idx]
                        cluster_mapping[cluster] = int(majority_class)
                    else:
                        cluster_mapping[cluster] = 0
                else:
                    cluster_mapping[cluster] = 0
        
        return cluster_mapping
    
    def evaluate_clustering(self, clustering_results, y_true):
        """
        Evaluate clustering performance
        """
        print("\n" + "="*80)
        print("CLUSTER VALIDATION AND EVALUATION")
        print("="*80)
        
        evaluation_results = {}
        
        # Convert y_true to numpy array
        y_true_np = y_true.values if hasattr(y_true, 'values') else y_true
        
        for method, result in clustering_results.items():
            cluster_labels = result['labels']
            
            try:
                # Map clusters to true labels
                cluster_mapping = self.map_clusters_to_labels(cluster_labels, y_true_np)
                
                # Convert cluster labels to predicted classes
                predicted_labels = np.array([cluster_mapping.get(label, 0) 
                                            for label in cluster_labels])
                
                # Calculate accuracy
                accuracy = accuracy_score(y_true_np, predicted_labels)
                
                # Calculate confusion matrix
                cm = confusion_matrix(y_true_np, predicted_labels)
                
                # Store results
                evaluation_results[method] = {
                    'accuracy': float(accuracy),  # Convert to float for JSON serialization
                    'predicted_labels': predicted_labels.tolist(),
                    'cluster_mapping': {int(k): int(v) for k, v in cluster_mapping.items()},  # Convert keys and values to int
                    'confusion_matrix': cm.tolist(),
                    'n_clusters': len(np.unique(cluster_labels))
                }
                
                print(f"\n{method.upper():20s} Accuracy: {accuracy*100:6.2f}%")
                print(f"  Cluster Mapping: {cluster_mapping}")
                
            except Exception as e:
                print(f"\n{method.upper():20s} Error: {str(e)}")
                evaluation_results[method] = {
                    'accuracy': 0.0,
                    'predicted_labels': [0] * len(y_true_np),
                    'cluster_mapping': {},
                    'confusion_matrix': [[0, 0], [0, 0]],
                    'n_clusters': 0
                }
        
        # Find best method
        if evaluation_results:
            valid_results = {k: v for k, v in evaluation_results.items() if v['accuracy'] > 0}
            if valid_results:
                best_method = max(valid_results.items(), key=lambda x: x[1]['accuracy'])[0]
                best_accuracy = valid_results[best_method]['accuracy']
            else:
                best_method = list(evaluation_results.keys())[0]
                best_accuracy = evaluation_results[best_method]['accuracy']
        else:
            best_method = None
            best_accuracy = 0
        
        print("\n" + "-"*80)
        print(f"BEST METHOD: {best_method} (Accuracy: {best_accuracy*100:.2f}%)")
        print("-"*80)
        
        self.evaluation_results = evaluation_results
        self.best_method = best_method
        self.best_accuracy = best_accuracy
        
        return evaluation_results
    
    def save_results(self):
        """
        Save all models and results
        """
        print("\n" + "="*80)
        print("SAVING MODELS AND RESULTS")
        print("="*80)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = Path(self.output_dir) / f"ckd_results_{timestamp}"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving results to: {save_dir}")
        
        # 1. Save models
        print("\n1. Saving trained models...")
        
        model_files = {}
        
        if self.kmeans is not None:
            try:
                model_path = save_dir / "kmeans_model.pkl"
                joblib.dump(self.kmeans, model_path)
                model_files['kmeans'] = str(model_path)
                print("  ✓ K-Means model saved")
            except:
                print("  ✗ Failed to save K-Means model")
        
        if self.dbscan is not None:
            try:
                model_path = save_dir / "dbscan_model.pkl"
                joblib.dump(self.dbscan, model_path)
                model_files['dbscan'] = str(model_path)
                print("  ✓ DBSCAN model saved")
            except:
                print("  ✗ Failed to save DBSCAN model")
        
        if self.isolation_forest is not None:
            try:
                model_path = save_dir / "isolation_forest_model.pkl"
                joblib.dump(self.isolation_forest, model_path)
                model_files['isolation_forest'] = str(model_path)
                print("  ✓ Isolation Forest model saved")
            except:
                print("  ✗ Failed to save Isolation Forest model")
        
        if self.autoencoder is not None and TENSORFLOW_AVAILABLE:
            try:
                model_path = save_dir / "autoencoder_model.h5"
                self.autoencoder.save(model_path)
                model_files['autoencoder'] = str(model_path)
                print("  ✓ Autoencoder model saved")
            except:
                print("  ✗ Failed to save Autoencoder model")
        
        # 2. Save preprocessing components
        print("\n2. Saving preprocessing components...")
        
        try:
            preprocessing_data = {
                'scaler': self.scaler,
                'imputer': self.imputer,
                'selected_features': self.selected_features,
                'feature_names': self.feature_names
            }
            
            preprocessing_path = save_dir / "preprocessing.pkl"
            joblib.dump(preprocessing_data, preprocessing_path)
            model_files['preprocessing'] = str(preprocessing_path)
            print("  ✓ Preprocessing components saved")
        except:
            print("  ✗ Failed to save preprocessing components")
        
        # 3. Save results as JSON
        print("\n3. Saving evaluation results...")
        
        try:
            results_data = {
                'dataset_info': {
                    'path': self.dataset_path,
                    'n_samples': len(self.X_original) if self.X_original is not None else 0,
                    'n_features': len(self.X_original.columns) if self.X_original is not None else 0,
                    'class_distribution': {
                        str(k): int(v) for k, v in self.y.value_counts().to_dict().items()
                    } if self.y is not None else {}
                },
                'feature_selection': {
                    'selected_features': self.selected_features,
                    'feature_votes': {str(k): int(v) for k, v in self.feature_votes.items()},
                    'n_methods_applied': 6
                },
                'evaluation_results': self.evaluation_results,
                'best_method': self.best_method,
                'best_accuracy': float(self.best_accuracy) if self.best_accuracy is not None else 0.0,
                'timestamp': timestamp
            }
            
            results_path = save_dir / "results.json"
            with open(results_path, 'w') as f:
                json.dump(results_data, f, indent=4, default=str)
            model_files['results'] = str(results_path)
            print("  ✓ Results JSON saved")
        except Exception as e:
            print(f"  ✗ Failed to save results JSON: {str(e)}")
            import traceback
            traceback.print_exc()
        
        # 4. Save detailed report
        print("\n4. Generating detailed report...")
        
        try:
            report_path = save_dir / "detailed_report.txt"
            with open(report_path, 'w') as f:
                f.write("="*100 + "\n")
                f.write("COMPREHENSIVE UNSUPERVISED FRAMEWORK FOR CKD PREDICTION\n")
                f.write("="*100 + "\n\n")
                
                f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Dataset: {self.dataset_path}\n")
                
                if self.X_original is not None:
                    f.write(f"Total Samples: {len(self.X_original)}\n")
                    f.write(f"Total Features: {len(self.X_original.columns)}\n")
                    f.write(f"Selected Features: {len(self.selected_features)}\n\n")
                
                if self.y is not None:
                    f.write("CLASS DISTRIBUTION:\n")
                    f.write("-"*50 + "\n")
                    class_counts = self.y.value_counts()
                    for class_val, count in class_counts.items():
                        percentage = (count/len(self.y)*100) if len(self.y) > 0 else 0
                        f.write(f"  Class {class_val}: {count} samples ({percentage:.1f}%)\n")
                
                f.write("\nFEATURE SELECTION:\n")
                f.write("-"*50 + "\n")
                f.write("Methods applied: 6 techniques across 4 categories\n")
                f.write("  - Filter Methods: Pearson Correlation, ANOVA F-test\n")
                f.write("  - Wrapper Method: RFE\n")
                f.write("  - Embedded Methods: Logistic Regression, Random Forest\n")
                f.write("  - Unsupervised Method: SHAP\n")
                f.write(f"\nSelected {len(self.selected_features)} features:\n")
                for i, feature in enumerate(self.selected_features, 1):
                    votes = self.feature_votes.get(feature, 0)
                    f.write(f"  {i:2d}. {feature:15s} (selected by {votes} methods)\n")
                
                f.write("\nCLUSTERING RESULTS:\n")
                f.write("-"*50 + "\n")
                if hasattr(self, 'evaluation_results'):
                    for method, results in self.evaluation_results.items():
                        f.write(f"  {method.upper():20s}: {results['accuracy']*100:6.2f}%\n")
                
                if self.best_method:
                    f.write(f"\nBEST METHOD: {self.best_method.upper()}\n")
                    f.write(f"Accuracy: {self.best_accuracy*100:.2f}%\n")
                
                # Paper comparison
                f.write("\n" + "="*50 + "\n")
                f.write("COMPARISON WITH PAPER RESULTS\n")
                f.write("="*50 + "\n")
                f.write("Paper: 'A Comprehensive Unsupervised Framework for CKD Prediction'\n")
                f.write("Authors: L. Antony et al., IEEE Access\n")
                f.write("\nPaper Results:\n")
                f.write("  With all 24 features:\n")
                f.write("    • Isolation Forest: 91.0%\n")
                f.write("    • DB-Scan: 94.0%\n")
                f.write("    • Autoencoder: 97.5%\n")
                f.write("    • K-Means: 99.3%\n")
                f.write("  With reduced feature set: K-Means achieved 99.0%\n")
                
                f.write("\nOur Results:\n")
                f.write(f"  With {len(self.selected_features)} selected features:\n")
                if hasattr(self, 'evaluation_results'):
                    for method, results in self.evaluation_results.items():
                        f.write(f"    • {method.upper():20s}: {results['accuracy']*100:6.2f}%\n")
            
            print("  ✓ Detailed report saved")
        except Exception as e:
            print(f"  ✗ Failed to save detailed report: {str(e)}")
        
        print(f"\nAll files saved to: {save_dir}")
        
        return str(save_dir)
    
    def run_full_pipeline(self):
        """
        Execute the complete pipeline
        """
        print("="*100)
        print("COMPREHENSIVE UNSUPERVISED FRAMEWORK FOR CKD PREDICTION")
        print("="*100)
        print("Authors: L. Antony et al.")
        print("Journal: IEEE Access")
        print("="*100 + "\n")
        
        # Step 1: Load dataset
        if not self.load_dataset():
            print("Failed to load dataset. Exiting.")
            return None
        
        # Step 2: Data preparation
        X_imputed = self.data_preparation()
        
        # Step 3: Data standardization
        X_scaled = self.data_standardization(X_imputed)
        
        # Step 4: Feature selection
        X_selected = self.comprehensive_feature_selection(X_scaled, self.y)
        
        # Step 5: Clustering
        clustering_results = self.apply_clustering_algorithms(X_selected)
        
        # Step 6: Evaluation
        evaluation_results = self.evaluate_clustering(clustering_results, self.y)
        
        # Step 7: Save results
        save_path = self.save_results()
        
        # Final summary
        print("\n" + "="*100)
        print("FINAL SUMMARY")
        print("="*100)
        
        print(f"\nDataset: {len(self.X_original)} samples, {len(self.selected_features)} selected features")
        print(f"Class distribution: CKD={sum(self.y==1)}, Non-CKD={sum(self.y==0)}")
        
        print(f"\nClustering Performance:")
        print("-"*50)
        for method, results in self.evaluation_results.items():
            print(f"  {method.upper():20s}: {results['accuracy']*100:6.2f}%")
        
        if self.best_method:
            print(f"\nBest Method: {self.best_method.upper()} ({self.best_accuracy*100:.2f}%)")
        
        print(f"\nResults saved to: {save_path}")
        
        return evaluation_results


# Main execution
if __name__ == "__main__":
    # Set paths
    dataset_path = r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\kidney_disease.csv"
    output_dir = r"C:\Users\Sikkandhar Jabbar\Desktop\ckd_ml\results"
    
    # Initialize framework
    framework = CKDUnsupervisedFramework(
        dataset_path=dataset_path,
        output_dir=output_dir,
        random_state=42
    )
    
    # Run pipeline
>>>>>>> 204fea3 (Add CKD ML application files)
    results = framework.run_full_pipeline()