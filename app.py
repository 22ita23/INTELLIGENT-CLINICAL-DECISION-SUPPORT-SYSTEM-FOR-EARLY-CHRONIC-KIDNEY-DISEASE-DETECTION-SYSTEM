<<<<<<< HEAD
# app.py - CKD Prediction Dashboard (Fully Fixed)
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Try to import tensorflow with better error handling
try:
    import tensorflow as tf
    # Suppress tensorflow warnings
    tf.get_logger().setLevel('ERROR')
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    st.warning("TensorFlow not available. Autoencoder will be disabled.")

# Page Configuration
st.set_page_config(
    page_title="CKD Prediction Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #2563EB;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .card {
        background-color: #f0f9ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .prediction-card {
        background-color: #dcfce7;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #22c55e;
    }
    .warning-card {
        background-color: #fef3c7;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #f59e0b;
    }
    .stage-card {
        background-color: #e0e7ff;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #2563EB;
    }
</style>
""", unsafe_allow_html=True)

class CKDModelManager:
    """Manager for loading and using CKD prediction models"""
    
    def __init__(self, models_dir="results"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.preprocessing = None
        self.results = None
        self.selected_features = []
        self.best_method = None
        self.best_accuracy = 0
        self.feature_names = []
        self.label_encoders = {}
        self.load_latest_model()
    
    def load_latest_model(self):
        """Load the latest trained model"""
        try:
            # Find latest model directory
            model_dirs = list(self.models_dir.glob("ckd_results_*"))
            if not model_dirs:
                st.warning("No trained models found. Please train models first.")
                return False
            
            latest_dir = max(model_dirs, key=os.path.getmtime)
            st.info(f"📁 Loading model from: {latest_dir.name}")
            
            # Load preprocessing components
            preprocessing_path = latest_dir / "preprocessing.pkl"
            if preprocessing_path.exists():
                preprocessing_data = joblib.load(preprocessing_path)
                self.preprocessing = preprocessing_data
                self.selected_features = preprocessing_data.get('selected_features', [])
                self.feature_names = preprocessing_data.get('feature_names', [])
                self.label_encoders = preprocessing_data.get('label_encoders', {})
                
                # Remove 'id' from feature_names if it exists
                if 'id' in self.feature_names:
                    self.feature_names.remove('id')
                
                st.success(f"✓ Preprocessing loaded ({len(self.feature_names)} features)")
            else:
                st.error("Preprocessing file not found")
                return False
            
            # Load models
            model_files = {
                'kmeans': latest_dir / "kmeans_model.pkl",
                'isolation_forest': latest_dir / "isolation_forest_model.pkl",
                'dbscan': latest_dir / "dbscan_model.pkl"
            }
            
            for model_name, model_path in model_files.items():
                if model_path.exists():
                    self.models[model_name] = joblib.load(model_path)
                    st.success(f"✓ {model_name} loaded")
                else:
                    st.warning(f"{model_name} model not found")
            
            # Try to load autoencoder with better error handling
            autoencoder_path = latest_dir / "autoencoder_model.h5"
            if autoencoder_path.exists() and TENSORFLOW_AVAILABLE:
                try:
                    # Try custom object scope for loading
                    with tf.keras.utils.custom_object_scope({'mse': tf.keras.losses.MeanSquaredError()}):
                        self.models['autoencoder'] = tf.keras.models.load_model(
                            autoencoder_path,
                            compile=False
                        )
                    # Recompile with simple optimizer
                    self.models['autoencoder'].compile(
                        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                        loss='mse'
                    )
                    st.success("✓ Autoencoder loaded")
                except Exception as e:
                    st.warning(f"Could not load autoencoder: {str(e)[:100]}...")
                    self.models['autoencoder'] = None
            else:
                if not TENSORFLOW_AVAILABLE:
                    st.warning("TensorFlow not available - skipping autoencoder")
                self.models['autoencoder'] = None
            
            # Load results
            results_path = latest_dir / "results.json"
            if results_path.exists():
                with open(results_path, 'r') as f:
                    self.results = json.load(f)
                
                # Extract key information
                if self.results:
                    self.best_method = self.results.get('best_method')
                    self.best_accuracy = self.results.get('best_accuracy', 0)
                    
                    # Ensure selected_features is populated
                    if not self.selected_features:
                        self.selected_features = self.results.get('feature_selection', {}).get('selected_features', [])
                    
                    # Ensure feature_names is populated
                    if not self.feature_names and 'feature_selection' in self.results:
                        feature_votes = self.results.get('feature_selection', {}).get('feature_votes', {})
                        self.feature_names = list(feature_votes.keys())
                        
                        # Remove 'id' if it exists
                        if 'id' in self.feature_names:
                            self.feature_names.remove('id')
                
                st.success("✓ Results loaded")
            else:
                st.warning("Results file not found")
            
            return True
            
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def encode_categorical_features(self, input_df):
        """Encode categorical features using saved label encoders"""
        try:
            df_encoded = input_df.copy()
            
            # Define categorical features that need encoding
            categorical_features = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
            
            for feature in categorical_features:
                if feature in df_encoded.columns:
                    # Check if values need encoding
                    if df_encoded[feature].dtype == 'object' or len(df_encoded[feature].unique()) <= 5:
                        # Try to use saved encoder
                        if feature in self.label_encoders:
                            try:
                                # Transform using saved encoder
                                df_encoded[feature] = self.label_encoders[feature].transform(
                                    df_encoded[feature].astype(str).str.lower()
                                )
                            except:
                                # Manual encoding if encoder fails
                                unique_vals = df_encoded[feature].unique()
                                if 'normal' in unique_vals or 'good' in unique_vals or 'no' in unique_vals or 'notpresent' in unique_vals:
                                    df_encoded[feature] = df_encoded[feature].apply(
                                        lambda x: 1 if str(x).lower() in ['normal', 'good', 'yes', 'present'] else 0
                                    )
                                else:
                                    # Simple binary encoding
                                    df_encoded[feature] = pd.factorize(df_encoded[feature])[0]
                        else:
                            # Manual encoding
                            if feature in ['rbc', 'pc']:
                                # Red blood cells and Pus cells
                                df_encoded[feature] = df_encoded[feature].apply(
                                    lambda x: 1 if str(x).lower() in ['normal', 'yes', '1', 'true'] else 0
                                )
                            elif feature in ['pcc', 'ba']:
                                # Pus cell clumps and Bacteria
                                df_encoded[feature] = df_encoded[feature].apply(
                                    lambda x: 1 if str(x).lower() in ['present', 'yes', '1', 'true'] else 0
                                )
                            else:
                                # Other categorical features
                                df_encoded[feature] = df_encoded[feature].apply(
                                    lambda x: 1 if str(x).lower() in ['yes', 'good', 'present', '1', 'true'] else 0
                                )
            
            return df_encoded
            
        except Exception as e:
            st.error(f"Error encoding categorical features: {str(e)}")
            return input_df
    
    def preprocess_input(self, input_data, is_dataframe=False):
        """Preprocess input data using saved preprocessing pipeline"""
        if self.preprocessing is None:
            st.error("Preprocessing not loaded")
            return None
        
        try:
            if is_dataframe:
                # For DataFrame input (batch processing)
                input_df = input_data.copy()
                
                # Store patient IDs if they exist
                patient_ids = None
                if 'id' in input_df.columns:
                    patient_ids = input_df['id'].copy()
                    input_df = input_df.drop(columns=['id'])
                
                # Also remove target column if exists
                target_columns = ['classification', 'class', 'target', 'ckd']
                actual_values = None
                for col in target_columns:
                    if col in input_df.columns:
                        actual_values = input_df[col].copy()
                        input_df = input_df.drop(columns=[col])
                
                # Store for later use
                self.temp_patient_ids = patient_ids
                self.temp_actual_values = actual_values
            else:
                # For dictionary input (single prediction)
                input_df = pd.DataFrame([input_data])
            
            # Get the actual feature names used during training (without 'id')
            training_features = self.feature_names
            
            # Encode categorical features first
            input_df = self.encode_categorical_features(input_df)
            
            # Convert all columns to numeric
            for col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
            
            # Add default values for missing features
            for feature in training_features:
                if feature not in input_df.columns:
                    input_df[feature] = np.nan
            
            # Remove any extra features that weren't in training
            extra_features = set(input_df.columns) - set(training_features)
            if extra_features:
                input_df = input_df.drop(columns=list(extra_features))
            
            # Ensure correct order of features
            input_df = input_df.reindex(columns=training_features)
            
            # Fill NaN values before imputation
            input_df = input_df.fillna(input_df.mean())
            
            # Handle missing values with imputer
            if self.preprocessing.get('imputer'):
                try:
                    input_imputed = self.preprocessing['imputer'].transform(input_df)
                    input_df = pd.DataFrame(input_imputed, columns=training_features)
                except:
                    # If imputer fails, use simple mean imputation
                    st.warning("Using simple mean imputation")
                    input_df = input_df.fillna(input_df.mean())
            
            # Scale data
            if self.preprocessing.get('scaler'):
                try:
                    input_scaled = self.preprocessing['scaler'].transform(input_df)
                    input_df = pd.DataFrame(input_scaled, columns=training_features)
                except:
                    st.warning("Scaling failed, using original data")
            
            # Select only required features if we have them
            if self.selected_features:
                available_features = [f for f in self.selected_features if f in input_df.columns]
                if available_features:
                    input_df = input_df[available_features]
                else:
                    st.warning("No selected features available, using all features")
            
            return input_df
            
        except Exception as e:
            st.error(f"Error in preprocessing: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def predict_single(self, input_data):
        """Make prediction for single input"""
        predictions = {}
        
        # Preprocess input
        processed_data = self.preprocess_input(input_data)
        if processed_data is None:
            return None
        
        # Make predictions with each model
        for model_name, model in self.models.items():
            try:
                if model_name == 'kmeans':
                    cluster_label = model.predict(processed_data)[0]
                    # Map cluster to CKD/Non-CKD based on saved mapping
                    if self.results:
                        mapping = self.results.get('evaluation_results', {}).get('kmeans', {}).get('cluster_mapping', {})
                        # Convert cluster_label to string for dictionary lookup
                        prediction = mapping.get(str(cluster_label), 0)
                    else:
                        prediction = 1 if cluster_label == 1 else 0
                    predictions[model_name] = {
                        'prediction': int(prediction),
                        'cluster': int(cluster_label),
                        'confidence': 0.95 if prediction == 1 else 0.05
                    }
                
                elif model_name == 'isolation_forest':
                    pred = model.predict(processed_data)[0]
                    score = model.decision_function(processed_data)[0]
                    predictions[model_name] = {
                        'prediction': 1 if pred == -1 else 0,
                        'score': float(score),
                        'confidence': min(max(abs(score) / 10, 0.1), 0.9)
                    }
                
                elif model_name == 'dbscan':
                    # For DBSCAN, use fit_predict
                    try:
                        pred = model.fit_predict(processed_data)[0]
                        predictions[model_name] = {
                            'prediction': 1 if pred == -1 else 0,
                            'confidence': 0.8 if pred == -1 else 0.2
                        }
                    except:
                        predictions[model_name] = {
                            'prediction': 0,
                            'confidence': 0.5
                        }
                
                elif model_name == 'autoencoder' and model is not None:
                    try:
                        # Calculate reconstruction error
                        reconstructed = model.predict(processed_data, verbose=0)
                        mse = np.mean(np.power(processed_data.values - reconstructed, 2), axis=1)[0]
                        
                        # Simple threshold-based prediction
                        threshold = 0.3
                        prediction = 1 if mse > threshold else 0
                        confidence = min(mse, 0.9)
                        
                        predictions[model_name] = {
                            'prediction': prediction,
                            'reconstruction_error': float(mse),
                            'confidence': float(confidence)
                        }
                    except:
                        predictions[model_name] = {
                            'prediction': 0,
                            'confidence': 0.5
                        }
                    
            except Exception as e:
                st.warning(f"Warning in {model_name} prediction: {str(e)}")
                predictions[model_name] = {
                    'prediction': 0,
                    'confidence': 0.5
                }
        
        # Ensemble prediction (majority vote)
        valid_preds = []
        valid_confs = []
        
        for model_name, pred_info in predictions.items():
            if pred_info and 'prediction' in pred_info:
                valid_preds.append(pred_info['prediction'])
                valid_confs.append(pred_info.get('confidence', 0.5))
        
        if valid_preds:
            ensemble_pred = 1 if sum(valid_preds) > len(valid_preds)/2 else 0
            if ensemble_pred == 1:
                ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 1]) / max(1, sum(valid_preds))
            else:
                ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 0]) / max(1, len(valid_preds) - sum(valid_preds))
        else:
            ensemble_pred = 0
            ensemble_conf = 0.5
        
        predictions['ensemble'] = {
            'prediction': ensemble_pred,
            'confidence': ensemble_conf
        }
        
        return predictions
    
    def predict_batch_with_actual(self, batch_df):
        """Make predictions for batch input and compare with actual values"""
        results = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Preprocess the entire batch first
        processed_data = self.preprocess_input(batch_df, is_dataframe=True)
        if processed_data is None:
            return pd.DataFrame(), None, None
        
        # Get patient IDs and actual values if they exist
        patient_ids = getattr(self, 'temp_patient_ids', None)
        actual_values = getattr(self, 'temp_actual_values', None)
        
        has_actual = actual_values is not None
        
        # Make predictions for each row
        for idx in range(len(processed_data)):
            status_text.text(f"Processing patient {idx + 1}/{len(processed_data)}...")
            
            # Get single row for prediction
            row_data = processed_data.iloc[idx:idx+1]
            
            # Make predictions with each model
            predictions = {}
            
            for model_name, model in self.models.items():
                try:
                    if model_name == 'kmeans':
                        cluster_label = model.predict(row_data)[0]
                        # Map cluster to CKD/Non-CKD
                        if self.results:
                            mapping = self.results.get('evaluation_results', {}).get('kmeans', {}).get('cluster_mapping', {})
                            prediction = mapping.get(str(cluster_label), 0)
                        else:
                            prediction = 1 if cluster_label == 1 else 0
                        predictions[model_name] = {
                            'prediction': int(prediction),
                            'confidence': 0.95 if prediction == 1 else 0.05
                        }
                    
                    elif model_name == 'isolation_forest':
                        pred = model.predict(row_data)[0]
                        score = model.decision_function(row_data)[0]
                        predictions[model_name] = {
                            'prediction': 1 if pred == -1 else 0,
                            'confidence': min(max(abs(score) / 10, 0.1), 0.9)
                        }
                    
                    elif model_name == 'dbscan':
                        # For DBSCAN
                        try:
                            pred = model.fit_predict(row_data)[0]
                            predictions[model_name] = {
                                'prediction': 1 if pred == -1 else 0,
                                'confidence': 0.8 if pred == -1 else 0.2
                            }
                        except:
                            predictions[model_name] = {
                                'prediction': 0,
                                'confidence': 0.5
                            }
                    
                    elif model_name == 'autoencoder' and model is not None:
                        try:
                            reconstructed = model.predict(row_data, verbose=0)
                            mse = np.mean(np.power(row_data.values - reconstructed, 2), axis=1)[0]
                            threshold = 0.3
                            prediction = 1 if mse > threshold else 0
                            confidence = min(mse, 0.9)
                            
                            predictions[model_name] = {
                                'prediction': prediction,
                                'confidence': float(confidence)
                            }
                        except:
                            predictions[model_name] = {
                                'prediction': 0,
                                'confidence': 0.5
                            }
                    
                except Exception as e:
                    predictions[model_name] = {
                        'prediction': 0,
                        'confidence': 0.5
                    }
            
            # Ensemble prediction
            valid_preds = [p['prediction'] for p in predictions.values() if 'prediction' in p]
            valid_confs = [p.get('confidence', 0.5) for p in predictions.values() if 'prediction' in p]
            
            if valid_preds:
                ensemble_pred = 1 if sum(valid_preds) > len(valid_preds)/2 else 0
                if ensemble_pred == 1:
                    ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 1]) / max(1, sum(valid_preds))
                else:
                    ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 0]) / max(1, len(valid_preds) - sum(valid_preds))
            else:
                ensemble_pred = 0
                ensemble_conf = 0.5
            
            # Prepare result row
            if patient_ids is not None and idx < len(patient_ids):
                patient_id = patient_ids.iloc[idx]
            else:
                patient_id = idx + 1
            
            result = {
                'patient_id': patient_id,
                'ensemble_prediction': 'CKD' if ensemble_pred == 1 else 'Non-CKD',
                'ensemble_confidence': f"{ensemble_conf:.1%}"
            }
            
            # Add individual model predictions
            for model_name in ['kmeans', 'isolation_forest']:
                if model_name in predictions:
                    pred = predictions[model_name]['prediction']
                    result[f'{model_name}_prediction'] = 'CKD' if pred == 1 else 'Non-CKD'
            
            # Add actual value if available
            if has_actual and idx < len(actual_values):
                actual_val = actual_values.iloc[idx]
                if isinstance(actual_val, str):
                    actual_binary = 1 if 'ckd' in str(actual_val).lower() else 0
                    result['actual'] = 'CKD' if actual_binary == 1 else 'Non-CKD'
                else:
                    actual_binary = 1 if actual_val == 1 else 0
                    result['actual'] = 'CKD' if actual_binary == 1 else 'Non-CKD'
                
                result['correct'] = (ensemble_pred == actual_binary)
            
            results.append(result)
            
            progress_bar.progress((idx + 1) / len(processed_data))
        
        status_text.text("✅ Processing complete!")
        progress_bar.empty()
        
        results_df = pd.DataFrame(results)
        
        # Calculate accuracy if we have actual values
        if has_actual and 'correct' in results_df.columns:
            accuracy = results_df['correct'].mean() * 100
            
            # Create confusion matrix
            from sklearn.metrics import confusion_matrix
            y_true = [1 if a == 'CKD' else 0 for a in results_df['actual']]
            y_pred = [1 if p == 'CKD' else 0 for p in results_df['ensemble_prediction']]
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            
            return results_df, cm, accuracy
        
        return results_df, None, None

# Define the expected features for the UCI CKD dataset
EXPECTED_FEATURES = [
    'age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr',
    'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc', 'htn',
    'dm', 'cad', 'appet', 'pe', 'ane'
]

CATEGORICAL_FEATURES = {
    'rbc': ['normal', 'abnormal'],
    'pc': ['normal', 'abnormal'],
    'pcc': ['notpresent', 'present'],
    'ba': ['notpresent', 'present'],
    'htn': ['no', 'yes'],
    'dm': ['no', 'yes'],
    'cad': ['no', 'yes'],
    'appet': ['good', 'poor'],
    'pe': ['no', 'yes'],
    'ane': ['no', 'yes']
}

def create_single_prediction_form():
    """Create form for single prediction"""
    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("👤 Demographic Information")
            age = st.slider("Age (years)", 1, 100, 50)
            bp = st.slider("Blood Pressure (mm Hg)", 50, 200, 120)
            
        with col2:
            st.subheader("🧪 Laboratory Tests")
            sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025], index=2)
            al = st.slider("Albumin (0-5)", 0, 5, 0)
            su = st.slider("Sugar (0-5)", 0, 5, 0)
            bgr = st.number_input("Blood Glucose Random (mg/dl)", 70, 500, 120)
        
        with col3:
            st.subheader("🔬 Clinical Features")
            hemo = st.slider("Hemoglobin (g/dl)", 3.0, 18.0, 12.0)
            pcv = st.slider("Packed Cell Volume (%)", 9, 54, 40)
            rc = st.number_input("Red Blood Cell Count (million/mm³)", 2.0, 8.0, 4.5)
            sc = st.number_input("Serum Creatinine (mg/dl)", 0.4, 15.0, 1.0)
        
        # Additional features in expander
        with st.expander("📋 Additional Clinical Parameters"):
            col4, col5 = st.columns(2)
            with col4:
                bu = st.number_input("Blood Urea (mg/dl)", 10, 300, 40)
                sod = st.number_input("Sodium (mEq/L)", 111, 150, 140)
                pot = st.number_input("Potassium (mEq/L)", 2.5, 8.0, 4.0)
                wc = st.number_input("White Blood Cell Count", 3800, 26400, 7800)
            with col5:
                st.write("**Categorical Features:**")
                rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"])
                pc = st.selectbox("Pus Cells", ["normal", "abnormal"])
                pcc = st.selectbox("Pus Cell Clumps", ["notpresent", "present"])
                ba = st.selectbox("Bacteria", ["notpresent", "present"])
                htn = st.selectbox("Hypertension", ["no", "yes"])
                dm = st.selectbox("Diabetes Mellitus", ["no", "yes"])
                cad = st.selectbox("Coronary Artery Disease", ["no", "yes"])
                appet = st.selectbox("Appetite", ["good", "poor"])
                pe = st.selectbox("Pedal Edema", ["no", "yes"])
                ane = st.selectbox("Anemia", ["no", "yes"])
        
        # Submit button
        submitted = st.form_submit_button("🔍 Predict CKD", use_container_width=True)
        
        if submitted:
            # Prepare input data
            input_data = {
                'age': age,
                'bp': bp,
                'sg': sg,
                'al': al,
                'su': su,
                'rbc': rbc,
                'pc': pc,
                'pcc': pcc,
                'ba': ba,
                'bgr': bgr,
                'bu': bu,
                'sc': sc,
                'sod': sod,
                'pot': pot,
                'hemo': hemo,
                'pcv': pcv,
                'wc': wc,
                'rc': rc,
                'htn': htn,
                'dm': dm,
                'cad': cad,
                'appet': appet,
                'pe': pe,
                'ane': ane
            }
            
            return input_data
    
    return None

def create_batch_upload_section():
    """Create batch upload section"""
    st.subheader("📁 Batch Prediction")
    
    # Create sample template
    with st.expander("📋 Download Sample Template"):
        st.write("Download this template CSV file and fill with your patient data:")
        
        # Create sample data structure
        sample_data = {}
        for feature in EXPECTED_FEATURES:
            if feature in CATEGORICAL_FEATURES:
                sample_data[feature] = [CATEGORICAL_FEATURES[feature][0]]  # Use first option
            elif feature == 'sg':
                sample_data[feature] = [1.015]
            elif feature in ['age', 'bp', 'bgr', 'bu', 'pcv', 'wc']:
                sample_data[feature] = [50]
            elif feature in ['hemo', 'rc']:
                sample_data[feature] = [12.0]
            elif feature == 'sc':
                sample_data[feature] = [1.0]
            elif feature == 'sod':
                sample_data[feature] = [140]
            elif feature == 'pot':
                sample_data[feature] = [4.0]
            else:
                sample_data[feature] = [0]
        
        sample_df = pd.DataFrame(sample_data)
        
        # Add id and classification columns
        sample_df.insert(0, 'id', [1])
        sample_df['classification'] = ['ckd']
        
        csv = sample_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Template CSV",
            data=csv,
            file_name="ckd_prediction_template.csv",
            mime="text/csv"
        )
    
    uploaded_file = st.file_uploader(
        "Upload CSV file with patient data",
        type=['csv'],
        help=f"Upload CSV with columns: id, {', '.join(EXPECTED_FEATURES)}, classification"
    )
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! {len(batch_df)} records found.")
            
            # Show preview
            with st.expander("👁️ Preview Uploaded Data"):
                st.dataframe(batch_df.head(10), use_container_width=True)
                
                # Basic validation
                st.write("**Data Validation:**")
                
                # Check for required columns
                missing_features = [f for f in EXPECTED_FEATURES if f not in batch_df.columns]
                if missing_features:
                    st.error(f"❌ Missing features: {', '.join(missing_features)}")
                else:
                    st.success(f"✓ All {len(EXPECTED_FEATURES)} features present")
                
                # Check for id and classification
                has_id = 'id' in batch_df.columns
                has_class = 'classification' in batch_df.columns or 'class' in batch_df.columns or 'target' in batch_df.columns
                
                if has_id:
                    st.success("✓ ID column present")
                else:
                    st.warning("⚠️ ID column missing (optional)")
                
                if has_class:
                    st.success("✓ Target column present (for comparison)")
                else:
                    st.info("ℹ️ Target column not found (predictions only)")
            
            return batch_df
            
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
    
    return None

def display_prediction_results(predictions, input_data, model_manager):
    """Display prediction results with visualizations"""
    
    if predictions is None:
        st.error("Prediction failed. Please check input data.")
        return
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Prediction Summary", "🔬 Model Details", "📈 Stage Analysis", "💡 Recommendations"])
    
    with tab1:
        # Prediction Summary
        ensemble_pred = predictions['ensemble']['prediction']
        confidence = predictions['ensemble']['confidence']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Prediction Card
            st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
            if ensemble_pred == 1:
                st.error("## ⚠️ CKD DETECTED")
                st.metric("Risk Level", "HIGH", delta="Positive", delta_color="inverse")
                st.progress(confidence, text=f"Confidence: {confidence:.1%}")
            else:
                st.success("## ✅ NO CKD DETECTED")
                st.metric("Risk Level", "LOW", delta="Negative", delta_color="normal")
                st.progress(confidence, text=f"Confidence: {confidence:.1%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            # Model Agreement
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("🤝 Model Consensus")
            
            model_preds = []
            for model_name, pred in predictions.items():
                if model_name != 'ensemble' and pred is not None and 'prediction' in pred:
                    model_preds.append({
                        'Model': model_name.upper(),
                        'Prediction': 'CKD' if pred['prediction'] == 1 else 'Non-CKD',
                        'Confidence': f"{pred.get('confidence', 0):.1%}"
                    })
            
            if model_preds:
                df_models = pd.DataFrame(model_preds)
                st.dataframe(df_models, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Confidence Visualization
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📈 Model Confidence Levels")
        
        model_data = []
        for model_name, pred in predictions.items():
            if model_name != 'ensemble' and pred is not None and 'prediction' in pred:
                model_data.append({
                    'model': model_name.upper(),
                    'confidence': pred.get('confidence', 0),
                    'prediction': pred['prediction']
                })
        
        if model_data:
            df_confidence = pd.DataFrame(model_data)
            
            fig = px.bar(
                df_confidence,
                x='model',
                y='confidence',
                color='prediction',
                color_discrete_map={1: '#EF4444', 0: '#10B981'},
                labels={'confidence': 'Confidence', 'model': 'Model'},
                title="Model Prediction Confidences",
                text_auto='.1%'
            )
            
            fig.update_layout(
                yaxis=dict(range=[0, 1], tickformat=".0%"),
                showlegend=False,
                height=350
            )
            
            fig.update_traces(textfont_size=12, textangle=0)
            st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        # Model Details
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🔬 Individual Model Predictions")
        
        model_cols = st.columns(3)
        
        model_info = {
            'kmeans': "Clustering-based algorithm",
            'isolation_forest': "Anomaly detection",
            'dbscan': "Density-based clustering",
            'autoencoder': "Reconstruction error"
        }
        
        idx = 0
        for model_name, pred in predictions.items():
            if model_name != 'ensemble' and pred is not None and 'prediction' in pred:
                with model_cols[idx % 3]:
                    if pred['prediction'] == 1:
                        st.error(f"**{model_name.upper()}**\n\n🔴 CKD Detected\n\n📊 Confidence: {pred.get('confidence', 0):.1%}")
                    else:
                        st.success(f"**{model_name.upper()}**\n\n🟢 No CKD\n\n📊 Confidence: {pred.get('confidence', 0):.1%}")
                idx += 1
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        # Stage Analysis
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📈 CKD Stage Estimation")
        
        # Simplified stage estimation
        serum_creatinine = float(input_data.get('sc', 1.0))
        
        stages = {
            1: "Stage 1: Kidney damage with normal GFR (≥90)",
            2: "Stage 2: Mild reduction in GFR (60-89)",
            3: "Stage 3: Moderate reduction in GFR (30-59)",
            4: "Stage 4: Severe reduction in GFR (15-29)",
            5: "Stage 5: Kidney failure (<15)"
        }
        
        # Estimate stage based on creatinine
        if serum_creatinine < 1.2:
            stage = 1
            eGFR = 90
        elif serum_creatinine < 1.5:
            stage = 2
            eGFR = 75
        elif serum_creatinine < 2.0:
            stage = 3
            eGFR = 50
        elif serum_creatinine < 4.0:
            stage = 4
            eGFR = 25
        else:
            stage = 5
            eGFR = 10
        
        stage_info = {
            'stage': stage,
            'stage_description': stages[stage],
            'eGFR_estimate': eGFR,
            'serum_creatinine': serum_creatinine
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Stage Card
            stage = stage_info['stage']
            stage_colors = {
                1: '#10B981',
                2: '#22C55E',
                3: '#F59E0B',
                4: '#F97316',
                5: '#EF4444'
            }
            
            st.markdown(f'<div class="stage-card" style="border-left: 5px solid {stage_colors.get(stage, "#3B82F6")}">', unsafe_allow_html=True)
            st.markdown(f"### Stage {stage}")
            st.markdown(f"**{stage_info['stage_description']}**")
            st.markdown(f"**Estimated eGFR:** {stage_info['eGFR_estimate']} mL/min/1.73m²")
            st.markdown(f"**Serum Creatinine:** {stage_info['serum_creatinine']} mg/dl")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            # Stage Visualization Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=stage,
                title={'text': "CKD Stage", 'font': {'size': 24}},
                number={'font': {'size': 40}},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [1, 5], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': stage_colors.get(stage, "darkblue"), 'thickness': 0.3},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [1, 1.5], 'color': '#10B981'},
                        {'range': [1.5, 2.5], 'color': '#22C55E'},
                        {'range': [2.5, 3.5], 'color': '#F59E0B'},
                        {'range': [3.5, 4.5], 'color': '#F97316'},
                        {'range': [4.5, 5], 'color': '#EF4444'}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': stage
                    }
                }
            ))
            
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab4:
        # Recommendations
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("💡 Clinical Recommendations")
        
        ensemble_pred = predictions['ensemble']['prediction']
        
        if ensemble_pred == 1:
            st.error("## 🚨 Patient requires clinical attention!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🩺 Recommended Actions:")
                st.markdown("""
                1. **Refer to nephrologist**
                2. **Schedule renal ultrasound**
                3. **Complete urinalysis**
                4. **Monitor blood pressure**
                5. **Review medications**
                """)
            
            with col2:
                st.markdown("### 📋 Required Tests:")
                st.markdown("""
                - **Renal function panel**
                - **Urine protein test**
                - **Renal ultrasound**
                - **HbA1c (if diabetic)**
                - **Lipid profile**
                """)
        
        else:
            st.success("## ✅ Patient appears healthy")
            
            st.markdown("### 🛡️ Preventive Measures:")
            st.markdown("""
            #### Regular Monitoring:
            1. **Annual kidney function tests**
            2. **Regular blood pressure checks**
            3. **Urinalysis if symptoms appear**
            4. **Blood sugar monitoring if at risk**
            
            #### Healthy Lifestyle:
            - Maintain healthy blood pressure
            - Control blood sugar if diabetic
            - Stay hydrated
            - Avoid unnecessary medications
            - Regular exercise
            """)
        
        st.markdown('</div>', unsafe_allow_html=True)

def display_batch_results_with_actual(batch_results, confusion_matrix=None, accuracy=None):
    """Display batch prediction results with actual vs predicted comparison"""
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Batch Prediction Summary")
    
    # Summary statistics
    total_patients = len(batch_results)
    
    # Check if we have actual values
    has_actual = 'actual' in batch_results.columns
    
    if has_actual:
        ckd_count = sum(batch_results['actual'] == 'CKD')
        non_ckd_count = total_patients - ckd_count
        correct_count = sum(batch_results['correct']) if 'correct' in batch_results.columns else 0
    else:
        ckd_count = sum(batch_results['ensemble_prediction'] == 'CKD')
        non_ckd_count = total_patients - ckd_count
        correct_count = None
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Patients", total_patients)
    with col2:
        if has_actual:
            st.metric("Actual CKD", ckd_count, f"{ckd_count/total_patients*100:.1f}%")
        else:
            st.metric("Predicted CKD", ckd_count, f"{ckd_count/total_patients*100:.1f}%")
    with col3:
        if has_actual and correct_count is not None:
            st.metric("Correct", correct_count, f"{correct_count/total_patients*100:.1f}%")
        else:
            st.metric("Non-CKD", non_ckd_count, f"{non_ckd_count/total_patients*100:.1f}%")
    
    # Display accuracy if available
    if accuracy is not None:
        st.success(f"🎯 **Overall Accuracy: {accuracy:.2f}%**")
    
    # Display confusion matrix if available
    if confusion_matrix is not None:
        st.subheader("📈 Confusion Matrix")
        
        # Create heatmap
        fig = px.imshow(
            confusion_matrix,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['Non-CKD', 'CKD'],
            y=['Non-CKD', 'CKD'],
            text_auto=True,
            color_continuous_scale='Blues'
        )
        
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted Label",
            yaxis_title="Actual Label",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Display detailed results
    st.subheader("📋 Detailed Results")
    
    # Show only relevant columns
    display_columns = ['patient_id', 'ensemble_prediction', 'ensemble_confidence']
    if 'kmeans_prediction' in batch_results.columns:
        display_columns.append('kmeans_prediction')
    if 'isolation_forest_prediction' in batch_results.columns:
        display_columns.append('isolation_forest_prediction')
    if has_actual:
        display_columns.extend(['actual', 'correct'])
    
    display_df = batch_results[display_columns].head(20)  # Show first 20 only
    
    st.dataframe(display_df, use_container_width=True, height=300)
    
    if len(batch_results) > 20:
        st.info(f"Showing 20 of {len(batch_results)} records. Download full results below.")
    
    # Visualization
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Prediction Distribution', 'Model Performance'),
        specs=[[{'type': 'pie'}, {'type': 'bar'}]]
    )
    
    # Pie chart
    fig.add_trace(
        go.Pie(
            labels=['CKD', 'Non-CKD'],
            values=[ckd_count, non_ckd_count],
            hole=0.4,
            marker_colors=['#EF4444', '#10B981'],
            textinfo='label+percent'
        ),
        row=1, col=1
    )
    
    # Bar chart for model comparison
    model_data = []
    if 'kmeans_prediction' in batch_results.columns:
        kmeans_ckd = sum(batch_results['kmeans_prediction'] == 'CKD')
        model_data.append(('K-Means', kmeans_ckd, total_patients - kmeans_ckd))
    
    if 'isolation_forest_prediction' in batch_results.columns:
        iso_ckd = sum(batch_results['isolation_forest_prediction'] == 'CKD')
        model_data.append(('Isolation Forest', iso_ckd, total_patients - iso_ckd))
    
    if model_data:
        models = [m[0] for m in model_data]
        ckd_counts = [m[1] for m in model_data]
        non_ckd_counts = [m[2] for m in model_data]
        
        fig.add_trace(
            go.Bar(name='CKD', x=models, y=ckd_counts, marker_color='#EF4444'),
            row=1, col=2
        )
        fig.add_trace(
            go.Bar(name='Non-CKD', x=models, y=non_ckd_counts, marker_color='#10B981'),
            row=1, col=2
        )
    
    fig.update_layout(
        height=400,
        barmode='stack',
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Download section
    st.subheader("📥 Export Results")
    
    col_d1, col_d2 = st.columns(2)
    
    with col_d1:
        # Download as CSV
        csv = batch_results.to_csv(index=False)
        st.download_button(
            label="📊 Download CSV Results",
            data=csv,
            file_name=f"ckd_batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col_d2:
        # Generate summary report
        summary_report = f"""
        CKD BATCH PREDICTION REPORT
        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        SUMMARY:
        - Total Patients: {total_patients}
        - CKD Detected: {ckd_count} ({ckd_count/total_patients*100:.1f}%)
        - Non-CKD: {non_ckd_count} ({non_ckd_count/total_patients*100:.1f}%)
        """
        
        if accuracy is not None:
            summary_report += f"- Accuracy: {accuracy:.2f}%\n"
        
        summary_report += """
        
        NOTE:
        This report is generated by the CKD Prediction System.
        All predictions should be verified by medical professionals.
        """
        
        st.download_button(
            label="📄 Download Summary Report",
            data=summary_report,
            file_name=f"ckd_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    st.markdown('</div>', unsafe_allow_html=True)

def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Chronic Kidney Disease Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Initialize model manager
    with st.spinner("🔍 Loading prediction models..."):
        model_manager = CKDModelManager()
    
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3067/3067256.png", width=100)
        st.markdown('<h3 class="sub-header">Navigation</h3>', unsafe_allow_html=True)
        
        page = st.radio(
            "Select Mode",
            ["🔍 Single Prediction", "📁 Batch Prediction", "📊 Model Insights", "ℹ️ About"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Model info card
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📊 Model Information")
        
        if hasattr(model_manager, 'selected_features') and model_manager.selected_features:
            st.markdown(f"**Selected Features:** {len(model_manager.selected_features)}")
        
        if model_manager.best_method:
            st.markdown(f"**Best Model:** {model_manager.best_method.upper()}")
        
        if model_manager.best_accuracy > 0:
            st.markdown(f"**Best Accuracy:** {model_manager.best_accuracy*100:.1f}%")
        
        # Count loaded models
        if hasattr(model_manager, 'models'):
            loaded_count = len([m for m in model_manager.models.values() if m is not None])
            st.markdown(f"**Loaded Models:** {loaded_count}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Instructions
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 💡 Instructions")
        st.markdown("""
        1. **Single Prediction:** Fill form for one patient
        2. **Batch Prediction:** Upload CSV with patient data
        3. **CSV should include:** All 24 features + id + classification
        4. **Categorical features:** Use 'normal/abnormal', 'yes/no', etc.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Main content
    if page == "🔍 Single Prediction":
        st.markdown('<h2 class="sub-header">Single Patient Prediction</h2>', unsafe_allow_html=True)
        
        if not hasattr(model_manager, 'models') or not model_manager.models:
            st.error("❌ No models loaded. Please train models first.")
            return
        
        # Prediction form
        st.markdown("### 👤 Enter Patient Information")
        input_data = create_single_prediction_form()
        
        if input_data:
            with st.spinner("🔬 Analyzing patient data..."):
                predictions = model_manager.predict_single(input_data)
                
            if predictions:
                display_prediction_results(predictions, input_data, model_manager)
    
    elif page == "📁 Batch Prediction":
        st.markdown('<h2 class="sub-header">Batch Patient Analysis</h2>', unsafe_allow_html=True)
        
        if not hasattr(model_manager, 'models') or not model_manager.models:
            st.error("❌ No models loaded. Please train models first.")
            return
        
        # Batch upload
        batch_df = create_batch_upload_section()
        
        if batch_df is not None:
            if st.button("🚀 Run Batch Prediction", use_container_width=True):
                if len(batch_df) > 100:
                    st.warning(f"⚠️ Large dataset ({len(batch_df)} patients). Processing...")
                
                with st.spinner(f"📊 Processing {len(batch_df)} patients..."):
                    batch_results, cm, accuracy = model_manager.predict_batch_with_actual(batch_df)
                    
                if not batch_results.empty:
                    display_batch_results_with_actual(batch_results, cm, accuracy)
    
    elif page == "📊 Model Insights":
        st.markdown('<h2 class="sub-header">Model Performance & Insights</h2>', unsafe_allow_html=True)
        
        # Display model performance
        if hasattr(model_manager, 'results') and model_manager.results:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("📊 Model Performance")
            
            eval_results = model_manager.results.get('evaluation_results', {})
            
            if eval_results:
                metrics_data = []
                for model_name, results in eval_results.items():
                    metrics_data.append({
                        'Model': model_name.upper(),
                        'Accuracy': f"{results.get('accuracy', 0)*100:.1f}%",
                        'Clusters': results.get('n_clusters', 'N/A')
                    })
                
                metrics_df = pd.DataFrame(metrics_data)
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                
                # Performance chart
                fig = px.bar(
                    metrics_df,
                    x='Model',
                    y=[float(acc.strip('%')) for acc in metrics_df['Accuracy']],
                    title="Model Accuracy Comparison",
                    labels={'y': 'Accuracy (%)'},
                    color=[float(acc.strip('%')) for acc in metrics_df['Accuracy']],
                    color_continuous_scale='Blues',
                    text='Accuracy'
                )
                
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    elif page == "ℹ️ About":
        st.markdown('<h2 class="sub-header">About This Application</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="card">
        <h3>🎯 Application Overview</h3>
        <p>This dashboard provides a comprehensive tool for predicting Chronic Kidney Disease (CKD) 
        using unsupervised machine learning models.</p>
        
        <h3>✨ Features</h3>
        <ul>
            <li><strong>Single Patient Prediction:</strong> Analyze individual cases</li>
            <li><strong>Batch Processing:</strong> Analyze multiple patients</li>
            <li><strong>Actual vs Predicted:</strong> Compare with ground truth</li>
            <li><strong>CKD Stage Estimation:</strong> Stages 1-5</li>
            <li><strong>Model Insights:</strong> Performance metrics</li>
        </ul>
        
        <h3>🔬 Methodology</h3>
        <p><strong>Based on:</strong> "A Comprehensive Unsupervised Framework for CKD Prediction"</p>
        <p><strong>Authors:</strong> L. Antony et al. | <strong>Journal:</strong> IEEE Access</p>
        <p><strong>Models:</strong> K-Means, Isolation Forest, DBSCAN, Autoencoder</p>
        <p><strong>Dataset:</strong> UCI CKD Dataset (400 patients, 24 features)</p>
        
        <h3>📊 Data Requirements</h3>
        <p>For batch prediction, CSV should include:</p>
        <ul>
            <li><strong>id:</strong> Patient identifier</li>
            <li><strong>24 clinical features:</strong> Age, BP, SG, AL, SU, RBC, PC, etc.</li>
            <li><strong>classification:</strong> ckd or notckd (for comparison)</li>
        </ul>
        
        <h3>⚠️ Disclaimer</h3>
        <p>This tool is for <strong>assistive purposes only</strong>. All predictions should be verified by 
        qualified medical professionals.</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
=======
# app.py - CKD Prediction Dashboard (Fully Fixed)
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Try to import tensorflow with better error handling
try:
    import tensorflow as tf
    # Suppress tensorflow warnings
    tf.get_logger().setLevel('ERROR')
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    st.warning("TensorFlow not available. Autoencoder will be disabled.")

# Page Configuration
st.set_page_config(
    page_title="CKD Prediction Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #2563EB;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .card {
        background-color: #f0f9ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .prediction-card {
        background-color: #dcfce7;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #22c55e;
    }
    .warning-card {
        background-color: #fef3c7;
        padding: 1rem;
        border-radius: 10px;
        border: 2px solid #f59e0b;
    }
    .stage-card {
        background-color: #e0e7ff;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #2563EB;
    }
</style>
""", unsafe_allow_html=True)

class CKDModelManager:
    """Manager for loading and using CKD prediction models"""
    
    def __init__(self, models_dir="results"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.preprocessing = None
        self.results = None
        self.selected_features = []
        self.best_method = None
        self.best_accuracy = 0
        self.feature_names = []
        self.label_encoders = {}
        self.load_latest_model()
    
    def load_latest_model(self):
        """Load the latest trained model"""
        try:
            # Find latest model directory
            model_dirs = list(self.models_dir.glob("ckd_results_*"))
            if not model_dirs:
                st.warning("No trained models found. Please train models first.")
                return False
            
            latest_dir = max(model_dirs, key=os.path.getmtime)
            st.info(f"📁 Loading model from: {latest_dir.name}")
            
            # Load preprocessing components
            preprocessing_path = latest_dir / "preprocessing.pkl"
            if preprocessing_path.exists():
                preprocessing_data = joblib.load(preprocessing_path)
                self.preprocessing = preprocessing_data
                self.selected_features = preprocessing_data.get('selected_features', [])
                self.feature_names = preprocessing_data.get('feature_names', [])
                self.label_encoders = preprocessing_data.get('label_encoders', {})
                
                # Remove 'id' from feature_names if it exists
                if 'id' in self.feature_names:
                    self.feature_names.remove('id')
                
                st.success(f"✓ Preprocessing loaded ({len(self.feature_names)} features)")
            else:
                st.error("Preprocessing file not found")
                return False
            
            # Load models
            model_files = {
                'kmeans': latest_dir / "kmeans_model.pkl",
                'isolation_forest': latest_dir / "isolation_forest_model.pkl",
                'dbscan': latest_dir / "dbscan_model.pkl"
            }
            
            for model_name, model_path in model_files.items():
                if model_path.exists():
                    self.models[model_name] = joblib.load(model_path)
                    st.success(f"✓ {model_name} loaded")
                else:
                    st.warning(f"{model_name} model not found")
            
            # Try to load autoencoder with better error handling
            autoencoder_path = latest_dir / "autoencoder_model.h5"
            if autoencoder_path.exists() and TENSORFLOW_AVAILABLE:
                try:
                    # Try custom object scope for loading
                    with tf.keras.utils.custom_object_scope({'mse': tf.keras.losses.MeanSquaredError()}):
                        self.models['autoencoder'] = tf.keras.models.load_model(
                            autoencoder_path,
                            compile=False
                        )
                    # Recompile with simple optimizer
                    self.models['autoencoder'].compile(
                        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                        loss='mse'
                    )
                    st.success("✓ Autoencoder loaded")
                except Exception as e:
                    st.warning(f"Could not load autoencoder: {str(e)[:100]}...")
                    self.models['autoencoder'] = None
            else:
                if not TENSORFLOW_AVAILABLE:
                    st.warning("TensorFlow not available - skipping autoencoder")
                self.models['autoencoder'] = None
            
            # Load results
            results_path = latest_dir / "results.json"
            if results_path.exists():
                with open(results_path, 'r') as f:
                    self.results = json.load(f)
                
                # Extract key information
                if self.results:
                    self.best_method = self.results.get('best_method')
                    self.best_accuracy = self.results.get('best_accuracy', 0)
                    
                    # Ensure selected_features is populated
                    if not self.selected_features:
                        self.selected_features = self.results.get('feature_selection', {}).get('selected_features', [])
                    
                    # Ensure feature_names is populated
                    if not self.feature_names and 'feature_selection' in self.results:
                        feature_votes = self.results.get('feature_selection', {}).get('feature_votes', {})
                        self.feature_names = list(feature_votes.keys())
                        
                        # Remove 'id' if it exists
                        if 'id' in self.feature_names:
                            self.feature_names.remove('id')
                
                st.success("✓ Results loaded")
            else:
                st.warning("Results file not found")
            
            return True
            
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def encode_categorical_features(self, input_df):
        """Encode categorical features using saved label encoders"""
        try:
            df_encoded = input_df.copy()
            
            # Define categorical features that need encoding
            categorical_features = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
            
            for feature in categorical_features:
                if feature in df_encoded.columns:
                    # Check if values need encoding
                    if df_encoded[feature].dtype == 'object' or len(df_encoded[feature].unique()) <= 5:
                        # Try to use saved encoder
                        if feature in self.label_encoders:
                            try:
                                # Transform using saved encoder
                                df_encoded[feature] = self.label_encoders[feature].transform(
                                    df_encoded[feature].astype(str).str.lower()
                                )
                            except:
                                # Manual encoding if encoder fails
                                unique_vals = df_encoded[feature].unique()
                                if 'normal' in unique_vals or 'good' in unique_vals or 'no' in unique_vals or 'notpresent' in unique_vals:
                                    df_encoded[feature] = df_encoded[feature].apply(
                                        lambda x: 1 if str(x).lower() in ['normal', 'good', 'yes', 'present'] else 0
                                    )
                                else:
                                    # Simple binary encoding
                                    df_encoded[feature] = pd.factorize(df_encoded[feature])[0]
                        else:
                            # Manual encoding
                            if feature in ['rbc', 'pc']:
                                # Red blood cells and Pus cells
                                df_encoded[feature] = df_encoded[feature].apply(
                                    lambda x: 1 if str(x).lower() in ['normal', 'yes', '1', 'true'] else 0
                                )
                            elif feature in ['pcc', 'ba']:
                                # Pus cell clumps and Bacteria
                                df_encoded[feature] = df_encoded[feature].apply(
                                    lambda x: 1 if str(x).lower() in ['present', 'yes', '1', 'true'] else 0
                                )
                            else:
                                # Other categorical features
                                df_encoded[feature] = df_encoded[feature].apply(
                                    lambda x: 1 if str(x).lower() in ['yes', 'good', 'present', '1', 'true'] else 0
                                )
            
            return df_encoded
            
        except Exception as e:
            st.error(f"Error encoding categorical features: {str(e)}")
            return input_df
    
    def preprocess_input(self, input_data, is_dataframe=False):
        """Preprocess input data using saved preprocessing pipeline"""
        if self.preprocessing is None:
            st.error("Preprocessing not loaded")
            return None
        
        try:
            if is_dataframe:
                # For DataFrame input (batch processing)
                input_df = input_data.copy()
                
                # Store patient IDs if they exist
                patient_ids = None
                if 'id' in input_df.columns:
                    patient_ids = input_df['id'].copy()
                    input_df = input_df.drop(columns=['id'])
                
                # Also remove target column if exists
                target_columns = ['classification', 'class', 'target', 'ckd']
                actual_values = None
                for col in target_columns:
                    if col in input_df.columns:
                        actual_values = input_df[col].copy()
                        input_df = input_df.drop(columns=[col])
                
                # Store for later use
                self.temp_patient_ids = patient_ids
                self.temp_actual_values = actual_values
            else:
                # For dictionary input (single prediction)
                input_df = pd.DataFrame([input_data])
            
            # Get the actual feature names used during training (without 'id')
            training_features = self.feature_names
            
            # Encode categorical features first
            input_df = self.encode_categorical_features(input_df)
            
            # Convert all columns to numeric
            for col in input_df.columns:
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
            
            # Add default values for missing features
            for feature in training_features:
                if feature not in input_df.columns:
                    input_df[feature] = np.nan
            
            # Remove any extra features that weren't in training
            extra_features = set(input_df.columns) - set(training_features)
            if extra_features:
                input_df = input_df.drop(columns=list(extra_features))
            
            # Ensure correct order of features
            input_df = input_df.reindex(columns=training_features)
            
            # Fill NaN values before imputation
            input_df = input_df.fillna(input_df.mean())
            
            # Handle missing values with imputer
            if self.preprocessing.get('imputer'):
                try:
                    input_imputed = self.preprocessing['imputer'].transform(input_df)
                    input_df = pd.DataFrame(input_imputed, columns=training_features)
                except:
                    # If imputer fails, use simple mean imputation
                    st.warning("Using simple mean imputation")
                    input_df = input_df.fillna(input_df.mean())
            
            # Scale data
            if self.preprocessing.get('scaler'):
                try:
                    input_scaled = self.preprocessing['scaler'].transform(input_df)
                    input_df = pd.DataFrame(input_scaled, columns=training_features)
                except:
                    st.warning("Scaling failed, using original data")
            
            # Select only required features if we have them
            if self.selected_features:
                available_features = [f for f in self.selected_features if f in input_df.columns]
                if available_features:
                    input_df = input_df[available_features]
                else:
                    st.warning("No selected features available, using all features")
            
            return input_df
            
        except Exception as e:
            st.error(f"Error in preprocessing: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def predict_single(self, input_data):
        """Make prediction for single input"""
        predictions = {}
        
        # Preprocess input
        processed_data = self.preprocess_input(input_data)
        if processed_data is None:
            return None
        
        # Make predictions with each model
        for model_name, model in self.models.items():
            try:
                if model_name == 'kmeans':
                    cluster_label = model.predict(processed_data)[0]
                    # Map cluster to CKD/Non-CKD based on saved mapping
                    if self.results:
                        mapping = self.results.get('evaluation_results', {}).get('kmeans', {}).get('cluster_mapping', {})
                        # Convert cluster_label to string for dictionary lookup
                        prediction = mapping.get(str(cluster_label), 0)
                    else:
                        prediction = 1 if cluster_label == 1 else 0
                    predictions[model_name] = {
                        'prediction': int(prediction),
                        'cluster': int(cluster_label),
                        'confidence': 0.95 if prediction == 1 else 0.05
                    }
                
                elif model_name == 'isolation_forest':
                    pred = model.predict(processed_data)[0]
                    score = model.decision_function(processed_data)[0]
                    predictions[model_name] = {
                        'prediction': 1 if pred == -1 else 0,
                        'score': float(score),
                        'confidence': min(max(abs(score) / 10, 0.1), 0.9)
                    }
                
                elif model_name == 'dbscan':
                    # For DBSCAN, use fit_predict
                    try:
                        pred = model.fit_predict(processed_data)[0]
                        predictions[model_name] = {
                            'prediction': 1 if pred == -1 else 0,
                            'confidence': 0.8 if pred == -1 else 0.2
                        }
                    except:
                        predictions[model_name] = {
                            'prediction': 0,
                            'confidence': 0.5
                        }
                
                elif model_name == 'autoencoder' and model is not None:
                    try:
                        # Calculate reconstruction error
                        reconstructed = model.predict(processed_data, verbose=0)
                        mse = np.mean(np.power(processed_data.values - reconstructed, 2), axis=1)[0]
                        
                        # Simple threshold-based prediction
                        threshold = 0.3
                        prediction = 1 if mse > threshold else 0
                        confidence = min(mse, 0.9)
                        
                        predictions[model_name] = {
                            'prediction': prediction,
                            'reconstruction_error': float(mse),
                            'confidence': float(confidence)
                        }
                    except:
                        predictions[model_name] = {
                            'prediction': 0,
                            'confidence': 0.5
                        }
                    
            except Exception as e:
                st.warning(f"Warning in {model_name} prediction: {str(e)}")
                predictions[model_name] = {
                    'prediction': 0,
                    'confidence': 0.5
                }
        
        # Ensemble prediction (majority vote)
        valid_preds = []
        valid_confs = []
        
        for model_name, pred_info in predictions.items():
            if pred_info and 'prediction' in pred_info:
                valid_preds.append(pred_info['prediction'])
                valid_confs.append(pred_info.get('confidence', 0.5))
        
        if valid_preds:
            ensemble_pred = 1 if sum(valid_preds) > len(valid_preds)/2 else 0
            if ensemble_pred == 1:
                ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 1]) / max(1, sum(valid_preds))
            else:
                ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 0]) / max(1, len(valid_preds) - sum(valid_preds))
        else:
            ensemble_pred = 0
            ensemble_conf = 0.5
        
        predictions['ensemble'] = {
            'prediction': ensemble_pred,
            'confidence': ensemble_conf
        }
        
        return predictions
    
    def predict_batch_with_actual(self, batch_df):
        """Make predictions for batch input and compare with actual values"""
        results = []
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Preprocess the entire batch first
        processed_data = self.preprocess_input(batch_df, is_dataframe=True)
        if processed_data is None:
            return pd.DataFrame(), None, None
        
        # Get patient IDs and actual values if they exist
        patient_ids = getattr(self, 'temp_patient_ids', None)
        actual_values = getattr(self, 'temp_actual_values', None)
        
        has_actual = actual_values is not None
        
        # Make predictions for each row
        for idx in range(len(processed_data)):
            status_text.text(f"Processing patient {idx + 1}/{len(processed_data)}...")
            
            # Get single row for prediction
            row_data = processed_data.iloc[idx:idx+1]
            
            # Make predictions with each model
            predictions = {}
            
            for model_name, model in self.models.items():
                try:
                    if model_name == 'kmeans':
                        cluster_label = model.predict(row_data)[0]
                        # Map cluster to CKD/Non-CKD
                        if self.results:
                            mapping = self.results.get('evaluation_results', {}).get('kmeans', {}).get('cluster_mapping', {})
                            prediction = mapping.get(str(cluster_label), 0)
                        else:
                            prediction = 1 if cluster_label == 1 else 0
                        predictions[model_name] = {
                            'prediction': int(prediction),
                            'confidence': 0.95 if prediction == 1 else 0.05
                        }
                    
                    elif model_name == 'isolation_forest':
                        pred = model.predict(row_data)[0]
                        score = model.decision_function(row_data)[0]
                        predictions[model_name] = {
                            'prediction': 1 if pred == -1 else 0,
                            'confidence': min(max(abs(score) / 10, 0.1), 0.9)
                        }
                    
                    elif model_name == 'dbscan':
                        # For DBSCAN
                        try:
                            pred = model.fit_predict(row_data)[0]
                            predictions[model_name] = {
                                'prediction': 1 if pred == -1 else 0,
                                'confidence': 0.8 if pred == -1 else 0.2
                            }
                        except:
                            predictions[model_name] = {
                                'prediction': 0,
                                'confidence': 0.5
                            }
                    
                    elif model_name == 'autoencoder' and model is not None:
                        try:
                            reconstructed = model.predict(row_data, verbose=0)
                            mse = np.mean(np.power(row_data.values - reconstructed, 2), axis=1)[0]
                            threshold = 0.3
                            prediction = 1 if mse > threshold else 0
                            confidence = min(mse, 0.9)
                            
                            predictions[model_name] = {
                                'prediction': prediction,
                                'confidence': float(confidence)
                            }
                        except:
                            predictions[model_name] = {
                                'prediction': 0,
                                'confidence': 0.5
                            }
                    
                except Exception as e:
                    predictions[model_name] = {
                        'prediction': 0,
                        'confidence': 0.5
                    }
            
            # Ensemble prediction
            valid_preds = [p['prediction'] for p in predictions.values() if 'prediction' in p]
            valid_confs = [p.get('confidence', 0.5) for p in predictions.values() if 'prediction' in p]
            
            if valid_preds:
                ensemble_pred = 1 if sum(valid_preds) > len(valid_preds)/2 else 0
                if ensemble_pred == 1:
                    ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 1]) / max(1, sum(valid_preds))
                else:
                    ensemble_conf = sum([c for p, c in zip(valid_preds, valid_confs) if p == 0]) / max(1, len(valid_preds) - sum(valid_preds))
            else:
                ensemble_pred = 0
                ensemble_conf = 0.5
            
            # Prepare result row
            if patient_ids is not None and idx < len(patient_ids):
                patient_id = patient_ids.iloc[idx]
            else:
                patient_id = idx + 1
            
            result = {
                'patient_id': patient_id,
                'ensemble_prediction': 'CKD' if ensemble_pred == 1 else 'Non-CKD',
                'ensemble_confidence': f"{ensemble_conf:.1%}"
            }
            
            # Add individual model predictions
            for model_name in ['kmeans', 'isolation_forest']:
                if model_name in predictions:
                    pred = predictions[model_name]['prediction']
                    result[f'{model_name}_prediction'] = 'CKD' if pred == 1 else 'Non-CKD'
            
            # Add actual value if available
            if has_actual and idx < len(actual_values):
                actual_val = actual_values.iloc[idx]
                if isinstance(actual_val, str):
                    actual_binary = 1 if 'ckd' in str(actual_val).lower() else 0
                    result['actual'] = 'CKD' if actual_binary == 1 else 'Non-CKD'
                else:
                    actual_binary = 1 if actual_val == 1 else 0
                    result['actual'] = 'CKD' if actual_binary == 1 else 'Non-CKD'
                
                result['correct'] = (ensemble_pred == actual_binary)
            
            results.append(result)
            
            progress_bar.progress((idx + 1) / len(processed_data))
        
        status_text.text("✅ Processing complete!")
        progress_bar.empty()
        
        results_df = pd.DataFrame(results)
        
        # Calculate accuracy if we have actual values
        if has_actual and 'correct' in results_df.columns:
            accuracy = results_df['correct'].mean() * 100
            
            # Create confusion matrix
            from sklearn.metrics import confusion_matrix
            y_true = [1 if a == 'CKD' else 0 for a in results_df['actual']]
            y_pred = [1 if p == 'CKD' else 0 for p in results_df['ensemble_prediction']]
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            
            return results_df, cm, accuracy
        
        return results_df, None, None

# Define the expected features for the UCI CKD dataset
EXPECTED_FEATURES = [
    'age', 'bp', 'sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'bgr',
    'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc', 'htn',
    'dm', 'cad', 'appet', 'pe', 'ane'
]

CATEGORICAL_FEATURES = {
    'rbc': ['normal', 'abnormal'],
    'pc': ['normal', 'abnormal'],
    'pcc': ['notpresent', 'present'],
    'ba': ['notpresent', 'present'],
    'htn': ['no', 'yes'],
    'dm': ['no', 'yes'],
    'cad': ['no', 'yes'],
    'appet': ['good', 'poor'],
    'pe': ['no', 'yes'],
    'ane': ['no', 'yes']
}

def create_single_prediction_form():
    """Create form for single prediction"""
    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("👤 Demographic Information")
            age = st.slider("Age (years)", 1, 100, 50)
            bp = st.slider("Blood Pressure (mm Hg)", 50, 200, 120)
            
        with col2:
            st.subheader("🧪 Laboratory Tests")
            sg = st.selectbox("Specific Gravity", [1.005, 1.010, 1.015, 1.020, 1.025], index=2)
            al = st.slider("Albumin (0-5)", 0, 5, 0)
            su = st.slider("Sugar (0-5)", 0, 5, 0)
            bgr = st.number_input("Blood Glucose Random (mg/dl)", 70, 500, 120)
        
        with col3:
            st.subheader("🔬 Clinical Features")
            hemo = st.slider("Hemoglobin (g/dl)", 3.0, 18.0, 12.0)
            pcv = st.slider("Packed Cell Volume (%)", 9, 54, 40)
            rc = st.number_input("Red Blood Cell Count (million/mm³)", 2.0, 8.0, 4.5)
            sc = st.number_input("Serum Creatinine (mg/dl)", 0.4, 15.0, 1.0)
        
        # Additional features in expander
        with st.expander("📋 Additional Clinical Parameters"):
            col4, col5 = st.columns(2)
            with col4:
                bu = st.number_input("Blood Urea (mg/dl)", 10, 300, 40)
                sod = st.number_input("Sodium (mEq/L)", 111, 150, 140)
                pot = st.number_input("Potassium (mEq/L)", 2.5, 8.0, 4.0)
                wc = st.number_input("White Blood Cell Count", 3800, 26400, 7800)
            with col5:
                st.write("**Categorical Features:**")
                rbc = st.selectbox("Red Blood Cells", ["normal", "abnormal"])
                pc = st.selectbox("Pus Cells", ["normal", "abnormal"])
                pcc = st.selectbox("Pus Cell Clumps", ["notpresent", "present"])
                ba = st.selectbox("Bacteria", ["notpresent", "present"])
                htn = st.selectbox("Hypertension", ["no", "yes"])
                dm = st.selectbox("Diabetes Mellitus", ["no", "yes"])
                cad = st.selectbox("Coronary Artery Disease", ["no", "yes"])
                appet = st.selectbox("Appetite", ["good", "poor"])
                pe = st.selectbox("Pedal Edema", ["no", "yes"])
                ane = st.selectbox("Anemia", ["no", "yes"])
        
        # Submit button
        submitted = st.form_submit_button("🔍 Predict CKD", use_container_width=True)
        
        if submitted:
            # Prepare input data
            input_data = {
                'age': age,
                'bp': bp,
                'sg': sg,
                'al': al,
                'su': su,
                'rbc': rbc,
                'pc': pc,
                'pcc': pcc,
                'ba': ba,
                'bgr': bgr,
                'bu': bu,
                'sc': sc,
                'sod': sod,
                'pot': pot,
                'hemo': hemo,
                'pcv': pcv,
                'wc': wc,
                'rc': rc,
                'htn': htn,
                'dm': dm,
                'cad': cad,
                'appet': appet,
                'pe': pe,
                'ane': ane
            }
            
            return input_data
    
    return None

def create_batch_upload_section():
    """Create batch upload section"""
    st.subheader("📁 Batch Prediction")
    
    # Create sample template
    with st.expander("📋 Download Sample Template"):
        st.write("Download this template CSV file and fill with your patient data:")
        
        # Create sample data structure
        sample_data = {}
        for feature in EXPECTED_FEATURES:
            if feature in CATEGORICAL_FEATURES:
                sample_data[feature] = [CATEGORICAL_FEATURES[feature][0]]  # Use first option
            elif feature == 'sg':
                sample_data[feature] = [1.015]
            elif feature in ['age', 'bp', 'bgr', 'bu', 'pcv', 'wc']:
                sample_data[feature] = [50]
            elif feature in ['hemo', 'rc']:
                sample_data[feature] = [12.0]
            elif feature == 'sc':
                sample_data[feature] = [1.0]
            elif feature == 'sod':
                sample_data[feature] = [140]
            elif feature == 'pot':
                sample_data[feature] = [4.0]
            else:
                sample_data[feature] = [0]
        
        sample_df = pd.DataFrame(sample_data)
        
        # Add id and classification columns
        sample_df.insert(0, 'id', [1])
        sample_df['classification'] = ['ckd']
        
        csv = sample_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Template CSV",
            data=csv,
            file_name="ckd_prediction_template.csv",
            mime="text/csv"
        )
    
    uploaded_file = st.file_uploader(
        "Upload CSV file with patient data",
        type=['csv'],
        help=f"Upload CSV with columns: id, {', '.join(EXPECTED_FEATURES)}, classification"
    )
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.success(f"✅ File uploaded successfully! {len(batch_df)} records found.")
            
            # Show preview
            with st.expander("👁️ Preview Uploaded Data"):
                st.dataframe(batch_df.head(10), use_container_width=True)
                
                # Basic validation
                st.write("**Data Validation:**")
                
                # Check for required columns
                missing_features = [f for f in EXPECTED_FEATURES if f not in batch_df.columns]
                if missing_features:
                    st.error(f"❌ Missing features: {', '.join(missing_features)}")
                else:
                    st.success(f"✓ All {len(EXPECTED_FEATURES)} features present")
                
                # Check for id and classification
                has_id = 'id' in batch_df.columns
                has_class = 'classification' in batch_df.columns or 'class' in batch_df.columns or 'target' in batch_df.columns
                
                if has_id:
                    st.success("✓ ID column present")
                else:
                    st.warning("⚠️ ID column missing (optional)")
                
                if has_class:
                    st.success("✓ Target column present (for comparison)")
                else:
                    st.info("ℹ️ Target column not found (predictions only)")
            
            return batch_df
            
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")
    
    return None

def display_prediction_results(predictions, input_data, model_manager):
    """Display prediction results with visualizations"""
    
    if predictions is None:
        st.error("Prediction failed. Please check input data.")
        return
    
    # Create tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Prediction Summary", "🔬 Model Details", "📈 Stage Analysis", "💡 Recommendations"])
    
    with tab1:
        # Prediction Summary
        ensemble_pred = predictions['ensemble']['prediction']
        confidence = predictions['ensemble']['confidence']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Prediction Card
            st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
            if ensemble_pred == 1:
                st.error("## ⚠️ CKD DETECTED")
                st.metric("Risk Level", "HIGH", delta="Positive", delta_color="inverse")
                st.progress(confidence, text=f"Confidence: {confidence:.1%}")
            else:
                st.success("## ✅ NO CKD DETECTED")
                st.metric("Risk Level", "LOW", delta="Negative", delta_color="normal")
                st.progress(confidence, text=f"Confidence: {confidence:.1%}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            # Model Agreement
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("🤝 Model Consensus")
            
            model_preds = []
            for model_name, pred in predictions.items():
                if model_name != 'ensemble' and pred is not None and 'prediction' in pred:
                    model_preds.append({
                        'Model': model_name.upper(),
                        'Prediction': 'CKD' if pred['prediction'] == 1 else 'Non-CKD',
                        'Confidence': f"{pred.get('confidence', 0):.1%}"
                    })
            
            if model_preds:
                df_models = pd.DataFrame(model_preds)
                st.dataframe(df_models, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Confidence Visualization
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📈 Model Confidence Levels")
        
        model_data = []
        for model_name, pred in predictions.items():
            if model_name != 'ensemble' and pred is not None and 'prediction' in pred:
                model_data.append({
                    'model': model_name.upper(),
                    'confidence': pred.get('confidence', 0),
                    'prediction': pred['prediction']
                })
        
        if model_data:
            df_confidence = pd.DataFrame(model_data)
            
            fig = px.bar(
                df_confidence,
                x='model',
                y='confidence',
                color='prediction',
                color_discrete_map={1: '#EF4444', 0: '#10B981'},
                labels={'confidence': 'Confidence', 'model': 'Model'},
                title="Model Prediction Confidences",
                text_auto='.1%'
            )
            
            fig.update_layout(
                yaxis=dict(range=[0, 1], tickformat=".0%"),
                showlegend=False,
                height=350
            )
            
            fig.update_traces(textfont_size=12, textangle=0)
            st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        # Model Details
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🔬 Individual Model Predictions")
        
        model_cols = st.columns(3)
        
        model_info = {
            'kmeans': "Clustering-based algorithm",
            'isolation_forest': "Anomaly detection",
            'dbscan': "Density-based clustering",
            'autoencoder': "Reconstruction error"
        }
        
        idx = 0
        for model_name, pred in predictions.items():
            if model_name != 'ensemble' and pred is not None and 'prediction' in pred:
                with model_cols[idx % 3]:
                    if pred['prediction'] == 1:
                        st.error(f"**{model_name.upper()}**\n\n🔴 CKD Detected\n\n📊 Confidence: {pred.get('confidence', 0):.1%}")
                    else:
                        st.success(f"**{model_name.upper()}**\n\n🟢 No CKD\n\n📊 Confidence: {pred.get('confidence', 0):.1%}")
                idx += 1
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab3:
        # Stage Analysis
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📈 CKD Stage Estimation")
        
        # Simplified stage estimation
        serum_creatinine = float(input_data.get('sc', 1.0))
        
        stages = {
            1: "Stage 1: Kidney damage with normal GFR (≥90)",
            2: "Stage 2: Mild reduction in GFR (60-89)",
            3: "Stage 3: Moderate reduction in GFR (30-59)",
            4: "Stage 4: Severe reduction in GFR (15-29)",
            5: "Stage 5: Kidney failure (<15)"
        }
        
        # Estimate stage based on creatinine
        if serum_creatinine < 1.2:
            stage = 1
            eGFR = 90
        elif serum_creatinine < 1.5:
            stage = 2
            eGFR = 75
        elif serum_creatinine < 2.0:
            stage = 3
            eGFR = 50
        elif serum_creatinine < 4.0:
            stage = 4
            eGFR = 25
        else:
            stage = 5
            eGFR = 10
        
        stage_info = {
            'stage': stage,
            'stage_description': stages[stage],
            'eGFR_estimate': eGFR,
            'serum_creatinine': serum_creatinine
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Stage Card
            stage = stage_info['stage']
            stage_colors = {
                1: '#10B981',
                2: '#22C55E',
                3: '#F59E0B',
                4: '#F97316',
                5: '#EF4444'
            }
            
            st.markdown(f'<div class="stage-card" style="border-left: 5px solid {stage_colors.get(stage, "#3B82F6")}">', unsafe_allow_html=True)
            st.markdown(f"### Stage {stage}")
            st.markdown(f"**{stage_info['stage_description']}**")
            st.markdown(f"**Estimated eGFR:** {stage_info['eGFR_estimate']} mL/min/1.73m²")
            st.markdown(f"**Serum Creatinine:** {stage_info['serum_creatinine']} mg/dl")
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            # Stage Visualization Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=stage,
                title={'text': "CKD Stage", 'font': {'size': 24}},
                number={'font': {'size': 40}},
                domain={'x': [0, 1], 'y': [0, 1]},
                gauge={
                    'axis': {'range': [1, 5], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': stage_colors.get(stage, "darkblue"), 'thickness': 0.3},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [1, 1.5], 'color': '#10B981'},
                        {'range': [1.5, 2.5], 'color': '#22C55E'},
                        {'range': [2.5, 3.5], 'color': '#F59E0B'},
                        {'range': [3.5, 4.5], 'color': '#F97316'},
                        {'range': [4.5, 5], 'color': '#EF4444'}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': stage
                    }
                }
            ))
            
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab4:
        # Recommendations
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("💡 Clinical Recommendations")
        
        ensemble_pred = predictions['ensemble']['prediction']
        
        if ensemble_pred == 1:
            st.error("## 🚨 Patient requires clinical attention!")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🩺 Recommended Actions:")
                st.markdown("""
                1. **Refer to nephrologist**
                2. **Schedule renal ultrasound**
                3. **Complete urinalysis**
                4. **Monitor blood pressure**
                5. **Review medications**
                """)
            
            with col2:
                st.markdown("### 📋 Required Tests:")
                st.markdown("""
                - **Renal function panel**
                - **Urine protein test**
                - **Renal ultrasound**
                - **HbA1c (if diabetic)**
                - **Lipid profile**
                """)
        
        else:
            st.success("## ✅ Patient appears healthy")
            
            st.markdown("### 🛡️ Preventive Measures:")
            st.markdown("""
            #### Regular Monitoring:
            1. **Annual kidney function tests**
            2. **Regular blood pressure checks**
            3. **Urinalysis if symptoms appear**
            4. **Blood sugar monitoring if at risk**
            
            #### Healthy Lifestyle:
            - Maintain healthy blood pressure
            - Control blood sugar if diabetic
            - Stay hydrated
            - Avoid unnecessary medications
            - Regular exercise
            """)
        
        st.markdown('</div>', unsafe_allow_html=True)

def display_batch_results_with_actual(batch_results, confusion_matrix=None, accuracy=None):
    """Display batch prediction results with actual vs predicted comparison"""
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Batch Prediction Summary")
    
    # Summary statistics
    total_patients = len(batch_results)
    
    # Check if we have actual values
    has_actual = 'actual' in batch_results.columns
    
    if has_actual:
        ckd_count = sum(batch_results['actual'] == 'CKD')
        non_ckd_count = total_patients - ckd_count
        correct_count = sum(batch_results['correct']) if 'correct' in batch_results.columns else 0
    else:
        ckd_count = sum(batch_results['ensemble_prediction'] == 'CKD')
        non_ckd_count = total_patients - ckd_count
        correct_count = None
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Patients", total_patients)
    with col2:
        if has_actual:
            st.metric("Actual CKD", ckd_count, f"{ckd_count/total_patients*100:.1f}%")
        else:
            st.metric("Predicted CKD", ckd_count, f"{ckd_count/total_patients*100:.1f}%")
    with col3:
        if has_actual and correct_count is not None:
            st.metric("Correct", correct_count, f"{correct_count/total_patients*100:.1f}%")
        else:
            st.metric("Non-CKD", non_ckd_count, f"{non_ckd_count/total_patients*100:.1f}%")
    
    # Display accuracy if available
    if accuracy is not None:
        st.success(f"🎯 **Overall Accuracy: {accuracy:.2f}%**")
    
    # Display confusion matrix if available
    if confusion_matrix is not None:
        st.subheader("📈 Confusion Matrix")
        
        # Create heatmap
        fig = px.imshow(
            confusion_matrix,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['Non-CKD', 'CKD'],
            y=['Non-CKD', 'CKD'],
            text_auto=True,
            color_continuous_scale='Blues'
        )
        
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted Label",
            yaxis_title="Actual Label",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Display detailed results
    st.subheader("📋 Detailed Results")
    
    # Show only relevant columns
    display_columns = ['patient_id', 'ensemble_prediction', 'ensemble_confidence']
    if 'kmeans_prediction' in batch_results.columns:
        display_columns.append('kmeans_prediction')
    if 'isolation_forest_prediction' in batch_results.columns:
        display_columns.append('isolation_forest_prediction')
    if has_actual:
        display_columns.extend(['actual', 'correct'])
    
    display_df = batch_results[display_columns].head(20)  # Show first 20 only
    
    st.dataframe(display_df, use_container_width=True, height=300)
    
    if len(batch_results) > 20:
        st.info(f"Showing 20 of {len(batch_results)} records. Download full results below.")
    
    # Visualization
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Prediction Distribution', 'Model Performance'),
        specs=[[{'type': 'pie'}, {'type': 'bar'}]]
    )
    
    # Pie chart
    fig.add_trace(
        go.Pie(
            labels=['CKD', 'Non-CKD'],
            values=[ckd_count, non_ckd_count],
            hole=0.4,
            marker_colors=['#EF4444', '#10B981'],
            textinfo='label+percent'
        ),
        row=1, col=1
    )
    
    # Bar chart for model comparison
    model_data = []
    if 'kmeans_prediction' in batch_results.columns:
        kmeans_ckd = sum(batch_results['kmeans_prediction'] == 'CKD')
        model_data.append(('K-Means', kmeans_ckd, total_patients - kmeans_ckd))
    
    if 'isolation_forest_prediction' in batch_results.columns:
        iso_ckd = sum(batch_results['isolation_forest_prediction'] == 'CKD')
        model_data.append(('Isolation Forest', iso_ckd, total_patients - iso_ckd))
    
    if model_data:
        models = [m[0] for m in model_data]
        ckd_counts = [m[1] for m in model_data]
        non_ckd_counts = [m[2] for m in model_data]
        
        fig.add_trace(
            go.Bar(name='CKD', x=models, y=ckd_counts, marker_color='#EF4444'),
            row=1, col=2
        )
        fig.add_trace(
            go.Bar(name='Non-CKD', x=models, y=non_ckd_counts, marker_color='#10B981'),
            row=1, col=2
        )
    
    fig.update_layout(
        height=400,
        barmode='stack',
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Download section
    st.subheader("📥 Export Results")
    
    col_d1, col_d2 = st.columns(2)
    
    with col_d1:
        # Download as CSV
        csv = batch_results.to_csv(index=False)
        st.download_button(
            label="📊 Download CSV Results",
            data=csv,
            file_name=f"ckd_batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col_d2:
        # Generate summary report
        summary_report = f"""
        CKD BATCH PREDICTION REPORT
        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        SUMMARY:
        - Total Patients: {total_patients}
        - CKD Detected: {ckd_count} ({ckd_count/total_patients*100:.1f}%)
        - Non-CKD: {non_ckd_count} ({non_ckd_count/total_patients*100:.1f}%)
        """
        
        if accuracy is not None:
            summary_report += f"- Accuracy: {accuracy:.2f}%\n"
        
        summary_report += """
        
        NOTE:
        This report is generated by the CKD Prediction System.
        All predictions should be verified by medical professionals.
        """
        
        st.download_button(
            label="📄 Download Summary Report",
            data=summary_report,
            file_name=f"ckd_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    st.markdown('</div>', unsafe_allow_html=True)

def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Chronic Kidney Disease Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Initialize model manager
    with st.spinner("🔍 Loading prediction models..."):
        model_manager = CKDModelManager()
    
    # Sidebar
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/3067/3067256.png", width=100)
        st.markdown('<h3 class="sub-header">Navigation</h3>', unsafe_allow_html=True)
        
        page = st.radio(
            "Select Mode",
            ["🔍 Single Prediction", "📁 Batch Prediction", "📊 Model Insights", "ℹ️ About"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Model info card
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 📊 Model Information")
        
        if hasattr(model_manager, 'selected_features') and model_manager.selected_features:
            st.markdown(f"**Selected Features:** {len(model_manager.selected_features)}")
        
        if model_manager.best_method:
            st.markdown(f"**Best Model:** {model_manager.best_method.upper()}")
        
        if model_manager.best_accuracy > 0:
            st.markdown(f"**Best Accuracy:** {model_manager.best_accuracy*100:.1f}%")
        
        # Count loaded models
        if hasattr(model_manager, 'models'):
            loaded_count = len([m for m in model_manager.models.values() if m is not None])
            st.markdown(f"**Loaded Models:** {loaded_count}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Instructions
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 💡 Instructions")
        st.markdown("""
        1. **Single Prediction:** Fill form for one patient
        2. **Batch Prediction:** Upload CSV with patient data
        3. **CSV should include:** All 24 features + id + classification
        4. **Categorical features:** Use 'normal/abnormal', 'yes/no', etc.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Main content
    if page == "🔍 Single Prediction":
        st.markdown('<h2 class="sub-header">Single Patient Prediction</h2>', unsafe_allow_html=True)
        
        if not hasattr(model_manager, 'models') or not model_manager.models:
            st.error("❌ No models loaded. Please train models first.")
            return
        
        # Prediction form
        st.markdown("### 👤 Enter Patient Information")
        input_data = create_single_prediction_form()
        
        if input_data:
            with st.spinner("🔬 Analyzing patient data..."):
                predictions = model_manager.predict_single(input_data)
                
            if predictions:
                display_prediction_results(predictions, input_data, model_manager)
    
    elif page == "📁 Batch Prediction":
        st.markdown('<h2 class="sub-header">Batch Patient Analysis</h2>', unsafe_allow_html=True)
        
        if not hasattr(model_manager, 'models') or not model_manager.models:
            st.error("❌ No models loaded. Please train models first.")
            return
        
        # Batch upload
        batch_df = create_batch_upload_section()
        
        if batch_df is not None:
            if st.button("🚀 Run Batch Prediction", use_container_width=True):
                if len(batch_df) > 100:
                    st.warning(f"⚠️ Large dataset ({len(batch_df)} patients). Processing...")
                
                with st.spinner(f"📊 Processing {len(batch_df)} patients..."):
                    batch_results, cm, accuracy = model_manager.predict_batch_with_actual(batch_df)
                    
                if not batch_results.empty:
                    display_batch_results_with_actual(batch_results, cm, accuracy)
    
    elif page == "📊 Model Insights":
        st.markdown('<h2 class="sub-header">Model Performance & Insights</h2>', unsafe_allow_html=True)
        
        # Display model performance
        if hasattr(model_manager, 'results') and model_manager.results:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("📊 Model Performance")
            
            eval_results = model_manager.results.get('evaluation_results', {})
            
            if eval_results:
                metrics_data = []
                for model_name, results in eval_results.items():
                    metrics_data.append({
                        'Model': model_name.upper(),
                        'Accuracy': f"{results.get('accuracy', 0)*100:.1f}%",
                        'Clusters': results.get('n_clusters', 'N/A')
                    })
                
                metrics_df = pd.DataFrame(metrics_data)
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                
                # Performance chart
                fig = px.bar(
                    metrics_df,
                    x='Model',
                    y=[float(acc.strip('%')) for acc in metrics_df['Accuracy']],
                    title="Model Accuracy Comparison",
                    labels={'y': 'Accuracy (%)'},
                    color=[float(acc.strip('%')) for acc in metrics_df['Accuracy']],
                    color_continuous_scale='Blues',
                    text='Accuracy'
                )
                
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
    
    elif page == "ℹ️ About":
        st.markdown('<h2 class="sub-header">About This Application</h2>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="card">
        <h3>🎯 Application Overview</h3>
        <p>This dashboard provides a comprehensive tool for predicting Chronic Kidney Disease (CKD) 
        using unsupervised machine learning models.</p>
        
        <h3>✨ Features</h3>
        <ul>
            <li><strong>Single Patient Prediction:</strong> Analyze individual cases</li>
            <li><strong>Batch Processing:</strong> Analyze multiple patients</li>
            <li><strong>Actual vs Predicted:</strong> Compare with ground truth</li>
            <li><strong>CKD Stage Estimation:</strong> Stages 1-5</li>
            <li><strong>Model Insights:</strong> Performance metrics</li>
        </ul>
        
        <h3>🔬 Methodology</h3>
        <p><strong>Based on:</strong> "A Comprehensive Unsupervised Framework for CKD Prediction"</p>
        <p><strong>Authors:</strong> L. Antony et al. | <strong>Journal:</strong> IEEE Access</p>
        <p><strong>Models:</strong> K-Means, Isolation Forest, DBSCAN, Autoencoder</p>
        <p><strong>Dataset:</strong> UCI CKD Dataset (400 patients, 24 features)</p>
        
        <h3>📊 Data Requirements</h3>
        <p>For batch prediction, CSV should include:</p>
        <ul>
            <li><strong>id:</strong> Patient identifier</li>
            <li><strong>24 clinical features:</strong> Age, BP, SG, AL, SU, RBC, PC, etc.</li>
            <li><strong>classification:</strong> ckd or notckd (for comparison)</li>
        </ul>
        
        <h3>⚠️ Disclaimer</h3>
        <p>This tool is for <strong>assistive purposes only</strong>. All predictions should be verified by 
        qualified medical professionals.</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
>>>>>>> 204fea3 (Add CKD ML application files)
    main()