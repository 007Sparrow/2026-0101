"""
Phishing Detector Module
Implements core phishing email detection logic combining traditional rules and ML models.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             classification_report, confusion_matrix, roc_auc_score, 
                             roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import pickle
from typing import Dict, Any, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns


class PhishingDetector:
    """
    Core phishing email detection class that combines traditional rules and ML models.
    """

    def __init__(self):
        """Initialize the PhishingDetector."""
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_columns = None

    def train_model(self, features_df: pd.DataFrame, labels: pd.Series, 
                    method: str = 'ensemble') -> Dict[str, Any]:
        """
        Train the phishing detection model with improved preprocessing and evaluation.
        
        Args:
            features_df (pd.DataFrame): DataFrame containing extracted features
            labels (pd.Series): Series containing labels (0 for legitimate, 1 for phishing)
            method (str): Training method ('traditional', 'ensemble', 'hybrid')
            
        Returns:
            Dict[str, Any]: Training results
        """
        # Store feature column names
        self.feature_columns = features_df.columns.tolist()
        
        # Handle class imbalance using stratified split
        X_train, X_test, y_train, y_test = train_test_split(
            features_df, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Standardize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame to maintain column names if needed
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=self.feature_columns)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=self.feature_columns)
        
        # Initialize and train the model based on method
        if method == 'ensemble':
            # Create ensemble of multiple models
            rf_model = RandomForestClassifier(n_estimators=200, max_depth=10, 
                                              min_samples_split=5, min_samples_leaf=2,
                                              random_state=42, n_jobs=-1)
            gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                  max_depth=6, random_state=42)
            lr_model = LogisticRegression(random_state=42, max_iter=1000)
            
            # Create voting classifier
            self.model = VotingClassifier(
                estimators=[('rf', rf_model), ('gb', gb_model), ('lr', lr_model)],
                voting='soft'
            )
        elif method == 'traditional':
            # Traditional Random Forest with optimized parameters
            self.model = RandomForestClassifier(n_estimators=200, max_depth=10, 
                                                min_samples_split=5, min_samples_leaf=2,
                                                random_state=42, n_jobs=-1)
        else:
            # Default to ensemble
            rf_model = RandomForestClassifier(n_estimators=200, max_depth=10, 
                                              min_samples_split=5, min_samples_leaf=2,
                                              random_state=42, n_jobs=-1)
            gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                                  max_depth=6, random_state=42)
            lr_model = LogisticRegression(random_state=42, max_iter=1000)
            
            self.model = VotingClassifier(
                estimators=[('rf', rf_model), ('gb', gb_model), ('lr', lr_model)],
                voting='soft'
            )
        
        # Train the model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate the model with multiple metrics
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1] if len(self.model.classes_) > 1 else self.model.predict(X_test_scaled)
        
        # Calculate multiple evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.5
        
        # Cross-validation score
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=cv, scoring='f1')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        # Mark as trained
        self.is_trained = True
        
        # Return comprehensive training results
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict whether an email is phishing or legitimate.
        
        Args:
            features (Dict[str, Any]): Dictionary containing extracted features
            
        Returns:
            Dict[str, Any]: Prediction results
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
            
        # Convert features to DataFrame with correct column order
        features_df = pd.DataFrame([features])
        
        # Ensure columns are in the same order as training data
        if self.feature_columns:
            features_df = features_df.reindex(columns=self.feature_columns, fill_value=0)
        
        # Scale features
        features_scaled = self.scaler.transform(features_df)
        features_scaled = pd.DataFrame(features_scaled, columns=self.feature_columns)
        
        # Make prediction
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        
        return {
            'prediction': int(prediction),  # 0 for legitimate, 1 for phishing
            'confidence': float(max(probability)),
            'probabilities': {
                'legitimate': float(probability[0]),
                'phishing': float(probability[1])
            }
        }

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
            
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to load the model from
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
            
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.is_trained = True

    def rule_based_detection(self, email_data: Dict[str, str]) -> Dict[str, Any]:
        """
        Apply rule-based detection methods.
        
        Args:
            email_data (Dict[str, str]): Dictionary containing email components
            
        Returns:
            Dict[str, Any]: Rule-based detection results
        """
        score = 0
        reasons = []
        
        # Check subject for suspicious keywords
        subject = email_data.get('subject', '').lower()
        suspicious_subject_keywords = ['urgent', 'verify', 'account', 'suspend', 'immediate', 'security', 'alert']
        for keyword in suspicious_subject_keywords:
            if keyword in subject:
                score += 1
                reasons.append(f"Suspicious keyword in subject: {keyword}")
                
        # Check for excessive exclamation marks
        if email_data.get('subject', '').count('!') > 3:
            score += 1
            reasons.append("Too many exclamation marks in subject")
            
        # Check body for suspicious keywords
        body = email_data.get('body', '').lower()
        suspicious_body_keywords = ['click here', 'verify account', 'update information', 'limited time', 
                                    'act now', 'confirm', 'login', 'password', 'sensitive']
        for keyword in suspicious_body_keywords:
            if keyword in body:
                score += 1
                reasons.append(f"Suspicious phrase in body: {keyword}")
                
        # Check for URLs
        urls = email_data.get('urls', '0')
        if urls != '0' and urls != '':
            score += 1
            reasons.append("Contains URLs")
            
        # Check for suspicious sender domain
        sender = email_data.get('sender', '').lower()
        if '@' in sender:
            domain = sender.split('@')[-1]
            suspicious_domains = ['.tk', '.ml', '.ga', '.cf']
            if any(dom in domain for dom in suspicious_domains):
                score += 2
                reasons.append(f"Suspicious sender domain: {domain}")
        
        # Determine if suspicious based on score
        is_phishing = score >= 2
        
        return {
            'is_phishing': is_phishing,
            'risk_score': score,
            'reasons': reasons
        }

    def evaluate_and_plot_results(self, results: Dict[str, Any], plot_path: str = None) -> None:
        """
        Evaluate and plot model results with multiple metrics.
        
        Args:
            results: Results from train_model function
            plot_path: Path to save the evaluation plots
        """
        y_test = results['y_test']
        y_pred = results['y_pred']
        y_pred_proba = results['y_pred_proba']
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Confusion Matrix
        sns.heatmap(
            results['confusion_matrix'], 
            annot=True, 
            fmt='d', 
            cmap='Blues', 
            ax=axes[0,0],
            xticklabels=['Legitimate', 'Phishing'],
            yticklabels=['Legitimate', 'Phishing']
        )
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_ylabel('True Label')
        axes[0,0].set_xlabel('Predicted Label')
        
        # 2. ROC Curve
        if len(np.unique(y_test)) > 1:  # Only plot if we have both classes
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            axes[0,1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.2f})')
            axes[0,1].plot([0, 1], [0, 1], 'k--', label='Random')
            axes[0,1].set_xlabel('False Positive Rate')
            axes[0,1].set_ylabel('True Positive Rate')
            axes[0,1].set_title('ROC Curve')
            axes[0,1].legend()
            axes[0,1].grid(True)
        
        # 3. Feature Importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            # Get top 10 most important features
            importances = self.model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]  # Top 10
            
            axes[1,0].bar(range(len(indices)), importances[indices])
            axes[1,0].set_title('Top 10 Feature Importances')
            axes[1,0].set_xlabel('Feature Index')
            axes[1,0].set_ylabel('Importance')
            axes[1,0].set_xticks(range(len(indices)))
            # Use feature names if available
            feature_names = [self.feature_columns[i] for i in indices] if self.feature_columns else [f'Feature {i}' for i in indices]
            axes[1,0].set_xticklabels(feature_names, rotation=45, ha="right")
        
        # 4. Metrics Summary
        metrics = {
            'Accuracy': results['accuracy'],
            'Precision': results['precision'],
            'Recall': results['recall'],
            'F1-Score': results['f1_score'],
            'ROC-AUC': results['roc_auc']
        }
        
        metrics_names = list(metrics.keys())
        metrics_values = list(metrics.values())
        
        bars = axes[1,1].bar(metrics_names, metrics_values, color=['blue', 'green', 'red', 'orange', 'purple'])
        axes[1,1].set_title('Evaluation Metrics')
        axes[1,1].set_ylabel('Score')
        axes[1,1].set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                          f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if plot_path:
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def main():
    """Main function for testing the PhishingDetector."""
    # This would typically be replaced with actual data
    print("PhishingDetector module initialized")


if __name__ == "__main__":
    main()