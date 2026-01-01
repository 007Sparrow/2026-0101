"""
Training script for phishing email detection model using llm-generated dataset.
This script processes datasets from llm-generated folder which contains only 'text' and 'label' columns.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import argparse
import sys
from typing import Dict, Any, Tuple
import warnings

# Add src directory to Python path to import modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.phishing_detector import PhishingDetector

# Filter warnings
warnings.filterwarnings('ignore')

def load_llm_dataset(dataset_path: str) -> pd.DataFrame:
    """
    Load phishing and legitimate email datasets from llm-generated path.
    LLM-generated datasets have only 'text' and 'label' columns.
    
    Args:
        dataset_path (str): Path to the dataset directory containing legit.csv and phishing.csv
        
    Returns:
        pd.DataFrame: Merged dataset with emails and labels
    """
    print(f"正在从以下路径加载LLM生成的数据集: {dataset_path}")
    
    # Load legitimate emails
    legit_path = os.path.join(dataset_path, 'legit.csv')
    if os.path.exists(legit_path):
        try:
            df_legit = pd.read_csv(
                legit_path,
                sep=',',  # 明确指定分隔符
                quotechar='"',  # 指定引号字符
                on_bad_lines='skip',  # 跳过无法解析的行
                header=0  # 假设第一行是列名
            )
            print(f"已从 {legit_path} 加载 {len(df_legit)} 条LLM生成的正常邮件")
        except Exception as e:
            print(f"读取 {legit_path} 时出错: {e}")
            df_legit = pd.DataFrame()
    else:
        print(f"警告: {legit_path} 不存在。跳过正常邮件加载。")
        df_legit = pd.DataFrame()
    
    # Load phishing emails
    phishing_path = os.path.join(dataset_path, 'phishing.csv')
    if os.path.exists(phishing_path):
        try:
            df_phishing = pd.read_csv(
                phishing_path,
                sep=',',  # 明确指定分隔符
                quotechar='"',  # 指定引号字符
                on_bad_lines='skip',  # 跳过无法解析的行
                header=0  # 假设第一行是列名
            )
            print(f"已从 {phishing_path} 加载 {len(df_phishing)} 条LLM生成的钓鱼邮件")
        except Exception as e:
            print(f"读取 {phishing_path} 时出错: {e}")
            df_phishing = pd.DataFrame()
    else:
        print(f"警告: {phishing_path} 不存在。跳过钓鱼邮件加载。")
        df_phishing = pd.DataFrame()
    
    # Merge datasets
    if df_legit.empty and df_phishing.empty:
        raise ValueError(f"在 {dataset_path} 中未找到数据")
    elif df_legit.empty:
        df = df_phishing
    elif df_phishing.empty:
        df = df_legit
    else:
        df = pd.concat([df_legit, df_phishing], ignore_index=True)
    
    print(f"LLM生成数据集中的邮件总数: {len(df)}")
    if 'label' in df.columns:
        phishing_ratio = df['label'].mean()
        print(f"钓鱼邮件: {df['label'].sum()} ({phishing_ratio*100:.2f}%)")
    
    return df


def validate_llm_dataset(df: pd.DataFrame) -> bool:
    """
    Validate that the LLM dataset has the required columns and both classes.
    
    Args:
        df (pd.DataFrame): Dataset to validate
        
    Returns:
        bool: True if dataset is valid, False otherwise
    """
    required_columns = ['text', 'label']
    
    # Check if required columns exist
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"错误: LLM数据集缺少必需的列: {missing_columns}")
        return False
    
    # Check if dataset has both classes
    if 'label' in df.columns:
        unique_labels = df['label'].unique()
        if len(unique_labels) < 2:
            print(f"错误: LLM数据集只包含一个类别: {unique_labels}")
            return False
    
    # Check if there are sufficient samples
    if len(df) < 10:  # Minimum 10 samples for training
        print(f"错误: LLM数据集只有 {len(df)} 个样本，不足以进行训练")
        return False
    
    return True


def extract_text_features(df: pd.DataFrame) -> Tuple[np.ndarray, pd.Series]:
    """
    Extract text features using TF-IDF vectorization.
    
    Args:
        df (pd.DataFrame): Dataset with 'text' and 'label' columns
        
    Returns:
        Tuple[np.ndarray, pd.Series]: Features array and labels Series
    """
    print("正在从文本数据中提取TF-IDF特征...")
    
    # Initialize TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=5000,  # Limit to top 5000 features
        stop_words='english',  # Remove common English stop words
        ngram_range=(1, 2),  # Use both unigrams and bigrams
        lowercase=True,
        strip_accents='ascii'
    )
    
    # Extract text and labels
    texts = df['text'].fillna('').astype(str)
    labels = df['label'].reset_index(drop=True)
    
    # Check for NaN values in labels
    if labels.isna().any():
        print(f"警告: 标签中发现 {labels.isna().sum()} 个NaN值，用0填充。")
        labels = labels.fillna(0)
    
    # Fit and transform the text data
    features = vectorizer.fit_transform(texts)
    
    print(f"TF-IDF特征提取完成。特征矩阵形状: {features.shape}")
    
    # Save the vectorizer for later use during inference
    vectorizer_path = os.path.join('model', 'checkpoints', 'llm_tfidf_vectorizer.pkl')
    os.makedirs(os.path.dirname(vectorizer_path), exist_ok=True)
    import pickle
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"TF-IDF向量化器已保存到: {vectorizer_path}")
    
    return features, labels


def train_llm_model(features, labels, method: str = 'ensemble', 
                   output_dir: str = 'model/checkpoints') -> Dict[str, Any]:
    """
    Train the phishing detection model on LLM-generated dataset.
    
    Args:
        features: TF-IDF features extracted from text
        labels (pd.Series): Labels for the emails
        method (str): Training method ('traditional', 'ensemble')
        output_dir (str): Directory to save the model
        
    Returns:
        Dict[str, Any]: Training results
    """
    print(f"正在使用方法: {method} 训练LLM数据集模型")
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Initialize and train the model based on method
    if method == 'traditional':
        model = LogisticRegression(random_state=42, max_iter=1000)
    elif method == 'ensemble':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"未知的训练方法: {method}")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]  # Probability of positive class
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'model': model
    }
    
    print("LLM数据集模型训练完成!")
    print(f"准确率: {results['accuracy']:.4f}")
    print(f"精确率: {results['precision']:.4f}")
    print(f"召回率: {results['recall']:.4f}")
    print(f"F1分数: {results['f1_score']:.4f}")
    print(f"ROC曲线下面积: {results['roc_auc']:.4f}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate model filename
    model_filename = f"phishing_detection_model_llm_{method}.pkl"
    model_path = os.path.join(output_dir, model_filename)
    
    # Save the model
    import pickle
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"LLM数据集模型已保存到: {model_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='训练LLM生成数据集的钓鱼邮件检测模型')
    parser.add_argument('--method', type=str, default='ensemble',
                        choices=['traditional', 'ensemble'],
                        help='使用的训练方法 (默认: ensemble)')
    parser.add_argument('--output-dir', type=str, default='model/checkpoints',
                        help='保存训练模型的目录 (默认: model/checkpoints)')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='用于测试的数据集比例 (默认: 0.2)')
    
    args = parser.parse_args()
    
    print("开始LLM生成数据集的钓鱼邮件检测模型训练...")
    print(f"训练方法: {args.method}")
    print(f"输出目录: {args.output_dir}")
    
    # Define dataset path (only llm-generated)
    llm_gen_path = os.path.join('dataset', 'llm-generated')
    
    # Load the LLM dataset
    df = load_llm_dataset(llm_gen_path)
    
    # Validate dataset
    if not validate_llm_dataset(df):
        print("LLM数据集验证失败。程序退出。")
        return 1
    
    # Extract text features
    features, labels = extract_text_features(df)
    
    # Train and evaluate the model
    results = train_llm_model(
        features, labels,
        method=args.method,
        output_dir=args.output_dir
    )
    
    print("\nLLM数据集训练成功完成!")
    print(f"最终指标:")
    print(f"  准确率:  {results['accuracy']:.4f}")
    print(f"  精确率: {results['precision']:.4f}")
    print(f"  召回率:    {results['recall']:.4f}")
    print(f"  F1分数:  {results['f1_score']:.4f}")
    print(f"  ROC曲线下面积:   {results['roc_auc']:.4f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())