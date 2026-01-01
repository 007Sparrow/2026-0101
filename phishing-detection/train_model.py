"""
Training script for phishing email detection model.
This script processes datasets from human-generated and llm-generated folders,
extracts features using FeatureExtractor, and trains a model using PhishingDetector.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import argparse
import sys
from typing import Dict, Any, Tuple
import warnings

# Add src directory to Python path to import modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
# 直接导入失败，尝试从src模块导入
from src.feature_extractor import FeatureExtractor
from src.phishing_detector import PhishingDetector

# Filter warnings
warnings.filterwarnings('ignore')

def load_and_merge_dataset(dataset_path: str) -> pd.DataFrame:
    """
    Load and merge phishing and legitimate email datasets from the specified path.
    
    Args:
        dataset_path (str): Path to the dataset directory containing legit.csv and phishing.csv
        
    Returns:
        pd.DataFrame: Merged dataset with emails and labels
    """
    print(f"正在从以下路径加载数据集: {dataset_path}")
    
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
            df_legit['label'] = 0  # Legitimate emails have label 0
            print(f"已从 {legit_path} 加载 {len(df_legit)} 条正常邮件")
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
            df_phishing['label'] = 1  # Phishing emails have label 1
            print(f"已从 {phishing_path} 加载 {len(df_phishing)} 条钓鱼邮件")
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
    
    print(f"数据集中的邮件总数: {len(df)}")
    phishing_ratio = df['label'].mean()
    print(f"钓鱼邮件: {df['label'].sum()} ({phishing_ratio*100:.2f}%)")
    
    return df


def validate_dataset(df: pd.DataFrame) -> bool:
    """
    Validate that the dataset has the required columns and both classes.
    
    Args:
        df (pd.DataFrame): Dataset to validate
        
    Returns:
        bool: True if dataset is valid, False otherwise
    """
    required_columns = ['sender', 'receiver', 'subject', 'body', 'urls', 'label']
    
    # Check if required columns exist
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"错误: 缺少必需的列: {missing_columns}")
        return False
    
    # Check if dataset has both classes
    unique_labels = df['label'].unique()
    if len(unique_labels) < 2:
        print(f"错误: 数据集只包含一个类别: {unique_labels}")
        return False
    
    # Check if there are sufficient samples
    if len(df) < 10:  # Minimum 10 samples for training
        print(f"错误: 数据集只有 {len(df)} 个样本，不足以进行训练")
        return False
    
    return True


def extract_features_from_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract features from the dataset using FeatureExtractor.
    
    Args:
        df (pd.DataFrame): Dataset with email data
        
    Returns:
        Tuple[pd.DataFrame, pd.Series]: Features DataFrame and labels Series
    """
    print("正在从数据集中提取特征...")
    
    # Initialize feature extractor
    extractor = FeatureExtractor()
    
    # Prepare data for feature extraction
    email_data_list = []
    for idx, row in df.iterrows():
        email_data = {
            'sender': str(row.get('sender', '')),
            'receiver': str(row.get('receiver', '')),
            'subject': str(row.get('subject', '')),
            'body': str(row.get('body', '')),
            'urls': str(row.get('urls', '0')),
            'date': str(row.get('date', ''))  # Some datasets might have a date column
        }
        email_data_list.append(email_data)
    
    # Extract features
    features_list = []
    for i, email_data in enumerate(email_data_list):
        try:
            features = extractor.extract_features(email_data)
            features_list.append(features)
            
            if (i + 1) % 1000 == 0:
                print(f"已处理 {i + 1}/{len(email_data_list)} 封邮件")
        except Exception as e:
            print(f"提取第 {i} 封邮件特征时出错: {str(e)}")
            # Add empty feature dict to maintain alignment
            features_list.append({})
    
    # Convert to DataFrame
    features_df = pd.DataFrame(features_list).fillna(0)
    
    # Get labels
    labels = df['label'].reset_index(drop=True)
    
    print(f"特征提取完成。特征矩阵形状: {features_df.shape}")
    
    return features_df, labels


def train_and_evaluate_model(features_df: pd.DataFrame, labels: pd.Series, 
                           method: str = 'ensemble', output_dir: str = 'model/checkpoints') -> Dict[str, Any]:
    """
    Train and evaluate the phishing detection model.
    
    Args:
        features_df (pd.DataFrame): Features extracted from emails
        labels (pd.Series): Labels for the emails
        method (str): Training method ('traditional', 'ensemble', 'hybrid')
        output_dir (str): Directory to save the model
        
    Returns:
        Dict[str, Any]: Training results
    """
    print(f"使用方法: {method} 进行模型训练")
    
    # Initialize detector
    detector = PhishingDetector()
    
    # Train the model
    results = detector.train_model(features_df, labels, method=method)
    
    print("训练完成!")
    print(f"准确率: {results['accuracy']:.4f}")
    print(f"精确率: {results['precision']:.4f}")
    print(f"召回率: {results['recall']:.4f}")
    print(f"F1分数: {results['f1_score']:.4f}")
    print(f"ROC曲线下面积: {results['roc_auc']:.4f}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate model filename
    model_filename = f"phishing_detection_model_human_{method}.pkl"
    model_path = os.path.join(output_dir, model_filename)
    
    # Save the model
    detector.save_model(model_path)
    print(f"模型已保存到: {model_path}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='训练钓鱼邮件检测模型（仅使用human-generated数据集）')
    parser.add_argument('--method', type=str, default='ensemble',
                        choices=['traditional', 'ensemble'],
                        help='使用的训练方法 (默认: ensemble)')
    parser.add_argument('--output-dir', type=str, default='model/checkpoints',
                        help='保存训练模型的目录 (默认: model/checkpoints)')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='用于测试的数据集比例 (默认: 0.2)')
    
    args = parser.parse_args()
    
    print("开始钓鱼邮件检测模型训练（仅使用human-generated数据集）...")
    print(f"训练方法: {args.method}")
    print(f"输出目录: {args.output_dir}")
    
    # Define dataset path (only human-generated)
    human_gen_path = os.path.join('dataset', 'human-generated')
    
    # Load and merge datasets
    df = load_and_merge_dataset(human_gen_path)
    
    # Validate dataset
    if not validate_dataset(df):
        print("数据集验证失败。程序退出。")
        return 1
    
    # Extract features
    features_df, labels = extract_features_from_dataset(df)
    
    # Check for NaN values in features
    nan_count = features_df.isna().sum().sum()
    if nan_count > 0:
        print(f"警告: 在特征中发现 {nan_count} 个NaN值，用0填充。")
        features_df = features_df.fillna(0)
    
    # Verify we have both classes in the dataset
    unique_labels = labels.unique()
    if len(unique_labels) < 2:
        print(f"错误: 数据集只包含一个类别: {unique_labels}")
        return 1
    
    # Train and evaluate the model
    results = train_and_evaluate_model(features_df, labels, 
                                     method=args.method, 
                                     output_dir=args.output_dir)
    
    print("\n训练成功完成!")
    print(f"最终指标:")
    print(f"  准确率:  {results['accuracy']:.4f}")
    print(f"  精确率: {results['precision']:.4f}")
    print(f"  召回率:    {results['recall']:.4f}")
    print(f"  F1分数:  {results['f1_score']:.4f}")
    print(f"  ROC曲线下面积:   {results['roc_auc']:.4f}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())