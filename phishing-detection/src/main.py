"""
Main Program Entry Point
Coordinates modules and data flow for the phishing detection system.
"""

import argparse
import sys
import os
from typing import Dict, Any

# Add src directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from email_processor import EmailProcessor
from feature_extractor import FeatureExtractor
from phishing_detector import PhishingDetector
from deepseek_interface import DeepSeekInterface
from llm_predictor import LLMPredictor


# 修改 src/main.py 中的 process_single_email 函数
def process_single_email(email_text: str, method: str = "traditional") -> Dict[str, Any]:
    """
    Process a single email and determine if it's phishing.
    
    Args:
        email_text (str): Raw email text
        method (str): Detection method ("traditional", "llm", or "hybrid")
        
    Returns:
        Dict[str, Any]: Detection results
    """
    # Step 1: Process email
    processor = EmailProcessor()
    email_data = processor.process_text_email(email_text)
    
    results = {
        'email_data': email_data
    }
    
    if method == "traditional":
        # Traditional approach using rules and ML
        extractor = FeatureExtractor()
        features = extractor.extract_features(email_data)
        
        detector = PhishingDetector()
        # 加载传统模型
        detector.load_model('model/checkpoints/traditional_model.pkl')
        
        # Rule-based detection
        rule_result = detector.rule_based_detection(email_data)
        results['rule_based'] = rule_result
        
        # ML-based detection
        ml_result = detector.predict(features)
        results['ml_based'] = ml_result
        
    elif method == "llm":
        # LLM-based approach using DeepSeek
        # 初始化DeepSeek接口
        deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')  # 从环境变量获取API密钥
        predictor = LLMPredictor(api_key=deepseek_api_key)
        llm_result = predictor.predict(email_data)
        results['llm_based'] = llm_result
        
    elif method == "hybrid":
        # Hybrid approach combining multiple methods
        # Process with traditional method
        extractor = FeatureExtractor()
        features = extractor.extract_features(email_data)
        
        detector = PhishingDetector()
        detector.load_model('model/checkpoints/traditional_model.pkl')
        rule_result = detector.rule_based_detection(email_data)
        results['rule_based'] = rule_result
        
        # Process with DeepSeek LLM
        deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')  # 从环境变量获取API密钥
        predictor = LLMPredictor(api_key=deepseek_api_key)
        llm_result = predictor.predict(email_data)
        results['llm_based'] = llm_result
        
        # Combine results (简单平均)
        rule_phish_prob = 1.0 if rule_result['is_phishing'] else 0.0
        llm_phish_prob = results['llm_based']['probabilities']['phishing']
        
        combined_phish_prob = (rule_phish_prob + llm_phish_prob) / 2
        results['hybrid'] = {
            'prediction': 1 if combined_phish_prob > 0.5 else 0,
            'confidence': combined_phish_prob,
            'rule_contribution': rule_phish_prob,
            'llm_contribution': llm_phish_prob
        }
    
    return results

def main():
    """Main entry point for the phishing detection system."""
    parser = argparse.ArgumentParser(description='Phishing Email Detection System')
    parser.add_argument('--method', choices=['traditional', 'llm', 'hybrid'], 
                        default='hybrid', help='Detection method to use')
    parser.add_argument('--email-file', type=str, help='Path to email file to analyze')
    parser.add_argument('--email-text', type=str, help='Raw email text to analyze')
    
    args = parser.parse_args()
    
    # Get email content
    if args.email_file:
        with open(args.email_file, 'r', encoding='utf-8') as f:
            email_text = f.read()
    elif args.email_text:
        email_text = args.email_text
    else:
        # Demo email
        email_text = """From: suspicious.bank@example.com
To: user@example.com
Subject: Urgent Account Verification Required!
Date: 2023-01-01 10:00:00

Dear Customer,

We have detected suspicious activity on your account. Please verify your account immediately by clicking on the link below:

http://suspicious-link.tk/verify

Failure to verify within 24 hours will result in account suspension.

Thank you,
Security Team"""
    
    # Process the email
    try:
        results = process_single_email(email_text, args.method)
        
        print("=== Phishing Detection Results ===")
        print(f"Method: {args.method}")
        print()
        
        email_data = results['email_data']
        print("Email Details:")
        print(f"  From: {email_data['sender']}")
        print(f"  Subject: {email_data['subject']}")
        print(f"  Contains URLs: {'Yes' if email_data['urls'] != '0' else 'No'}")
        print()
        
        if 'rule_based' in results:
            rule_result = results['rule_based']
            print("Rule-Based Detection:")
            print(f"  Is Phishing: {rule_result['is_phishing']}")
            print(f"  Risk Score: {rule_result['risk_score']}")
            print(f"  Reasons: {', '.join(rule_result['reasons'])}")
            print()
            
        if 'llm_based' in results:
            llm_result = results['llm_based']
            print("LLM-Based Detection:")
            print(f"  Is Phishing: {'Yes' if llm_result['prediction'] == 1 else 'No'}")
            print(f"  Confidence: {llm_result['confidence']:.2f}")
            print()
            
        if 'hybrid' in results:
            hybrid_result = results['hybrid']
            print("Hybrid Detection:")
            print(f"  Is Phishing: {'Yes' if hybrid_result['prediction'] == 1 else 'No'}")
            print(f"  Confidence: {hybrid_result['confidence']:.2f}")
            print(f"  Rule Contribution: {hybrid_result['rule_contribution']:.2f}")
            print(f"  LLM Contribution: {hybrid_result['llm_contribution']:.2f}")
            
    except Exception as e:
        print(f"Error processing email: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()