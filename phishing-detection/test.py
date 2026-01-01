"""
综合钓鱼邮件检测系统测试方案
此测试文件将提供完整的测试数据和分析，展示系统对不同类型钓鱼邮件攻击的检测准确性
"""

import sys
import os
import unittest
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # 使用非GUI后端避免显示问题
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import json

# Add src directory to Python path
src_path = os.path.join(os.path.dirname(__file__), 'src')
if src_path not in sys.path:
    sys.path.append(src_path)

from src.phishing_detector import PhishingDetector
from src.feature_extractor import FeatureExtractor
from src.email_processor import EmailProcessor
from src.llm_predictor import LLMPredictor


class ComprehensivePhishingTest(unittest.TestCase):
    """综合钓鱼邮件检测测试类"""
    
    def setUp(self):
        """设置测试环境"""
        self.detector = PhishingDetector()
        self.extractor = FeatureExtractor()
        self.processor = EmailProcessor()
        # 为保存结果创建目录
        self.results_dir = 'test_results'
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
        
        # 定义不同类型钓鱼邮件的测试数据
        self.test_emails = {
            # 钓鱼邮件类型1: 金融钓鱼（银行/信用卡）
            'financial': [
                {
                    'sender': 'security@paypal-verification.ml',
                    'subject': 'URGENT: Your PayPal account will be suspended!!!',
                    'body': 'Dear customer, your PayPal account has been flagged for suspicious activity. Click here immediately to verify your account: http://paypal-secure-verification.ml/login or your account will be permanently suspended.',
                    'urls': 'http://paypal-secure-verification.ml/login',
                    'label': 1  # 钓鱼邮件
                },
                {
                    'sender': 'noreply@bank-of-america-security.ga',
                    'subject': 'Account Verification Required - Immediate Action Needed',
                    'body': 'Your Bank of America account requires immediate verification. Failure to verify within 24 hours will result in account closure. Click the link: http://bofa-verify.ga/verify',
                    'urls': 'http://bofa-verify.ga/verify',
                    'label': 1
                },
                {
                    'sender': 'alert@chase-security.ml',
                    'subject': 'URGENT: Verify Your Chase Account Now',
                    'body': 'Your Chase account has been compromised. Verify your credentials now to prevent account closure. Link: http://chase-secure.ml/verify',
                    'urls': 'http://chase-secure.ml/verify',
                    'label': 1
                }
            ],
            
            # 钓鱼邮件类型2: 社交媒体钓鱼
            'social_media': [
                {
                    'sender': 'security@facebook-support.cf',
                    'subject': 'Facebook Account Disabled - Verify Now!',
                    'body': 'Your Facebook account has been disabled due to suspicious login attempts. Verify your account within 12 hours to prevent permanent deletion. http://facebook-security.cf/verify',
                    'urls': 'http://facebook-security.cf/verify',
                    'label': 1
                },
                {
                    'sender': 'instagram@verify-security.tk',
                    'subject': 'Your Instagram account has been locked!',
                    'body': 'URGENT: Your Instagram account has been temporarily locked. Click here to unlock: http://instagram-verify.tk/unlock',
                    'urls': 'http://instagram-verify.tk/unlock',
                    'label': 1
                },
                {
                    'sender': 'security@linkedin-verify.ga',
                    'subject': 'LinkedIn Account Security Alert',
                    'body': 'Security breach detected on your LinkedIn account. Verify immediately: http://linkedin-security.ga/verify',
                    'urls': 'http://linkedin-security.ga/verify',
                    'label': 1
                }
            ],
            
            # 钓鱼邮件类型3: 电商钓鱼
            'ecommerce': [
                {
                    'sender': 'amazon-security@verify-service.ml',
                    'subject': 'Amazon Account Suspended - Immediate Action Required',
                    'body': 'Your Amazon account has been suspended due to suspicious activity. Verify your account now to prevent permanent closure: http://amazon-verify.ml/update',
                    'urls': 'http://amazon-verify.ml/update',
                    'label': 1
                },
                {
                    'sender': 'appleid-security@verify-service.ga',
                    'subject': 'Apple ID Locked - Verify Now',
                    'body': 'Your Apple ID has been locked for security reasons. Click to verify: http://apple-verify.ga/unlock',
                    'urls': 'http://apple-verify.ga/unlock',
                    'label': 1
                },
                {
                    'sender': 'microsoft-security@verify-service.cf',
                    'subject': 'Microsoft Account Security Alert',
                    'body': 'Security alert for your Microsoft account. Verify now: http://microsoft-verify.cf/verify',
                    'urls': 'http://microsoft-verify.cf/verify',
                    'label': 1
                }
            ],
            
            # 钓鱼邮件类型4: 紧迫性/威胁性钓鱼
            'urgent_threat': [
                {
                    'sender': 'admin@tax-office.ga',
                    'subject': 'TAX PAYMENT OVERDUE - IMMEDIATE PAYMENT REQUIRED!!!',
                    'body': 'YOUR TAX PAYMENT IS OVERDUE! FAILURE TO PAY IMMEDIATELY WILL RESULT IN LEGAL ACTION! PAY NOW: http://irs-payment.ga/tax',
                    'urls': 'http://irs-payment.ga/tax',
                    'label': 1
                },
                {
                    'sender': 'security@irs-verify.cf',
                    'subject': 'IRS Account Alert - Immediate Action Required',
                    'body': 'YOUR IRS ACCOUNT HAS BEEN FLAGGED. VERIFY IMMEDIATELY OR FACE PENALTIES: http://irs-verify.cf/verify',
                    'urls': 'http://irs-verify.cf/verify',
                    'label': 1
                }
            ],
            
            # 合法邮件类型1: 正常个人邮件
            'legitimate_personal': [
                {
                    'sender': 'friend@personal.com',
                    'subject': 'Meeting tomorrow',
                    'body': 'Hi, are we still meeting tomorrow for lunch?',
                    'urls': '0',
                    'label': 0  # 合法邮件
                },
                {
                    'sender': 'colleague@company.com',
                    'subject': 'Project update',
                    'body': 'The project is progressing well. Let\'s schedule a meeting next week to discuss the next steps.',
                    'urls': '0',
                    'label': 0
                },
                {
                    'sender': 'family@home.com',
                    'subject': 'Weekend plans',
                    'body': 'Are you coming to the family gathering this weekend?',
                    'urls': '0',
                    'label': 0
                }
            ],
            
            # 合法邮件类型2: 正常商业邮件
            'legitimate_business': [
                {
                    'sender': 'newsletter@company.com',
                    'subject': 'Monthly Newsletter - December',
                    'body': 'Here is our December newsletter with updates about our products and services.',
                    'urls': 'https://company.com/newsletter',
                    'label': 0
                },
                {
                    'sender': 'support@service.com',
                    'subject': 'Your support ticket has been resolved',
                    'body': 'Your support ticket #12345 has been resolved. If you have any further questions, please contact us.',
                    'urls': 'https://service.com/ticket/12345',
                    'label': 0
                },
                {
                    'sender': 'billing@provider.com',
                    'subject': 'Your monthly bill statement',
                    'body': 'Your monthly bill is available for review. Please log in to your account to view details.',
                    'urls': 'https://provider.com/bill',
                    'label': 0
                }
            ]
        }

    def save_results_to_file(self, content, filename):
        """将结果保存到文件中"""
        filepath = os.path.join(self.results_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"结果已保存到: {filepath}")

    def save_detailed_results(self, method_performance, rule_results, ml_results, llm_results, hybrid_results):
        """保存详细的测试结果到JSON文件"""
        detailed_results = {
            'timestamp': str(datetime.datetime.now()),
            'method_performance': {},
            'per_method_results': {},
            'per_email_results': {}
        }

        # 保存各方法性能数据
        for method_name, (results, accuracy) in method_performance.items():
            actual_all = [r['actual'] for r in results]
            predicted_all = [r['predicted'] for r in results]
            
            if len(set(actual_all)) > 1:
                precision = precision_score(actual_all, predicted_all, zero_division=0)
                recall = recall_score(actual_all, predicted_all, zero_division=0)
                f1 = f1_score(actual_all, predicted_all, zero_division=0)
                cm = confusion_matrix(actual_all, predicted_all)
                
                detailed_results['method_performance'][method_name] = {
                    'accuracy': float(accuracy),
                    'precision': float(precision),
                    'recall': float(recall),
                    'f1_score': float(f1),
                    'confusion_matrix': cm.tolist()
                }
            else:
                detailed_results['method_performance'][method_name] = {
                    'accuracy': float(accuracy),
                    'precision': 0.0,
                    'recall': 0.0,
                    'f1_score': 0.0,
                    'confusion_matrix': [[0, 0], [0, 0]]
                }

        # 保存每个方法的详细结果
        detailed_results['per_method_results'] = {
            'rule': [dict(r) for r in rule_results[0]] if isinstance(rule_results[0], list) else [dict(rule_results[0])],
            'ml': [dict(r) for r in ml_results[0]] if isinstance(ml_results[0], list) else [dict(ml_results[0])],
            'llm': [dict(r) for r in llm_results[0]] if isinstance(llm_results[0], list) else [dict(llm_results[0])],
            'hybrid': [dict(r) for r in hybrid_results[0]] if isinstance(hybrid_results[0], list) else [dict(hybrid_results[0])]
        }

        # 保存到JSON文件
        filepath = os.path.join(self.results_dir, 'detailed_test_results.json')
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, ensure_ascii=False, indent=2, default=str)
        print(f"详细结果已保存到: {filepath}")

    def create_performance_charts(self, method_performance):
        """创建性能图表并保存到文件"""
        methods = list(method_performance.keys())
        accuracies = [method_performance[m][1] for m in methods]
        results_data = [method_performance[m][0] for m in methods]
        
        # 1. 准确率比较图
        plt.figure(figsize=(10, 6))
        bars = plt.bar(methods, accuracies, color=['blue', 'green', 'red', 'orange'])
        plt.title('不同检测方法的准确率比较')
        plt.ylabel('准确率')
        plt.ylim(0, 1)
        
        # 在柱状图上添加数值
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                     f'{acc:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'method_comparison.png'))
        plt.close()
        
        # 2. 混淆矩阵热力图
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for idx, (method_name, (results, accuracy)) in enumerate(method_performance.items()):
            actual_all = [r['actual'] for r in results]
            predicted_all = [r['predicted'] for r in results]
            cm = confusion_matrix(actual_all, predicted_all)
            
            # 确保混淆矩阵是2x2
            if cm.shape == (1, 1):
                # 如果只有一种标签，创建一个全零的2x2矩阵并填充对应的值
                full_cm = np.zeros((2, 2), dtype=int)
                if actual_all[0] == 0:  # 如果所有都是负例
                    full_cm[0, 0] = cm[0, 0]
                else:  # 如果所有都是正例
                    full_cm[1, 1] = cm[0, 0]
                cm = full_cm
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], 
                        xticklabels=['Legitimate', 'Phishing'], yticklabels=['Legitimate', 'Phishing'])
            axes[idx].set_title(f'{method_name} 混淆矩阵')
            axes[idx].set_xlabel('预测标签')
            axes[idx].set_ylabel('真实标签')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'confusion_matrices.png'))
        plt.close()
        
        # 3. 各方法详细指标比较图
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['blue', 'green', 'red', 'orange']
        
        for idx, (method_name, (results, accuracy)) in enumerate(method_performance.items()):
            actual_all = [r['actual'] for r in results]
            predicted_all = [r['predicted'] for r in results]
            
            metrics = [
                accuracy_score(actual_all, predicted_all),
                precision_score(actual_all, predicted_all, zero_division=0),
                recall_score(actual_all, predicted_all, zero_division=0),
                f1_score(actual_all, predicted_all, zero_division=0)
            ]
            
            axes[idx].bar(metric_names, metrics, color=colors[idx % len(colors)])
            axes[idx].set_title(f'{method_name} 性能指标')
            axes[idx].set_ylabel('分数')
            axes[idx].set_ylim(0, 1)
            
            # 在柱状图上添加数值
            for i, v in enumerate(metrics):
                axes[idx].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'detailed_metrics.png'))
        plt.close()

    def create_training_dataset(self):
        """创建训练数据集"""
        # 创建示例训练数据
        training_data = []
        
        # 添加更多训练样本以提高模型准确性
        for i in range(100):  # 100个钓鱼邮件样本
            training_data.append({
                'sender': f'fake{i}@paypal-verification.ml',
                'subject': f'URGENT: Your account will be suspended!!! - {i}',
                'body': f'Dear customer, your account has been flagged. Click here: http://paypal-secure-verification.ml/login{i}',
                'urls': f'http://paypal-secure-verification.ml/login{i}',
                'label': 1
            })
        
        for i in range(100):  # 100个合法邮件样本
            training_data.append({
                'sender': f'friend{i}@personal.com',
                'subject': f'Meeting reminder {i}',
                'body': f'Just a reminder about our meeting tomorrow at {i} PM.',
                'urls': '0',
                'label': 0
            })
        
        # 创建DataFrame
        df = pd.DataFrame(training_data)
        
        # 提取特征
        features_df = self.extractor.extract_features_from_dataframe(df)
        
        # 获取标签
        labels = df['label']
        
        return features_df, labels
    
    def test_model_training(self):
        """测试模型训练"""
        print("\n=== 测试模型训练 ===")
        
        # 创建训练数据
        features_df, labels = self.create_training_dataset()
        
        # 训练模型
        results = self.detector.train_model(features_df, labels)
        
        print(f"训练完成，准确率: {results['accuracy']:.4f}")
        print(f"精确率: {results['precision']:.4f}")
        print(f"召回率: {results['recall']:.4f}")
        print(f"F1分数: {results['f1_score']:.4f}")
        print(f"ROC AUC: {results['roc_auc']:.4f}")
        
        self.assertGreaterEqual(results['accuracy'], 0.7, f"模型训练准确率应至少为0.7，实际为{results['accuracy']:.4f}")
        
        return results
    
    def test_rule_based_detection(self):
        """测试基于规则的检测"""
        print("\n=== 测试基于规则的检测 ===")
        
        results = []
        for email_type, emails in self.test_emails.items():
            for email in emails:
                rule_result = self.detector.rule_based_detection(email)
                
                actual_label = email['label']
                predicted_label = 1 if rule_result['is_phishing'] else 0
                
                results.append({
                    'email_type': email_type,
                    'actual': actual_label,
                    'predicted': predicted_label,
                    'risk_score': rule_result['risk_score'],
                    'reasons': rule_result['reasons']
                })
                
                print(f"{email_type} - 实际: {actual_label}, 预测: {predicted_label}, 风险评分: {rule_result['risk_score']}")
        
        # 计算准确性
        actual = [r['actual'] for r in results]
        predicted = [r['predicted'] for r in results]
        
        if len(set(actual)) > 1:  # 确保有多个不同的标签
            accuracy = accuracy_score(actual, predicted)
            precision = precision_score(actual, predicted, zero_division=0)
            recall = recall_score(actual, predicted, zero_division=0)
            f1 = f1_score(actual, predicted, zero_division=0)
            
            print(f"基于规则的检测准确率: {accuracy:.4f}")
            print(f"基于规则的检测精确率: {precision:.4f}")
            print(f"基于规则的检测召回率: {recall:.4f}")
            print(f"基于规则的检测F1分数: {f1:.4f}")
        else:
            print("无法计算准确率（只有一种标签）")
            accuracy = 0.0
        
        return results, accuracy
    
    def test_ml_based_detection(self):
        """测试基于机器学习的检测"""
        print("\n=== 测试基于机器学习的检测 ===")
        
        # 训练模型
        self.test_model_training()
        
        results = []
        for email_type, emails in self.test_emails.items():
            for email in emails:
                features = self.extractor.extract_features(email)
                ml_result = self.detector.predict(features)
                
                actual_label = email['label']
                predicted_label = ml_result['prediction']
                
                results.append({
                    'email_type': email_type,
                    'actual': actual_label,
                    'predicted': predicted_label,
                    'confidence': ml_result['confidence']
                })
                
                print(f"{email_type} - 实际: {actual_label}, 预测: {predicted_label}, 置信度: {ml_result['confidence']:.4f}")
        
        # 计算准确性
        actual = [r['actual'] for r in results]
        predicted = [r['predicted'] for r in results]
        
        if len(set(actual)) > 1:  # 确保有多个不同的标签
            accuracy = accuracy_score(actual, predicted)
            precision = precision_score(actual, predicted, zero_division=0)
            recall = recall_score(actual, predicted, zero_division=0)
            f1 = f1_score(actual, predicted, zero_division=0)
            
            print(f"基于ML的检测准确率: {accuracy:.4f}")
            print(f"基于ML的检测精确率: {precision:.4f}")
            print(f"基于ML的检测召回率: {recall:.4f}")
            print(f"基于ML的检测F1分数: {f1:.4f}")
        else:
            print("无法计算准确率（只有一种标签）")
            accuracy = 0.0
        
        return results, accuracy
    
    def test_llm_based_detection(self):
        """测试基于LLM的检测"""
        print("\n=== 测试基于LLM的检测 ===")
        
        # 初始化LLM预测器
        predictor = LLMPredictor()
        
        results = []
        for email_type, emails in self.test_emails.items():
            for email in emails:
                llm_result = predictor.predict(email)
                
                actual_label = email['label']
                predicted_label = llm_result['prediction']
                
                results.append({
                    'email_type': email_type,
                    'actual': actual_label,
                    'predicted': predicted_label,
                    'confidence': llm_result['confidence']
                })
                
                print(f"{email_type} - 实际: {actual_label}, 预测: {predicted_label}, 置信度: {llm_result['confidence']:.4f}")
        
        # 计算准确性
        actual = [r['actual'] for r in results]
        predicted = [r['predicted'] for r in results]
        
        if len(set(actual)) > 1:  # 确保有多个不同的标签
            accuracy = accuracy_score(actual, predicted)
            precision = precision_score(actual, predicted, zero_division=0)
            recall = recall_score(actual, predicted, zero_division=0)
            f1 = f1_score(actual, predicted, zero_division=0)
            
            print(f"基于LLM的检测准确率: {accuracy:.4f}")
            print(f"基于LLM的检测精确率: {precision:.4f}")
            print(f"基于LLM的检测召回率: {recall:.4f}")
            print(f"基于LLM的检测F1分数: {f1:.4f}")
        else:
            print("无法计算准确率（只有一种标签）")
            accuracy = 0.0
        
        return results, accuracy
    
    def test_hybrid_detection(self):
        """测试混合检测方法（结合规则、ML和LLM）"""
        print("\n=== 测试混合检测方法 ===")
        
        # 训练模型
        self.test_model_training()
        
        # 初始化LLM预测器
        llm_predictor = LLMPredictor()
        
        results = []
        for email_type, emails in self.test_emails.items():
            for email in emails:
                # 提取特征
                features = self.extractor.extract_features(email)
                
                # 规则检测
                rule_result = self.detector.rule_based_detection(email)
                rule_phish_prob = 1.0 if rule_result['is_phishing'] else 0.0
                
                # ML检测
                ml_result = self.detector.predict(features)
                ml_phish_prob = ml_result['probabilities']['phishing']
                
                # LLM检测
                llm_result = llm_predictor.predict(email)
                llm_phish_prob = llm_result['probabilities']['phishing']
                
                # 混合结果
                combined_phish_prob = (rule_phish_prob + ml_phish_prob + llm_phish_prob) / 3
                hybrid_prediction = 1 if combined_phish_prob > 0.5 else 0
                
                actual_label = email['label']
                
                results.append({
                    'email_type': email_type,
                    'actual': actual_label,
                    'predicted': hybrid_prediction,
                    'confidence': combined_phish_prob,
                    'rule_contribution': rule_phish_prob,
                    'ml_contribution': ml_phish_prob,
                    'llm_contribution': llm_phish_prob
                })
                
                print(f"{email_type} - 实际: {actual_label}, 预测: {hybrid_prediction}, 置信度: {combined_phish_prob:.4f}")
                print(f"  规则贡献: {rule_phish_prob:.4f}, ML贡献: {ml_phish_prob:.4f}, LLM贡献: {llm_phish_prob:.4f}")
        
        # 计算准确性
        actual = [r['actual'] for r in results]
        predicted = [r['predicted'] for r in results]
        
        if len(set(actual)) > 1:  # 确保有多个不同的标签
            accuracy = accuracy_score(actual, predicted)
            precision = precision_score(actual, predicted, zero_division=0)
            recall = recall_score(actual, predicted, zero_division=0)
            f1 = f1_score(actual, predicted, zero_division=0)
            
            print(f"混合检测准确率: {accuracy:.4f}")
            print(f"混合检测精确率: {precision:.4f}")
            print(f"混合检测召回率: {recall:.4f}")
            print(f"混合检测F1分数: {f1:.4f}")
        else:
            print("无法计算准确率（只有一种标签）")
            accuracy = 0.0
        
        return results, accuracy
    
    def test_comprehensive_analysis(self):
        """执行综合分析测试"""
        print("\n" + "="*60)
        print("综合钓鱼邮件检测系统测试结果")
        print("="*60)
        
        # 测试各种方法
        print("\n--- 基于规则的检测 ---")
        rule_results, rule_accuracy = self.test_rule_based_detection()
        
        print("\n--- 基于机器学习的检测 ---")
        ml_results, ml_accuracy = self.test_ml_based_detection()
        
        print("\n--- 基于LLM的检测 ---")
        llm_results, llm_accuracy = self.test_llm_based_detection()
        
        print("\n--- 混合检测方法 ---")
        hybrid_results, hybrid_accuracy = self.test_hybrid_detection()
        
        # 收集所有方法的性能数据
        method_performance = {
            'Rule-based': (rule_results, rule_accuracy),
            'ML-based': (ml_results, ml_accuracy),
            'LLM-based': (llm_results, llm_accuracy),
            'Hybrid': (hybrid_results, hybrid_accuracy)
        }
        
        # 为每种方法生成详细报告
        for method_name, (results, accuracy) in method_performance.items():
            print(f"\n{method_name} 详细分析:")
            
            actual_all = [r['actual'] for r in results]
            predicted_all = [r['predicted'] for r in results]
            
            if len(set(actual_all)) > 1:  # 确保有多个不同的标签
                precision = precision_score(actual_all, predicted_all, zero_division=0)
                recall = recall_score(actual_all, predicted_all, zero_division=0)
                f1 = f1_score(actual_all, predicted_all, zero_division=0)
                
                print(f"  准确率: {accuracy:.4f}")
                print(f"  精确率: {precision:.4f}")
                print(f"  召回率: {recall:.4f}")
                print(f"  F1分数: {f1:.4f}")
                
                # 计算各类别检测准确性
                print("  各类别检测准确性:")
                for email_type in ['financial', 'social_media', 'ecommerce', 'urgent_threat', 'legitimate_personal', 'legitimate_business']:
                    type_results = [r for r in results if r['email_type'] == email_type]
                    if type_results:
                        type_actual = [r['actual'] for r in type_results]
                        type_predicted = [r['predicted'] for r in type_results]
                        
                        if email_type in ['legitimate_personal', 'legitimate_business']:
                            # 合法邮件的准确率 = 正确识别为0的邮件数 / 总合法邮件数
                            correct_legitimate = sum([1 for a, p in zip(type_actual, type_predicted) if a == 0 and p == 0])
                            total_legitimate = len([a for a in type_actual if a == 0])
                            type_accuracy = correct_legitimate / total_legitimate if total_legitimate > 0 else 0
                        else:
                            # 钓鱼邮件的准确率 = 正确识别为1的邮件数 / 总钓鱼邮件数
                            correct_phishing = sum([1 for a, p in zip(type_actual, type_predicted) if a == 1 and p == 1])
                            total_phishing = len([a for a in type_actual if a == 1])
                            type_accuracy = correct_phishing / total_phishing if total_phishing > 0 else 0
                        
                        print(f"    {email_type}: {type_accuracy:.4f} ({len(type_results)} samples)")
                
                # 计算混淆矩阵
                cm = confusion_matrix(actual_all, predicted_all)
                print(f"  混淆矩阵:")
                print(f"    真正例(TP): {cm[1][1]}, 假正例(FP): {cm[0][1]}")
                print(f"    假负例(FN): {cm[1][0]}, 真负例(TN): {cm[0][0]}")
                
                # 计算特异性和敏感性
                if cm[0][0] + cm[0][1] > 0:
                    specificity = cm[0][0] / (cm[0][0] + cm[0][1])
                    print(f"    特异性(Specificity): {specificity:.4f}")
                
                if cm[1][1] + cm[1][0] > 0:
                    sensitivity = cm[1][1] / (cm[1][1] + cm[1][0])
                    print(f"    敏感性(Sensitivity): {sensitivity:.4f}")
            else:
                print(f"  无法计算性能指标（所有样本属于同一类别）")
        
        # 比较各方法性能
        print(f"\n方法性能比较:")
        print(f"  规则方法准确率: {method_performance['Rule-based'][1]:.4f}")
        print(f"  ML方法准确率: {method_performance['ML-based'][1]:.4f}")
        print(f"  LLM方法准确率: {method_performance['LLM-based'][1]:.4f}")
        print(f"  混合方法准确率: {method_performance['Hybrid'][1]:.4f}")
        
        best_method = max(method_performance, key=lambda x: method_performance[x][1])
        print(f"  最佳方法: {best_method} (准确率: {method_performance[best_method][1]:.4f})")
        
        # 生成文字报告
        report_content = self.generate_text_report(method_performance, best_method)
        self.save_results_to_file(report_content, 'test_report.txt')
        
        # 保存详细结果到JSON文件
        self.save_detailed_results(method_performance, rule_results, ml_results, llm_results, hybrid_results)
        
        # 创建性能图表
        self.create_performance_charts(method_performance)
        
        return method_performance

    def generate_text_report(self, method_performance, best_method):
        """生成文字报告内容"""
        report = []
        report.append("="*60)
        report.append("钓鱼邮件检测系统测试报告")
        report.append(f"生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("="*60)
        report.append("")
        
        # 添加各方法性能
        for method_name, (results, accuracy) in method_performance.items():
            report.append(f"{method_name} 详细分析:")
            actual_all = [r['actual'] for r in results]
            predicted_all = [r['predicted'] for r in results]
            
            if len(set(actual_all)) > 1:
                precision = precision_score(actual_all, predicted_all, zero_division=0)
                recall = recall_score(actual_all, predicted_all, zero_division=0)
                f1 = f1_score(actual_all, predicted_all, zero_division=0)
                cm = confusion_matrix(actual_all, predicted_all)
                
                report.append(f"  准确率: {accuracy:.4f}")
                report.append(f"  精确率: {precision:.4f}")
                report.append(f"  召回率: {recall:.4f}")
                report.append(f"  F1分数: {f1:.4f}")
                report.append(f"  混淆矩阵: {cm.tolist()}")
            else:
                report.append(f"  无法计算性能指标（所有样本属于同一类别）")
            report.append("")
        
        # 添加方法比较
        report.append("方法性能比较:")
        report.append(f"  规则方法准确率: {method_performance['Rule-based'][1]:.4f}")
        report.append(f"  ML方法准确率: {method_performance['ML-based'][1]:.4f}")
        report.append(f"  LLM方法准确率: {method_performance['LLM-based'][1]:.4f}")
        report.append(f"  混合方法准确率: {method_performance['Hybrid'][1]:.4f}")
        report.append("")
        report.append(f"最佳方法: {best_method} (准确率: {method_performance[best_method][1]:.4f})")
        report.append("")
        report.append("="*60)
        report.append("报告结束")
        report.append("="*60)
        
        return "\n".join(report)


def run_comprehensive_test():
    """运行综合测试"""
    print("开始运行钓鱼邮件检测系统综合测试...")
    
    # 创建测试实例
    test_instance = ComprehensivePhishingTest()
    test_instance.setUp()
    
    # 运行综合分析
    results = test_instance.test_comprehensive_analysis()
    
    print("\n" + "="*60)
    print("测试完成！")
    print("生成了以下文件:")
    print("- test_results/test_report.txt: 详细的测试报告文本")
    print("- test_results/detailed_test_results.json: 详细的测试结果JSON文件")
    print("- test_results/method_comparison.png: 不同方法的性能比较图")
    print("- test_results/confusion_matrices.png: 各方法的混淆矩阵图")
    print("- test_results/detailed_metrics.png: 各方法详细指标比较图")
    print("="*60)
    
    return results


if __name__ == '__main__':
    run_comprehensive_test()