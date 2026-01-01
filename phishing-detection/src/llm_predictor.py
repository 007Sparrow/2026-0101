# f:\25.12_v1\src\llm_predictor.py
"""
LLM Predictor Module
Implements loading and prediction using DeepSeek API instead of local LLM models.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
from typing import Dict, Any, List, Union
import os
import logging
from src.deepseek_interface import DeepSeekInterface

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMPredictor:
    """
    使用DeepSeek API进行钓鱼邮件预测。
    """

    def __init__(self, model_path: str = None, api_key: str = None):
        """
        Initialize the LLM predictor with DeepSeek API interface.
        
        Args:
            model_path (str): Model path (not used for API-based prediction)
            api_key (str): API key for DeepSeek service
        """
        self.deepseek_interface = DeepSeekInterface(api_key=api_key)
        self.is_loaded = True
        logger.info("LLMPredictor initialized with DeepSeek API interface")

    def load_model(self) -> None:
        """
        加载模型 - 对于API接口不需要执行特殊操作。
        """
        # API接口已通过初始化加载
        pass

    def preprocess_email(self, email_data: Dict[str, str]) -> Dict[str, str]:
        """
        预处理邮件数据，使其适合DeepSeek API。
        
        Args:
            email_data (Dict[str, str]): 包含邮件组件的字典
            
        Returns:
            Dict[str, str]: 预处理后的邮件数据
        """
        # 确保所有必需的字段都存在
        processed_data = {
            'subject': email_data.get('subject', ''),
            'body': email_data.get('body', ''),
            'sender': email_data.get('sender', 'unknown@example.com'),
            'receiver': email_data.get('receiver', 'unknown@example.com'),
            'date': email_data.get('date', ''),
            'urls': email_data.get('urls', ''),
            'reply_to': email_data.get('reply_to', '')  # 新增回复地址字段
        }
        
        # 限制正文长度，防止超出API限制
        if len(processed_data['body']) > 5000:
            processed_data['body'] = processed_data['body'][:5000] + "...[内容已截断]"
            
        logger.info(f"预处理完成: 发件人={processed_data['sender']}, 主题={processed_data['subject'][:50]}...")
        return processed_data

    def predict(self, email_data: Union[Dict[str, str], str]) -> Dict[str, Any]:
        """
        使用DeepSeek API预测邮件是否为钓鱼邮件。
        
        Args:
            email_data (Union[Dict[str, str], str]): 邮件数据作为字典或文本
            
        Returns:
            Dict[str, Any]: 预测结果
        """
        try:
            # 预处理输入
            if isinstance(email_data, dict):
                processed_email = self.preprocess_email(email_data)
            else:
                # 如果输入是字符串，转换为字典格式
                processed_email = {
                    'subject': 'Email Analysis Request',
                    'body': email_data,
                    'sender': 'unknown@example.com',
                    'receiver': 'unknown@example.com',
                    'date': '',
                    'urls': '',
                    'reply_to': ''
                }
                
            # 调用DeepSeek API接口进行分析
            logger.info("调用DeepSeek API进行邮件分析...")
            result = self.deepseek_interface.analyze_email(processed_email)
            
            # 格式化结果以匹配期望的输出格式
            is_phishing = result.get('is_phishing', False)
            confidence = result.get('confidence', 0.5)
            
            # 确保置信度在0-1范围内
            confidence = max(0.0, min(1.0, confidence))
            
            final_result = {
                'prediction': 1 if is_phishing else 0,  # 0 for legitimate, 1 for phishing
                'confidence': float(confidence),
                'probabilities': {
                    'legitimate': float(1 - confidence),
                    'phishing': float(confidence)
                },
                'explanation': result.get('explanation', ''),
                'risk_factors': result.get('risk_factors', []),
                'attack_type': result.get('attack_type', 'Unknown'),
                'threat_level': result.get('threat_level', 'Unknown')
            }
            
            logger.info(f"预测完成: {'钓鱼邮件' if is_phishing else '正常邮件'}, 置信度: {confidence:.2f}")
            return final_result
            
        except Exception as e:
            logger.error(f"预测过程出错: {str(e)}", exc_info=True)
            # 出错时返回基于简单规则的默认判断
            return {
                'prediction': 0,
                'confidence': 0.0,
                'probabilities': {'legitimate': 0.5, 'phishing': 0.5},
                'explanation': f"预测过程出错: {str(e)}",
                'risk_factors': [],
                'attack_type': 'Unknown',
                'threat_level': 'Unknown'
            }

    def predict_batch(self, emails: List[Union[Dict[str, str], str]]) -> List[Dict[str, Any]]:
        """
        批量预测邮件（通过逐个处理实现）。
        
        Args:
            emails (List[Union[Dict[str, str], str]]): 邮件列表
            
        Returns:
            List[Dict[str, Any]]: 预测结果列表
        """
        results = []
        for i, email in enumerate(emails):
            logger.info(f"处理第 {i+1}/{len(emails)} 封邮件")
            result = self.predict(email)
            results.append(result)
            
        return results


def main():
    """Main function for testing the LLMPredictor."""
    print("LLMPredictor module initialized")
    predictor = LLMPredictor()
    
    # 测试钓鱼邮件检测
    test_email = {
        'sender': 'service@amaz0n.com',  # 注意域名拼写错误
        'receiver': 'user@example.com',
        'date': '2023-10-01',
        'subject': '紧急通知：您的亚马逊账户存在异常',
        'body': '尊敬的亚马逊用户，我们检测到您的账户存在异常活动。为了保护您的账户安全，请立即点击下方链接验证您的身份信息，否则您的账户将在24小时内被冻结。\n\n验证链接: https://amaz0n-secure-verification.tk/verify\n\n亚马逊安全中心',
        'urls': 'https://amaz0n-secure-verification.tk/verify',
        'reply_to': 'no-reply@amaz0n.com'
    }
    
    result = predictor.predict(test_email)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import json
    main()