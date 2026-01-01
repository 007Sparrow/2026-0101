"""
Email Processor Module
Handles processing of email content for the phishing detection system.
"""

import pandas as pd
import re
from typing import Dict, List, Tuple


class EmailProcessor:
    """
    Processes email content and converts it to a standardized format for analysis.
    """

    def __init__(self):
        """Initialize the EmailProcessor."""
        # 使用更全面且严格的URL正则表达式
        self.url_pattern = r'(https?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+|www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+)'

    def detect_urls(self, email_content):
        """
        检测邮件内容中是否包含URL
        """
        # 确保输入为字符串
        if not isinstance(email_content, str):
            return False, []
            
        # 使用更严格的URL匹配模式，忽略大小写
        urls = re.findall(self.url_pattern, email_content, re.IGNORECASE)
        
        # 如果找到URL，返回True和URL列表
        if urls:
            # 去重并返回唯一URL
            unique_urls = list(set(urls))
            return True, unique_urls
        
        return False, []    

    def process_text_email(self, email_text: str) -> Dict[str, str]:
        """
        Process a raw email text and extract key components.
        
        Args:
            email_text (str): Raw email text
            
        Returns:
            Dict[str, str]: Dictionary containing processed email components
        """
        # 确保输入为字符串
        if not isinstance(email_text, str):
            return {
                'sender': '',
                'receiver': '',
                'date': '',
                'subject': '',
                'body': '',
                'urls': '0'
            }
            
        # Split email into headers and body
        parts = email_text.split('\n\n', 1)
        headers = parts[0] if len(parts) > 0 else ""
        body = parts[1] if len(parts) > 1 else ""
        
        # Extract subject from headers
        subject = ""
        sender = ""
        receiver = ""
        date = ""
        
        header_lines = headers.split('\n')
        for line in header_lines:
            if line.lower().startswith('subject:'):
                subject = line[8:].strip()
            elif line.lower().startswith('from:'):
                sender = line[5:].strip()
            elif line.lower().startswith('to:'):
                receiver = line[3:].strip()
            elif line.lower().startswith('date:'):
                date = line[5:].strip()
        
        # 检测URL
        has_urls, url_list = self.detect_urls(body)
        
        # 将URL列表转换为逗号分隔的字符串，如果没有URL则返回'0'
        urls_str = ','.join(url_list) if url_list else '0'
        
        return {
            'sender': sender,
            'receiver': receiver,
            'date': date,
            'subject': subject,
            'body': body,
            'urls': urls_str
        }



def main():
    """Main function for testing the EmailProcessor."""
    processor = EmailProcessor()
    
    # 示例：标准钓鱼邮件内容
    phishing_email_example = """From: noreply@secure-paypal-verification.ml
To: user@example.com
Subject: URGENT: VERIFY Your Account IMMEDIATELY!!!
Date: 2023-10-01 10:00:00

HOURS UNLESS YOU VERIFY YOUR CREDENTIALS IMMEDIATELY!
CLICK THE LINK BELOW TO SECURE YOUR ACCOUNT:
http://paypal-secure-verification.ml/login
FAILURE TO ACT WILL RESULT IN PERMANENT ACCOUNT SUSPENSION AND SECURITY BREACH!
SECURE YOUR ACCOUNT NOW: http://paypal-secure-verification.ml/login
THANK YOU FOR YOUR IMMEDIATE ATTENTION TO THIS MATTER!
URL: http://paypal-secure-verification.ml/login
"""

    # 该邮件包含以下典型钓鱼特征：
    # 1. 发件人域名伪装（secure-paypal-verification.ml）
    # 2. 主题包含紧急关键词（URGENT, IMMEDIATELY）
    # 3. 正文包含威胁性语言（账户冻结、安全漏洞）
    # 4. 包含多个可疑链接（http://paypal-secure-verification.ml/login）
    # 5. 使用感叹号制造紧迫感
    
    # Example usage
    sample_email = """From: sender@example.com
To: recipient@example.com
Subject: Test Email
Date: 2023-01-01 10:00:00

This is a test email with a link: https://example.com"""
    
    result = processor.process_text_email(sample_email)
    print("Processed email:", result)


if __name__ == "__main__":
    main()