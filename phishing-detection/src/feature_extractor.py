# feature_extractor.py
"""
Feature Extractor Module
Extracts features from email content for phishing detection.
"""

import re
import pandas as pd
from typing import Dict, List, Union
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import string


class FeatureExtractor:
    """
    Extracts features from email content for phishing detection.
    """

    def __init__(self):
        """Initialize the FeatureExtractor."""
        # Suspicious keywords often found in phishing emails
        self.suspicious_keywords = [
            'verify', 'account', 'login', 'secure', 'urgent', 'alert',
            'suspend', 'update', 'confirm', 'click', 'link', 'bank',
            'password', 'security', 'authenticate', 'limited', 'expires',
            'suspension', 'locked', 'payment', 'tax', 'irs', 'refund',
            'paypal', 'amazon', 'facebook', 'instagram', 'microsoft',
            'apple', 'google', 'safety', 'compromise', 'compromised'
        ]
        
        # Urgent action keywords
        self.urgent_keywords = [
            'immediate', 'immediately', 'now', 'urgent', 'asap',
            'within 24 hours', 'limited time', 'act now', 'final notice',
            'last chance', 'expires soon', 'do not delay'
        ]
        
        # Suspicious domains/patterns
        self.suspicious_domains = [
            '.tk', '.ml', '.ga', '.cf', 'shorturl', 'bit.ly', 
            'tinyurl', 'goo.gl', 'tiny.cc', 'is.gd'
        ]
        
        # Initialize TF-IDF vectorizer for text features
        self.tfidf_vectorizer = None

    def extract_features(self, email_data: Dict[str, str]) -> Dict[str, Union[int, float]]:
        """
        Extract features from email data.
        
        Args:
            email_data (Dict[str, str]): Dictionary containing email components
            
        Returns:
            Dict[str, Union[int, float]]: Dictionary containing extracted features
        """
        features = {}
        
        # Extract features from subject
        subject = email_data.get('subject', '')
        features.update(self._extract_text_features(subject, 'subject'))
        
        # Extract features from body
        body = email_data.get('body', '')
        features.update(self._extract_text_features(body, 'body'))
        
        # Extract URL features
        urls = email_data.get('urls', '')
        features.update(self._extract_url_features(urls))
        
        # Extract metadata features
        features.update(self._extract_metadata_features(email_data))
        
        # Add advanced features
        features.update(self._extract_advanced_features(email_data))
        
        # Add NLP-based features
        features.update(self._extract_nlp_features(email_data))
        
        return features

    def _extract_text_features(self, text: str, prefix: str) -> Dict[str, int]:
        """
    Extract text-based features.
    
    Args:
        text (str): Text to analyze
        prefix (str): Prefix for feature names
        
    Returns:
        Dict[str, int]: Text features
        """
        features = {}
    
    # Convert to lowercase for case-insensitive matching
        if isinstance(text, str):
            text_lower = text.lower()
        elif pd.isna(text):
            text_lower = ""
        else:
            text_lower = str(text).lower()
    
    # Count suspicious keywords
        features[f'{prefix}_suspicious_count'] = sum(
            1 for keyword in self.suspicious_keywords if keyword in text_lower
        )
    
    # Count urgent action keywords
        features[f'{prefix}_urgent_count'] = sum(
            1 for keyword in self.urgent_keywords if keyword in text_lower
        )
    
    # Check for excessive punctuation (often used in phishing)
        if isinstance(text, str):
            exclamation_count = text.count('!')
        elif pd.isna(text):
            exclamation_count = 0
        else:
            exclamation_count = str(text).count('!')
    
        features[f'{prefix}_exclamation_count'] = exclamation_count
    
        if isinstance(text, str):
            question_count = text.count('?')
        elif pd.isna(text):
            question_count = 0
        else:
            question_count = str(text).count('?')
    
        features[f'{prefix}_question_count'] = question_count
    
    # Count capital letters ratio
        if isinstance(text, str):
            alpha_chars = [c for c in text if c.isalpha()]
        elif pd.isna(text):
            alpha_chars = []
        else:
            alpha_chars = [c for c in str(text) if c.isalpha()]
    
        if alpha_chars:
            caps_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
            features[f'{prefix}_caps_ratio'] = caps_ratio
        else:
            features[f'{prefix}_caps_ratio'] = 0
            
    # Count total words
        if isinstance(text, str):
            word_count = len(text.split())
        elif pd.isna(text):
            word_count = 0
        else:
            word_count = len(str(text).split())
    
        features[f'{prefix}_word_count'] = word_count
    
        # Calculate character diversity ratio
        if isinstance(text, str):
            unique_chars = len(set(text))
            total_chars = len(text)
            features[f'{prefix}_char_diversity'] = unique_chars / total_chars if total_chars > 0 else 0
        else:
            features[f'{prefix}_char_diversity'] = 0
    
        # Calculate average word length
        if isinstance(text, str) and word_count > 0:
            words = text.split()
            avg_word_len = sum(len(word) for word in words) / len(words) if words else 0
            features[f'{prefix}_avg_word_length'] = avg_word_len
        else:
            features[f'{prefix}_avg_word_length'] = 0
            
        # Calculate sentence count
        if isinstance(text, str):
            # Split by sentence-ending punctuation
            sentences = re.split(r'[.!?]+', text)
            sentence_count = len([s for s in sentences if s.strip()])
        else:
            sentence_count = 0
        features[f'{prefix}_sentence_count'] = sentence_count
        
        # Calculate average sentence length
        if sentence_count > 0:
            features[f'{prefix}_avg_sentence_length'] = word_count / sentence_count if word_count > 0 else 0
        else:
            features[f'{prefix}_avg_sentence_length'] = 0
            
        # Calculate number of special characters
        if isinstance(text, str):
            special_char_count = len(re.findall(r'[^a-zA-Z0-9\s]', text))
        else:
            special_char_count = 0
        features[f'{prefix}_special_char_count'] = special_char_count
        
        # Calculate number of digits
        if isinstance(text, str):
            digit_count = sum(c.isdigit() for c in text)
        else:
            digit_count = 0
        features[f'{prefix}_digit_count'] = digit_count
        
        # Check for misspelled words (simplified approach using common misspellings)
        if isinstance(text, str):
            words = text_lower.split()
            # Count common phishing misspellings or variations
            misspelling_indicators = [
                'acc0unt', '1ogin', 's3cure', 'p4ss', 'ver1fy', 'upgr4de', 'm1suse', 'ph1sh'
            ]
            misspelling_count = sum(1 for word in words if any(misspelling in word for misspelling in misspelling_indicators))
        else:
            misspelling_count = 0
        features[f'{prefix}_misspelling_indicators'] = misspelling_count
        
        # Calculate number of hyperlinks in text
        if isinstance(text, str):
            hyperlink_count = len(re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text))
        else:
            hyperlink_count = 0
        features[f'{prefix}_hyperlink_count'] = hyperlink_count
    
        return features

    def _extract_url_features(self, urls: str) -> Dict[str, int]:
        """
        Extract URL-based features.
        
        Args:
            urls (str): Comma-separated URLs or '0' if none
            
        Returns:
            Dict[str, int]: URL features
        """
        # 处理各种可能的输入类型
        if urls is None or pd.isna(urls):
            return {}
        
        # 确保urls是字符串类型
        if not isinstance(urls, str):
            urls = str(urls)
        
        # 分割URL列表
        url_list = [url.strip() for url in urls.split(',') if url.strip() and url != '0']
        
        features = {}
        
        # 遍历每个URL并提取特征
        for i, url in enumerate(url_list):
            # 提取单个URL的特征
            url_features = self._extract_single_url_features(url)
            # 为每个URL的特征添加索引，避免重复键名
            indexed_features = {f"{key}_{i+1}": value for key, value in url_features.items()}
            features.update(indexed_features)
        
        # 添加URL总数特征
        features['url_count'] = len(url_list)
        
        # 计算URL的平均和最大长度
        if url_list:
            url_lengths = [len(url) for url in url_list]
            features['avg_url_length'] = sum(url_lengths) / len(url_lengths)
            features['max_url_length'] = max(url_lengths)
        else:
            features['avg_url_length'] = 0
            features['max_url_length'] = 0
        
        return features

    def _extract_single_url_features(self, url: str) -> Dict[str, int]:
        """
        提取单个URL的特征
        """
        if not url or not isinstance(url, str):
            return {}
        
        features = {}
        
        # URL长度
        features['url_length'] = len(url)
        
        # 是否包含可疑域名
        features['suspicious_domain'] = 1 if any(domain in url.lower() for domain in self.suspicious_domains) else 0
        
        # 是否包含短链接服务
        features['short_url'] = 1 if any(service in url.lower() for service in ['bit.ly', 'tinyurl', 'goo.gl', 'tiny.cc', 'is.gd']) else 0
        
        # URL中包含的点号数量
        features['dot_count'] = url.count('.')
        
        # URL中包含的斜杠数量
        features['slash_count'] = url.count('/')
        
        # 是否包含IP地址（简单检测）
        features['ip_address'] = 1 if re.match(r'\d+\.\d+\.\d+\.\d+', url) else 0
        
        # 是否包含多个子域名
        features['multiple_subdomains'] = 1 if url.count('.') > 2 else 0
        
        # 是否包含特殊字符
        features['special_chars'] = 1 if re.search(r'[!@#$%^&*+=\[\]{}|;:,.<>?]', url) else 0
        
        # URL中包含的数字数量
        features['digit_count'] = sum(c.isdigit() for c in url)
        
        # 是否包含@符号（可能表示钓鱼的用户信息）
        features['has_at_symbol'] = 1 if '@' in url else 0
        
        # 是否包含敏感词
        features['contains_sensitive'] = 1 if any(keyword in url.lower() for keyword in ['paypal', 'bank', 'login', 'secure', 'account']) else 0
        
        # 域名长度
        domain_match = re.search(r'https?://([^/]+)', url)
        if domain_match:
            domain = domain_match.group(1)
            features['domain_length'] = len(domain)
        else:
            features['domain_length'] = 0
            
        # 检查URL是否使用HTTPS
        features['uses_https'] = 1 if url.lower().startswith('https://') else 0
        
        # 检查URL中是否包含端口号
        features['has_port_number'] = 1 if re.search(r':\d{2,5}', url) else 0
        
        return features     

    def _extract_metadata_features(self, email_data: Dict[str, str]) -> Dict[str, int]:
        """
        Extract metadata features from email.
        
        Args:
            email_data (Dict[str, str]): Dictionary containing email components
            
        Returns:
            Dict[str, int]: Metadata features
        """
        features = {}
        
        # Check if sender looks suspicious (simple heuristics)
        sender = email_data.get('sender', '')
        features['suspicious_sender'] = 0
        
        # Multiple dots in domain might indicate subdomain abuse
        if '@' in sender:
            domain_part = sender.split('@')[-1]
            if domain_part.count('.') > 2:
                features['suspicious_sender'] = 1
                
        # Check for mismatched sender name and address
        if '<' in sender and '>' in sender:
            name_part = sender.split('<')[0].strip()
            addr_part = sender.split('<')[1].split('>')[0]
            
            # Simple check - if name contains many non-alphabetic chars, might be fake
            if re.search(r'[^a-zA-Z\s]', name_part):
                features['suspicious_sender'] = 1
                
        # Check for suspicious sender domain
        features['suspicious_sender_domain'] = 0
        if '@' in sender:
            domain = sender.split('@')[-1].lower()
            if any(susp_domain in domain for susp_domain in ['.tk', '.ml', '.ga', '.cf']):
                features['suspicious_sender_domain'] = 1
        
        # Check for sender domain similarity to known brands
        features['sender_domain_similarity'] = 0
        if '@' in sender:
            domain = sender.split('@')[-1].lower()
            known_brands = ['paypal', 'amazon', 'facebook', 'microsoft', 'apple', 'google']
            for brand in known_brands:
                if brand in domain and not domain.endswith(brand + '.com'):
                    features['sender_domain_similarity'] = 1
                    break
        
        return features

    def _extract_advanced_features(self, email_data: Dict[str, str]) -> Dict[str, Union[int, float]]:
        """
        Extract advanced features for phishing detection.
        
        Args:
            email_data (Dict[str, str]): Dictionary containing email components
            
        Returns:
            Dict[str, Union[int, float]]: Advanced features
        """
        features = {}
        
        # Sender-receiver relationship features
        sender = str(email_data.get('sender', ''))  # Convert to string to avoid AttributeError
        receiver = str(email_data.get('receiver', ''))  # Convert to string to avoid AttributeError
        
        # Check if sender and receiver domains are the same
        sender_domain = sender.split('@')[-1] if '@' in sender else ''
        receiver_domain = receiver.split('@')[-1] if '@' in receiver else ''
        
        features['sender_receiver_same_domain'] = 1 if sender_domain == receiver_domain else 0
        
        # Check for mismatch in sender domain and content
        subject = str(email_data.get('subject', ''))  # Convert to string to avoid AttributeError
        body = str(email_data.get('body', ''))  # Convert to string to avoid AttributeError
        
        # Check if sender domain doesn't match content references
        features['sender_content_mismatch'] = 0
        if sender_domain:
            # Check if sender domain mentions a service but content doesn't reference it appropriately
            if 'paypal' in sender_domain and 'paypal' not in subject + body:
                features['sender_content_mismatch'] = 1
            elif 'amazon' in sender_domain and 'amazon' not in subject + body:
                features['sender_content_mismatch'] = 1
            elif 'microsoft' in sender_domain and 'microsoft' not in subject + body:
                features['sender_content_mismatch'] = 1
            elif 'facebook' in sender_domain and 'facebook' not in subject + body:
                features['sender_content_mismatch'] = 1
        
        # Check for HTML content in body
        body = str(email_data.get('body', ''))
        features['has_html_content'] = 1 if '<' in body and '>' in body else 0
        
        # Check for embedded images in HTML
        features['has_images'] = 1 if '<img' in body.lower() or 'src=' in body.lower() else 0
        
        # Check for embedded links in text
        features['has_embedded_links'] = 1 if 'http://' in body.lower() or 'https://' in body.lower() else 0
        
        # Check for mismatched URL display text and actual URL
        # This is a simplified check - real implementation would need more complex parsing
        features['has_suspicious_link_text'] = 0
        if 'http' in body and '(' in body and ')' in body:
            # Look for patterns like "click here (http://suspicious-url.com)" where "click here" doesn't match domain
            features['has_suspicious_link_text'] = 0  # Simplified for now
        
        # Check for suspicious date patterns (e.g., future dates, very old dates)
        date_str = str(email_data.get('date', ''))
        features['has_suspicious_date'] = 0  # Implementation would require date parsing
        
        # Additional advanced features
        # Check for domain age indicators (simulated - would require real domain age checking)
        features['domain_age_indicator'] = 0  # Placeholder for domain age features
        
        # Check for use of non-standard characters (IDN homograph attacks)
        features['has_non_standard_chars'] = 0
        if body or subject:
            all_text = body + subject
            # Check for characters that look similar to ASCII but are different Unicode characters
            non_standard_chars = [c for c in all_text if ord(c) > 127 and ord(c) != 32]  # Non-ASCII chars except space
            features['has_non_standard_chars'] = 1 if non_standard_chars else 0
        
        # Check for use of multiple languages (character set diversity)
        features['char_set_diversity'] = 0
        if body or subject:
            all_text = body + subject
            # Count Latin, Cyrillic, Chinese and other Unicode character sets
            latin_chars = len([c for c in all_text if 65 <= ord(c) <= 122])
            other_chars = len([c for c in all_text if ord(c) > 122])
            if latin_chars + other_chars > 0:
                features['char_set_diversity'] = other_chars / (latin_chars + other_chars)
        
        # Check for email spoofing indicators
        features['sender_name_mismatch'] = 0
        if '<' in sender and '>' in sender:
            sender_name = sender.split('<')[0].strip()
            sender_addr = sender.split('<')[1].split('>')[0]
            # Check if sender name is generic but address looks official
            generic_names = ['admin', 'service', 'support', 'noreply', 'info']
            if any(name.lower() in sender_name.lower() for name in generic_names):
                official_keywords = ['paypal', 'amazon', 'facebook', 'microsoft', 'apple', 'google']
                if any(keyword in sender_addr.lower() for keyword in official_keywords):
                    features['sender_name_mismatch'] = 1
        
        # Check for social engineering indicators
        social_engineering_keywords = [
            'dear valued customer', 'urgent attention required', 'verify immediately',
            'suspicious activity detected', 'unauthorized access', 'account will be closed',
            'click immediately', 'act within 24 hours', 'verify within 48 hours'
        ]
        subject_body = subject + body
        features['social_engineering_indicators'] = sum(
            1 for keyword in social_engineering_keywords if keyword in subject_body.lower()
        )
        
        # Check for brand impersonation
        features['brand_impersonation'] = 0
        official_brands = ['paypal', 'amazon', 'facebook', 'microsoft', 'apple', 'google', 'bank of america', 'chase', 'wells fargo']
        for brand in official_brands:
            if brand in subject_body.lower() and not sender.endswith(brand.replace(' ', '') + '.com'):
                features['brand_impersonation'] = 1
                break
        
        # Calculate text entropy (randomness measure)
        if body:
            char_counts = {}
            for char in body:
                char_counts[char] = char_counts.get(char, 0) + 1
            total_chars = len(body)
            if total_chars > 0:
                entropy = -sum((count/total_chars) * np.log2(count/total_chars) for count in char_counts.values())
                features['text_entropy'] = entropy
            else:
                features['text_entropy'] = 0
        else:
            features['text_entropy'] = 0
        
        return features

    def _extract_nlp_features(self, email_data: Dict[str, str]) -> Dict[str, Union[int, float]]:
        """
        Extract NLP-based features from email data.
        
        Args:
            email_data (Dict[str, str]): Dictionary containing email components
            
        Returns:
            Dict[str, Union[int, float]]: NLP features
        """
        features = {}
        
        # Combine subject and body for comprehensive analysis
        subject = email_data.get('subject', '')
        body = email_data.get('body', '')
        combined_text = f"{subject} {body}"
        
        # Count punctuation marks
        features['punctuation_count'] = sum(1 for c in combined_text if c in string.punctuation)
        
        # Count all caps words
        words = combined_text.split()
        all_caps_count = sum(1 for word in words if word.isupper() and len(word) > 1)
        features['all_caps_count'] = all_caps_count
        
        # Calculate readability score (Flesch Reading Ease)
        # Simplified version - count syllables by vowels
        vowels = 'aeiouAEIOU'
        syllable_count = sum(1 for char in combined_text if char in vowels)
        word_count = len(words)
        sentence_count = len(re.split(r'[.!?]+', combined_text))
        
        if word_count > 0 and sentence_count > 0:
            features['readability_score'] = 206.835 - 1.015 * (word_count / sentence_count) - 84.6 * (syllable_count / word_count)
        else:
            features['readability_score'] = 0
        
        # Calculate stopword ratio
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
        word_count = len(words)
        stopword_count = sum(1 for word in words if word.lower() in stop_words)
        features['stopword_ratio'] = stopword_count / word_count if word_count > 0 else 0
        
        # Calculate sentiment-like features (simple approach)
        positive_words = ['thank', 'thanks', 'great', 'good', 'excellent', 'amazing', 'wonderful', 'pleased', 'satisfied']
        negative_words = ['bad', 'terrible', 'awful', 'horrible', 'scary', 'threat', 'warning', 'suspicious', 'dangerous', 'urgent', 'immediate']
        
        combined_lower = combined_text.lower()
        pos_count = sum(1 for word in positive_words if word in combined_lower)
        neg_count = sum(1 for word in negative_words if word in combined_lower)
        
        features['positive_word_count'] = pos_count
        features['negative_word_count'] = neg_count
        
        # Check for mismatched quotes and brackets
        features['unmatched_brackets'] = 0
        features['unmatched_quotes'] = 0
        if combined_text.count('(') != combined_text.count(')'):
            features['unmatched_brackets'] = 1
        if combined_text.count('"') % 2 != 0:
            features['unmatched_quotes'] = 1
            
        return features

    def extract_features_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features from a DataFrame of emails.
        
        Args:
            df (pd.DataFrame): DataFrame containing email data
            
        Returns:
            pd.DataFrame: DataFrame with extracted features
        """
        feature_rows = []
        
        for _, row in df.iterrows():
            email_data = {
                'sender': row.get('sender', ''),
                'receiver': row.get('receiver', ''),
                'date': row.get('date', ''),
                'subject': row.get('subject', ''),
                'body': row.get('body', ''),
                'urls': row.get('urls', '0')
            }
            
            features = self.extract_features(email_data)
            feature_rows.append(features)
            
        # Create DataFrame and fill NaN values with 0
        features_df = pd.DataFrame(feature_rows).fillna(0)
        
        return features_df