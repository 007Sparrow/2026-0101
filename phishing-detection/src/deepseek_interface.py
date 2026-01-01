"""
DeepSeek Interface Module
Handles communication with DeepSeek LLM or local LLM setup.
"""

import requests
import os 
import json
import re
import logging
from typing import Dict, Any, Optional
#set DEEPSEEK_API_KEY=sk-d1da8c9d6cb841baa33286235d9e6ff0


# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepSeekInterface:
    """
    Interface for interacting with DeepSeek LLM or local LLM implementations.
    """
    def __init__(self, api_key: Optional[str] = 'sk-d1da8c9d6cb841baa33286235d9e6ff0', base_url: str = "https://api.deepseek.com/v1"):
        """
        Initialize the DeepSeek interface.
        
        Args:
            api_key (Optional[str]): API key for DeepSeek cloud service
            base_url (str): Base URL for the API
        """
        # 优先级：传入参数 > 环境变量 > 默认值
        self.api_key = api_key or os.getenv('DEEPSEEK_API_KEY') or 'sk-d1da8c9d6cb841baa33286235d9e6ff0'
        
        self.base_url = base_url
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

    def analyze_email(self, email_content: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze an email using the LLM to determine if it's phishing.
        
        Args:
            email_content (Dict[str, str]): Dictionary containing email components
            
        Returns:
            Dict[str, Any]: Analysis results from the LLM
        """
        try:
            # 构建提示词
            prompt = self._construct_prompt(email_content)
            logger.info(f"构建提示词完成，长度: {len(prompt)}字符")
            
            # 调用DeepSeek API
            response = self.call_deepseek_api(prompt)
            
            if "error" in response:
                logger.error(f"API调用失败: {response['error']}")
                # API调用失败时，使用基于规则的分析作为备用
                rule_result = self._rule_based_analysis(email_content)
                return {
                    "is_phishing": len(rule_result) > 0,
                    "confidence": 0.6 if len(rule_result) > 0 else 0.3,
                    "explanation": f"API错误: {response['error']}。使用基于规则的分析作为备用。",
                    "risk_factors": rule_result,
                    "attack_type": "Unknown",
                    "threat_level": "Medium" if len(rule_result) > 0 else "Low"
                }
            
            # 解析API响应
            content = response['choices'][0]['message']['content']
            logger.info(f"API响应获取成功，长度: {len(content)}字符")
            
            # 提取JSON响应
            result = self._extract_json_response(content)
            if result:
                # 验证结果结构
                validated_result = self._validate_llm_result(result)
                if validated_result:
                    # 规则分析增强结果
                    rule_indicators = self._rule_based_analysis(email_content)
                    enhanced_result = self._merge_analysis(validated_result, rule_indicators)
                    return enhanced_result
                else:
                    logger.warning("LLM结果验证失败，使用规则分析")
                    rule_indicators = self._rule_based_analysis(email_content)
                    return {
                        "is_phishing": len(rule_indicators) > 0,
                        "confidence": 0.7 if len(rule_indicators) > 0 else 0.3,
                        "explanation": "LLM结果验证失败，使用基于规则的分析",
                        "risk_factors": rule_indicators,
                        "attack_type": "Unknown",
                        "threat_level": "High" if len(rule_indicators) >= 3 else 
                                       "Medium" if len(rule_indicators) >= 1 else "Low"
                    }
            else:
                logger.warning("无法从响应中提取JSON，尝试直接分析内容")
                return self._analyze_content_response(content, email_content)
                
        except Exception as e:
            logger.error(f"分析邮件时出错: {str(e)}", exc_info=True)
            # 出错时使用规则分析作为最后的备用方案
            rule_indicators = self._rule_based_analysis(email_content)
            return {
                "is_phishing": len(rule_indicators) > 0,
                "confidence": 0.5,
                "explanation": f"分析过程出错: {str(e)}。使用基于规则的分析作为备用。",
                "risk_factors": rule_indicators,
                "attack_type": "Unknown",
                "threat_level": "Medium"
            }

    def _validate_llm_result(self, result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Validate the LLM result to ensure it meets expected criteria.
        """
        # 检查必需的键是否存在
        required_keys = ['is_phishing', 'confidence', 'explanation', 'risk_factors']
        if not all(key in result for key in required_keys):
            logger.warning(f"LLM结果缺少必要的键，需要: {required_keys}")
            return None
            
        # 验证置信度在0-1范围内
        confidence = result.get('confidence', 0.5)
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            logger.warning(f"LLM结果置信度无效: {confidence}")
            return None
            
        # 验证is_phishing是布尔值
        is_phishing = result.get('is_phishing')
        if not isinstance(is_phishing, bool):
            logger.warning(f"LLM结果is_phishing不是布尔值: {is_phishing}")
            return None
            
        # 验证risk_factors是列表
        if not isinstance(result.get('risk_factors', []), list):
            logger.warning("LLM结果risk_factors不是列表")
            return None
            
        return result

    def _extract_json_response(self, content: str) -> Optional[Dict[str, Any]]:
        """
        Extract JSON response from API content which might include markdown code blocks.
        """
        # 尝试直接解析为JSON
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        
        # 查找代码块中的JSON
        code_block_pattern = r'```(?:json)?\s*({.*?})\s*```'
        matches = re.findall(code_block_pattern, content, re.DOTALL)
        
        if matches:
            for match in matches:
                try:
                    result = json.loads(match)
                    if all(key in result for key in ['is_phishing', 'confidence', 'explanation']):
                        return result
                except json.JSONDecodeError:
                    continue
        
        # 尝试从文本中提取JSON对象
        brace_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
        brace_matches = re.findall(brace_pattern, content, re.DOTALL)
        
        for match in brace_matches:
            try:
                result = json.loads(match)
                if all(key in result for key in ['is_phishing', 'confidence', 'explanation']):
                    return result
            except json.JSONDecodeError:
                continue
        
        # 尝试通过花括号位置提取JSON
        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        
        if json_start >= 0 and json_end > json_start:
            json_str = content[json_start:json_end]
            try:
                result = json.loads(json_str)
                if all(key in result for key in ['is_phishing', 'confidence', 'explanation']):
                    return result
            except json.JSONDecodeError:
                pass
        
        return None

    def _analyze_content_response(self, content: str, email_content: Dict[str, str]) -> Dict[str, Any]:
        """
        Analyze non-JSON content response to extract phishing determination.
        """
        content_lower = content.lower()
        
        # 查找指示钓鱼邮件的关键词
        phishing_indicators = ['phishing', 'suspicious', 'fraudulent', 'scam', 'phish', 'malicious']
        legitimate_indicators = ['legitimate', 'safe', 'genuine', 'authentic', 'trusted']
        
        phishing_count = sum(1 for indicator in phishing_indicators if indicator in content_lower)
        legitimate_count = sum(1 for indicator in legitimate_indicators if indicator in content_lower)
        
        # 基于规则的分析作为主要方法
        rule_indicators = self._rule_based_analysis(email_content)
        is_phishing_from_rules = len(rule_indicators) > 0
        
        # 综合判断
        if phishing_count > legitimate_count:
            is_phishing = True
            confidence = 0.7
        elif legitimate_count > phishing_count:
            is_phishing = False
            confidence = 0.7
        else:
            is_phishing = is_phishing_from_rules
            confidence = 0.6 if is_phishing_from_rules else 0.4
        
        # 如果两种方法一致，增加置信度
        if (is_phishing == is_phishing_from_rules) and rule_indicators:
            confidence = min(0.9, confidence + 0.2)
        
        # 确定威胁等级
        threat_level = "High" if len(rule_indicators) >= 3 else \
                      "Medium" if len(rule_indicators) >= 1 else "Low"
        
        # 确定攻击类型
        attack_type = "Traditional"  # 默认类型
        
        return {
            "is_phishing": is_phishing,
            "confidence": confidence,
            "explanation": f"LLM响应: {content[:200]}... 结合基于规则的分析。",
            "risk_factors": rule_indicators,
            "attack_type": attack_type,
            "threat_level": threat_level
        }

    def _construct_prompt(self, email_content: Dict[str, str]) -> str:
        """
        Construct a detailed prompt for the LLM based on email content with specific phishing indicators.
        """
        prompt = f"""你是一个专业的网络安全专家，专门分析钓鱼邮件。请分析以下邮件并判断是否为钓鱼邮件。

重要钓鱼邮件特征：
- 紧迫性语言：如"立即"、"马上"、"24小时内"、"紧急"等
- 索取敏感信息：如密码、账户信息、银行卡号、身份证号、验证码等
- 假冒知名机构：如银行、支付平台、政府机构、大型科技公司等
- 伪造发件人地址：域名拼写错误（如amaz0n.com代替amazon.com）或相似域名
- 恶意链接：短网址、重定向链接、可疑域名、与声称机构不符的域名
- 语法错误：专业机构通常不会有明显语法错误或不自然的表达
- 不必要的隐私请求：如无理由要求验证身份、更新信息等
- 钓鱼邮件常使用无回复邮箱（noreply@xxx.com等）

邮件信息：
- 主题: {email_content.get('subject', 'N/A')}
- 发件人: {email_content.get('sender', 'N/A')}
- 回复地址: {email_content.get('reply_to', 'N/A')}
- 收件人: {email_content.get('receiver', 'N/A')}
- 日期: {email_content.get('date', 'N/A')}

邮件正文：
{email_content.get('body', 'N/A')[:1000]}

URLs:
{email_content.get('urls', 'N/A')}

示例分析：
示例1（钓鱼邮件）：
主题：紧急：您的PayPal账户已被锁定！
正文：请立即点击链接验证您的账户，否则将在24小时内被永久关闭。https://suspicious-link.tk
分析：包含紧迫性语言、假冒知名机构、可疑链接 → 判断为钓鱼邮件

示例2（正常邮件）：
主题：您的订单已发货
正文：您的订单#12345已经发货，预计3-5个工作日内送达。
分析：正常交易通知 → 判断为正常邮件

请分析：
1. 这是否是钓鱼邮件？（判断依据包括但不限于上述特征）
2. 攻击类型（Traditional/LLM-generated/Hybrid/None）
3. 威胁等级（High/Medium/Low）
4. 具体的可疑指标
5. 评估置信度（0-1之间的小数）

请严格按照以下JSON格式回复：
{{
    "is_phishing": true/false,
    "confidence": 0.0-1.0,
    "explanation": "详细分析说明，包括判断依据",
    "risk_factors": ["具体风险因素1", "具体风险因素2"],
    "attack_type": "Traditional/LLM-generated/Hybrid/None",
    "threat_level": "High/Medium/Low"
}}"""
        return prompt

    def call_deepseek_api(self, prompt: str) -> Dict[str, Any]:
        """
        Call the DeepSeek API with the given prompt.
        """
        if not self.api_key:
            return {"error": "API密钥未提供，无法调用DeepSeek API"}
            
        payload = {
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "你是一个专业的网络安全分析专家，专门识别钓鱼邮件。请严格按照要求的JSON格式回复，确保包含所有要求的字段。"},
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "temperature": 0.2,  # 降低随机性，提高分析一致性
            "max_tokens": 1500,
            "top_p": 0.9
        }
        
        try:
            logger.info(f"调用DeepSeek API: {self.base_url}/chat/completions")
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                data=json.dumps(payload),
                timeout=60  # 延长超时时间
            )
            
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 401:
                return {
                    "error": f"认证失败，请检查API密钥。状态码: {response.status_code}",
                    "response": response.text
                }
            elif response.status_code == 429:
                return {
                    "error": f"API调用频率超限。状态码: {response.status_code}",
                    "response": response.text
                }
            else:
                return {
                    "error": f"API调用失败，状态码: {response.status_code}",
                    "response": response.text
                }
        except requests.exceptions.Timeout:
            return {"error": "请求超时（60秒）"}
        except requests.exceptions.ConnectionError:
            return {"error": "无法连接到DeepSeek API，请检查网络连接"}
        except Exception as e:
            return {"error": f"API调用发生异常: {str(e)}"}

    def _rule_based_analysis(self, email_content: Dict[str, str]) -> list:
        """基于规则的分析，扩展检测规则"""
        indicators = []
        
        # 检查发件人
        sender = email_content.get('sender', '').lower()
        reply_to = email_content.get('reply_to', '').lower()
        
        # 检查无回复邮箱
        no_reply_patterns = ['noreply', 'no-reply', 'donotreply', 'do-not-reply']
        if any(pattern in sender for pattern in no_reply_patterns):
            indicators.append("使用了无回复邮箱地址作为发件人")
        if reply_to and any(pattern in reply_to for pattern in no_reply_patterns):
            indicators.append("使用了无回复邮箱地址作为回复地址")
        
        # 检查发件人域名是否与知名品牌相似但有拼写错误
        known_domains = {
            'amazon': ['amazon.com', 'amazon.co.uk', 'amazon.de'],
            'paypal': ['paypal.com'],
            'apple': ['apple.com', 'icloud.com'],
            'google': ['google.com', 'gmail.com'],
            'microsoft': ['microsoft.com', 'outlook.com', 'hotmail.com'],
            'bank': ['bankofamerica.com', 'chase.com', 'wellsfargo.com']
        }
        
        sender_domain = sender.split('@')[-1] if '@' in sender else ''
        for brand, domains in known_domains.items():
            if any(brand in sender_domain and sender_domain not in domains for domain in domains):
                indicators.append(f"发件人域名可能假冒{brand}：{sender_domain}")
        
        # 检查主题中的可疑词汇
        subject = email_content.get('subject', '').lower()
        suspicious_words = [
            'urgent', 'verify', 'suspended', 'unusual activity', 
            'confirm', 'update', 'secure', 'account', 'suspension',
            'locked', 'limited', 'alert', 'warning', 'action required',
            '立即', '马上', '24小时', '紧急', '验证', '更新', '冻结', '异常'
        ]
        for word in suspicious_words:
            if word in subject:
                indicators.append(f"主题包含可疑词汇: {word}")
        
        # 检查URL
        urls = email_content.get('urls', '')
        if urls and urls != 'N/A':
            url_list = [url.strip() for url in urls.split(',')]
            for url in url_list:
                # 检查短链接
                shorteners = ['bit.ly', 'tinyurl', 't.co', 'goo.gl', 'ow.ly', 'rebrand.ly']
                if any(shortener in url for shortener in shorteners):
                    indicators.append(f"使用了短链接: {url}")
                
                # 检查URL中的可疑域名
                if url.count('.') > 4:
                    indicators.append(f"URL包含过多子域名，可能可疑: {url}")
                
                # 检查URL中的品牌名称但域名不符
                for brand in known_domains:
                    if brand in url.lower() and not any(domain in url.lower() for domain in known_domains[brand]):
                        indicators.append(f"URL包含{brand}名称但使用非官方域名: {url}")
                
                # 检查IP地址形式的URL
                ip_pattern = r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
                if re.search(ip_pattern, url):
                    indicators.append(f"URL使用IP地址而非域名: {url}")
        
        # 检查正文内容
        body = email_content.get('body', '').lower()
        
        # 检查诱导点击
        if 'click here' in body or 'click link' in body or '点击这里' in body or '点击链接' in body:
            indicators.append("包含诱导点击链接的语句")
        
        # 检查敏感信息请求
        sensitive_info_terms = [
            'password', 'account number', 'ssn', 'social security', 
            'credit card', 'debit card', 'cvv', 'pin', '验证码',
            '个人信息', '账户信息', '密码', '银行卡号', '身份证号'
        ]
        if any(term in body for term in sensitive_info_terms):
            indicators.append("请求敏感个人或账户信息")
        
        # 检查紧迫性语言
        urgency_terms = [
            'immediately', 'right now', 'within 24 hours', 'urgent', 
            'as soon as possible', 'deadline', 'expire',
            '立即', '马上', '限时', '截止', '尽快', '即将过期'
        ]
        for term in urgency_terms:
            if term in body:
                indicators.append(f"包含紧迫性语言: {term}")
        
        # 检查身份验证要求
        verification_terms = [
            'verify your identity', 'confirm your account', 'validate your information',
            'verify now', 'confirm immediately',
            '验证身份', '确认账户', '验证信息', '立即验证'
        ]
        for term in verification_terms:
            if term in body:
                indicators.append(f"要求验证身份或账户: {term}")
        
        # 检查威胁性语言
        threat_terms = [
            'account will be closed', 'access will be blocked', 
            'permanent suspension', 'legal action',
            '账户将被关闭', '访问将被阻止', '永久冻结', '法律行动'
        ]
        for term in threat_terms:
            if term in body:
                indicators.append(f"包含威胁性语言: {term}")
        
        logger.info(f"基于规则的分析完成，发现 {len(indicators)} 个风险指标")
        return indicators

    def _merge_analysis(self, llm_analysis: Dict[str, Any], 
                      rule_indicators: list) -> Dict[str, Any]:
        """合并LLM分析结果和规则分析结果，优化合并策略"""
        
        # 合并风险因素并去重
        all_indicators = llm_analysis.get('risk_factors', []) + rule_indicators
        unique_indicators = list(set(all_indicators))
        
        # 获取LLM判断结果
        llm_is_phishing = llm_analysis.get('is_phishing', False)
        llm_confidence = llm_analysis.get('confidence', 0.5)
        llm_attack_type = llm_analysis.get('attack_type', 'Unknown')
        llm_threat_level = llm_analysis.get('threat_level', 'Low')
        
        # 基于规则指标数量调整结果
        rule_count = len(rule_indicators)
        
        # 策略1: 如果规则发现多个指标但LLM判断为非钓鱼，重新评估
        if rule_count >= 3 and not llm_is_phishing and llm_confidence < 0.6:
            is_phishing = True
            confidence = max(0.7, llm_confidence + 0.2)
            threat_level = "High"
            logger.info(f"规则发现{rule_count}个指标，提升判断为钓鱼邮件")
        
        # 策略2: 如果规则发现多个指标，提升置信度
        elif rule_count >= 2:
            is_phishing = llm_is_phishing
            confidence = min(0.95, llm_confidence + 0.15)
            # 提升威胁等级
            threat_level_map = {"Low": "Medium", "Medium": "High", "High": "High"}
            threat_level = threat_level_map.get(llm_threat_level, llm_threat_level)
            logger.info(f"规则发现{rule_count}个指标，提升置信度和威胁等级")
        
        # 策略3: 如果规则发现一些指标，微调置信度
        elif rule_count >= 1:
            is_phishing = llm_is_phishing
            confidence = min(0.95, llm_confidence + 0.1)
            threat_level = llm_threat_level
            logger.info(f"规则发现{rule_count}个指标，微调置信度")
        
        # 策略4: 无规则指标，主要依赖LLM结果
        else:
            is_phishing = llm_is_phishing
            confidence = max(0.1, llm_confidence - 0.1)  # 稍微降低置信度
            threat_level = llm_threat_level
            logger.info("规则未发现指标，主要依赖LLM结果")
        
        # 确保置信度在合理范围内
        confidence = max(0.0, min(1.0, confidence))
        
        result = {
            "is_phishing": is_phishing,
            "confidence": confidence,
            "explanation": f"{llm_analysis.get('explanation', '')} 规则检测发现 {rule_count} 个风险指标。",
            "risk_factors": unique_indicators,
            "attack_type": llm_attack_type,
            "threat_level": threat_level
        }
        
        return result


def main():
    """测试DeepSeekInterface"""
    try:
        interface = DeepSeekInterface()
    except ValueError as e:
        print(f"初始化DeepSeekInterface错误: {e}")
        print("请设置DEEPSEEK_API_KEY环境变量")
        return
    
    # 测试钓鱼邮件分析
    sample_email = {
        'sender': 'service@amaz0n.com',  # 注意域名拼写错误(0代替o)
        'reply_to': 'no-reply@amaz0n.com',
        'receiver': 'user@example.com',
        'date': '2023-10-01',
        'subject': '紧急通知：您的亚马逊账户存在异常活动',
        'body': '尊敬的亚马逊用户，\n\n我们检测到您的账户在异地有异常登录活动。为了保护您的账户安全，请在24小时内点击下方链接验证您的身份信息，否则您的账户将被临时冻结。\n\n验证链接: https://amaz0n-secure-verification.tk/verify?account=12345\n\n请提供您的密码和验证码以完成验证。\n\n亚马逊安全中心\n注意：此邮件为系统自动发送，请勿回复',
        'urls': 'https://amaz0n-secure-verification.tk/verify?account=12345'
    }
    
    result = interface.analyze_email(sample_email)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import json
    main()