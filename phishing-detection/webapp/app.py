# webapp/app.py
"""
Web Application Main Program
Provides web interface for uploading emails and viewing analysis results.
"""

import sys
import os  # 添加这一行来导入os模块
from flask import Flask, render_template, request, jsonify

# 获取项目根目录（webapp的上一级）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 添加项目根目录到 Python 路径
sys.path.insert(0, project_root)

# 现在尝试导入
try:
    from src.email_processor import EmailProcessor
    from src.feature_extractor import FeatureExtractor
    from src.phishing_detector import PhishingDetector
    from src.llm_predictor import LLMPredictor
    print("成功导入模块")
except ImportError as e:
    print(f"导入错误: {e}")
    print(f"项目根目录: {project_root}")
    print(f"src目录是否存在: {os.path.exists(os.path.join(project_root, 'src'))}")
    sys.exit(1)

app = Flask(__name__, 
            template_folder=os.path.join(os.path.dirname(__file__), 'templates'),
            static_folder=os.path.join(os.path.dirname(__file__), 'static'))

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze_email():
    """Analyze an email for phishing content."""
    try:
        # Get email content (no detection method needed - always use hybrid)
        email_content = request.form.get('email_content', '')
        
        if not email_content:
            return jsonify({'error': 'No email content provided'}), 400
        
        # Process email
        processor = EmailProcessor()
        email_data = processor.process_text_email(email_content)
        
        # Extract features (needed for traditional and hybrid methods)
        extractor = FeatureExtractor()
        features = extractor.extract_features(email_data)
        
        # 改进URL检测逻辑，更准确地判断邮件是否包含URL
        urls_value = email_data.get('urls', '0')
        has_urls = urls_value != '0' and urls_value != 'N/A' and urls_value != '' and urls_value is not None
        
        # 如果URL字段不为'0'，则表示检测到URL
        if urls_value and urls_value != '0':
            has_urls = True
        else:
            has_urls = False
        
        result = {
            'success': True,
            'email_summary': {
                'sender': email_data['sender'],
                'subject': email_data['subject'],
                'has_urls': has_urls
            },
            'extracted_features': features,
            'method_used': 'hybrid',
            'rule_based_result': {
                'is_phishing': False,
                'risk_score': 0,
                'reasons': []
            }
        }
        
        # Hybrid approach combining multiple methods
        # Initialize detector and load trained model
        detector = PhishingDetector()
        try:
            # 尝试加载human-generated数据集训练的模型
            detector.load_model('model/checkpoints/phishing_detection_model_human_ensemble.pkl')
        except FileNotFoundError:
            try:
                # 如果human模型不存在，尝试加载llm-generated数据集训练的模型
                detector.load_model('model/checkpoints/phishing_detection_model_llm_ensemble.pkl')
            except FileNotFoundError:
                print("警告：未找到训练好的模型文件，仅使用规则检测")
                # 如果都没有，只使用规则检测
                rule_result = detector.rule_based_detection(email_data)
        
        # Perform rule-based detection
        rule_result = detector.rule_based_detection(email_data)
        
        # Perform ML-based detection if model is loaded
        ml_result = None
        if detector.is_trained:
            try:
                ml_result = detector.predict(features)
            except Exception as e:
                print(f"ML预测出错: {str(e)}")
                # 出错时创建一个默认结果
                ml_result = {
                    'prediction': 0,
                    'confidence': 0.0,
                    'probabilities': {
                        'legitimate': 0.5,
                        'phishing': 0.5
                    }
                }
        else:
            # 如果模型未加载，创建一个默认结果
            ml_result = {
                'prediction': 0,
                'confidence': 0.0,
                'probabilities': {
                    'legitimate': 0.5,
                    'phishing': 0.5
                }
            }
        
        # Process with DeepSeek LLM
        deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')  # 从环境变量获取API密钥
        predictor = LLMPredictor(api_key=deepseek_api_key)
        llm_result = predictor.predict(email_data)
        
        # Combine results
        rule_phish_prob = 1.0 if rule_result['is_phishing'] else 0.0
        ml_phish_prob = ml_result['probabilities']['phishing']
        llm_phish_prob = llm_result['probabilities']['phishing']
        
        # Weighted combination of all three methods
        combined_phish_prob = (rule_phish_prob + ml_phish_prob + llm_phish_prob) / 3
        
        hybrid_result = {
            'is_phishing': combined_phish_prob > 0.5,
            'confidence': combined_phish_prob,
            'risk_score': combined_phish_prob * 10,  # Scale to 0-10
            'reasons': list(set(rule_result.get('reasons', []) + 
                               llm_result.get('risk_factors', []))),
            'contributions': {
                'rule_contribution': rule_phish_prob,
                'ml_contribution': ml_phish_prob,
                'llm_contribution': llm_phish_prob
            }
        }
        
        result['rule_based_result'] = rule_result
        result['ml_result'] = ml_result
        result['llm_result'] = llm_result
        result['hybrid_result'] = hybrid_result
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in analyze_email: {str(e)}")  # 添加调试信息
        return jsonify({'error': f'Error analyzing email: {str(e)}'}), 500

@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    return jsonify({'status': 'healthy'})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)