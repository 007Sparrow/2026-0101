// Client-side script for Phishing Email Detection System

document.addEventListener('DOMContentLoaded', function() {
    const emailForm = document.getElementById('email-form');
    const analyzeBtn = document.getElementById('analyze-btn');
    const resultsSection = document.getElementById('results-section');
    const resultsContent = document.getElementById('results-content');
    const emailContent = document.getElementById('email-content');

    // Sample email for demo purposes
    const sampleEmail = `From: security-alerts@amazon-secure.com
To: user@example.com
Subject: URGENT: Verify Your Account Information Immediately
Date: December 31, 2024 10:30 AM

Dear Valued Customer,

We have detected unusual activity on your Amazon account. For security reasons, 
your account will be temporarily suspended within 24 hours unless you verify 
your account information immediately.

To prevent interruption of your services, please click the link below and 
update your account details:

https://amazon-security-verify.com/verify-account

Failure to verify your account within the specified time will result in 
permanent suspension of your account and loss of all saved information.

If you have any questions, please contact our support team immediately.

Thank you for your immediate attention to this matter.

Amazon Security Team
    `;

    // Set sample email content on first load if textarea is empty
    if (!emailContent.value.trim()) {
        emailContent.value = sampleEmail;
    }

    // Handle form submission
    emailForm.addEventListener('submit', function(e) {
        e.preventDefault();
        
        const emailText = emailContent.value.trim();
        
        if (!emailText) {
            alert('Please enter email content 请输入邮件内容');
            return;
        }
        
        // Disable button and show loading state
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = 'Analyzing... 分析中...';
        
        // Show loading indicator
        resultsContent.innerHTML = `
            <div class="loading">
                <div class="spinner"></div>
                <p>Analyzing email for potential phishing indicators using hybrid approach...<br>正在使用混合方法分析邮件中的潜在钓鱼指标...</p>
            </div>
        `;
        resultsSection.style.display = 'block';
        
        // Send request to backend
        fetch('/analyze', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/x-www-form-urlencoded',
            },
            body: new URLSearchParams({
                'email_content': emailText
                // Removed detection method since we're using hybrid by default
            })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                displayResults(data);
            } else {
                showError(data.error || 'An error occurred during analysis 分析过程中发生错误');
            }
        })
        .catch(error => {
            showError('Network error: ' + error.message + ' 网络错误: ' + error.message);
        })
        .finally(() => {
            // Re-enable button
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analyze Email 分析邮件';
        });
    });

    function displayResults(data) {
    // 验证数据是否存在
    if (!data || !data.hybrid_result) {
        showError('Invalid response from server 服务器返回无效数据');
        return;
    }
    
    const hybridResult = data.hybrid_result;
    
    // 确保关键属性存在
    const isPhishing = hybridResult.is_phishing !== undefined ? hybridResult.is_phishing : false;
    const confidence = hybridResult.confidence !== undefined ? hybridResult.confidence : 0;
    
    // 确定样式和文本
    const phishingClass = isPhishing ? 'phishing' : 'legitimate';
    const phishingText = isPhishing ? 'PHISHING DETECTED 钓鱼邮件' : 'LIKELY LEGITIMATE 正常邮件';
    
    // 生成特征列表
    let featuresHtml = '';
    if (data.extracted_features) {
        featuresHtml = '<div class="features-grid">';
        for (const [key, value] of Object.entries(data.extracted_features)) {
            featuresHtml += `
                <div class="feature-item">
                    <div class="feature-name">${key}:</div>
                    <div class="feature-value">${value}</div>
                </div>
            `;
        }
        featuresHtml += '</div>';
    }
    
    // 生成风险因素列表
    let reasonsHtml = '';
    if (hybridResult.reasons && Array.isArray(hybridResult.reasons) && hybridResult.reasons.length > 0) {
        reasonsHtml = `
            <h4>Risk Factors 风险因素:</h4>
            <ul class="reason-list">
                ${hybridResult.reasons.map(reason => `<li>${reason}</li>`).join('')}
            </ul>
        `;
    }
    
    resultsContent.innerHTML = `
        <div class="result-card">
            <h3>Email Summary 邮件摘要</h3>
            <p><strong>From 发件人:</strong> ${data.email_summary.sender || 'Not specified 未指定'}</p>
            <p><strong>Subject 主题:</strong> ${data.email_summary.subject || 'No subject 无主题'}</p>
            <p><strong>Contains URLs 包含链接:</strong> ${data.email_summary.has_urls ? 'Yes 是' : 'No 否'}</p>
        </div>
        
        <div class="result-card">
            <h3>Detection Results 检测结果</h3>
            <div class="phishing-result ${phishingClass}">
                ${phishingText}
            </div>
            <p><strong>Confidence 置信度:</strong> ${(confidence * 100).toFixed(1)}%</p>
            <p><strong>Rule Contribution 规则贡献:</strong> ${(hybridResult.contributions.rule_contribution * 100).toFixed(1)}%</p>
            <p><strong>ML Contribution 机器学习贡献:</strong> ${(hybridResult.contributions.ml_contribution * 100).toFixed(1)}%</p>
            <p><strong>LLM Contribution 大模型贡献:</strong> ${(hybridResult.contributions.llm_contribution * 100).toFixed(1)}%</p>
            ${reasonsHtml}
        </div>
        
        <div class="result-card">
            <h3>Extracted Features 提取特征</h3>
            ${featuresHtml}
        </div>
    `;
}

    function showError(message) {
        resultsContent.innerHTML = `
            <div class="result-card">
                <h3>Error 错误</h3>
                <p style="color: red;">${message}</p>
            </div>
        `;
    }
});