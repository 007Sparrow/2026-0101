# 钓鱼邮件检测系统

## 项目概述

这是一个先进的钓鱼邮件检测系统，结合了传统基于规则的检测方法与现代机器学习和大语言模型（LLM）技术，旨在提高对钓鱼邮件的识别准确率和上下文理解能力。系统支持多种检测模式，包括传统规则、机器学习和混合检测。

## 核心功能

- 邮件解析与标准化处理
- 多维度特征提取（主题、正文、URL、元数据）
- 基于规则的钓鱼检测
- 机器学习分类（Random Forest、Gradient Boosting、Logistic Regression）
- LLM驱动的上下文分析
- Web界面支持邮件上传与结果展示
- 可扩展的模块化架构设计

## 技术栈

- **前端**: HTML5 + CSS + JavaScript
- **后端**: Python 3.8+
- **Web框架**: Flask==2.3.3
- **数据处理**: numpy==1.24.3, pandas==2.0.3
- **机器学习**: scikit-learn==1.3.0 (Random Forest, Gradient Boosting, Logistic Regression)
- **深度学习**: PyTorch==2.0.1, transformers==4.33.3
- **HTTP客户端**: requests==2.31.0
- **可视化**: matplotlib, seaborn
- **类型支持**: typing_extensions==4.7.1

## 安装指南

### 1. 环境准备

确保已安装 Python 3.8 或更高版本。

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置API密钥

如果使用LLM功能，需要配置DeepSeek API密钥：

```bash
export DEEPSEEK_API_KEY='your_api_key_here'
```

## 使用方法

### 命令行模式

```bash
# 使用传统方法检测邮件
python src/main.py --method traditional --email-text "Your email content here"

# 使用LLM方法检测邮件
python src/main.py --method llm --email-text "Your email content here"

# 使用混合方法检测邮件（默认）
python src/main.py --method hybrid --email-file /path/to/email.txt
```

### Web界面模式

```bash
python webapp/app.py
```

然后访问 `http://localhost:5000`

## 项目结构

```
.
├── src/                    # 核心源代码
│   ├── email_processor.py  # 邮件内容处理
│   ├── feature_extractor.py # 特征提取
│   ├── phishing_detector.py # 钓鱼检测核心
│   ├── llm_predictor.py    # LLM预测接口
│   ├── deepseek_interface.py # DeepSeek接口
│   └── main.py             # 主程序入口
├── webapp/                 # Web应用
│   ├── app.py              # Flask应用
│   ├── static/             # 静态资源
│   └── templates/          # HTML模板
├── dataset/                # 训练数据集
│   ├── human-generated/    # 人工生成数据
│   └── llm-generated/      # LLM生成数据
├── model/                  # 模型文件
│   └── checkpoints/        # 训练好的模型
├── requirements.txt        # 项目依赖
└── README.md               # 项目说明文档
```

## 检测方法

1. **传统方法**：基于规则和机器学习模型
2. **LLM方法**：利用大语言模型进行上下文分析
3. **混合方法**：结合规则、机器学习和LLM的综合判断

## 训练新模型

```bash
# 使用人工生成数据训练传统机器学习模型
python train_model.py --dataset human-generated

# 使用LLM生成数据训练传统机器学习模型
python train_llm_model.py --dataset llm-generated
```

## 项目特点

- 支持多种检测模式：`traditional`、`llm`、`hybrid`
- 提供命令行接口和Web两种使用方式
- 支持本地LLM训练与预测
- 包含完整的测试套件保障代码质量
- 具有可扩展的模块化架构设计