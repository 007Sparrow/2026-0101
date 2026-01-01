# 钓鱼邮件检测系统使用指南

## 系统功能说明

本项目是一个先进的钓鱼邮件检测系统，结合了传统基于规则的检测方法与现代机器学习和大语言模型（LLM）技术，旨在提高对钓鱼邮件的识别准确率和上下文理解能力。

## 分步安装指导

### 1. 环境准备

首先，确保系统已安装 Python 3.8 或更高版本。推荐使用虚拟环境以避免依赖冲突。

```bash
# 创建虚拟环境
python -m venv phishing_detector_env

# 激活虚拟环境
# Windows:
phishing_detector_env\Scripts\activate
# Linux/Mac:
source phishing_detector_env/bin/activate
```

### 2. 克隆项目代码

```bash
git clone <repository-url>
cd phishing_email_detection
```

### 3. 安装依赖包

```bash
pip install -r requirements.txt
```

### 4. 配置API密钥（可选）

如果要使用LLM功能，需要配置DeepSeek API密钥：

```bash
# Windows:
set DEEPSEEK_API_KEY=your_api_key_here
# Linux/Mac:
export DEEPSEEK_API_KEY='your_api_key_here'
```

## 多种运行方式说明

### 1. 命令行模式

#### 传统检测方法
```bash
python src/main.py --method traditional --email-text "Your email content here"
```

#### LLM检测方法
```bash
python src/main.py --method llm --email-text "Your email content here"
```

#### 混合检测方法（默认）
```bash
# 从文件读取邮件
python src/main.py --method hybrid --email-file /path/to/email.txt

# 直接输入邮件文本
python src/main.py --method hybrid --email-text "Your email content here"

# 使用默认示例邮件
python src/main.py --method hybrid
```

### 2. Web界面模式

启动Web服务：
```bash
python webapp/app.py
```

在浏览器中访问 `http://localhost:5000`，在页面上输入或粘贴邮件内容进行检测。

### 3. 训练新模型

#### 训练传统机器学习模型（使用人工生成数据）
```bash
# 使用默认参数训练
python train_model.py

# 指定使用人工生成数据集
python train_model.py --dataset human-generated

# 指定模型类型
python train_model.py --model-type ensemble
```

#### 训练传统机器学习模型（使用LLM生成数据）
```bash
# 使用LLM生成的数据训练传统机器学习模型
python train_llm_model.py

# 指定使用LLM生成数据集
python train_llm_model.py --dataset llm-generated
```

## 常见问题及解决方案

### 1. 模块导入错误

**问题**：出现 `ModuleNotFoundError` 或 `ImportError` 错误
**解决方案**：
- 确认虚拟环境已激活
- 重新安装依赖：`pip install -r requirements.txt`

### 2. API密钥相关错误

**问题**：使用LLM方法时出现认证错误
**解决方案**：
- 检查DEEPSEEK_API_KEY环境变量是否已正确设置
- 重新设置环境变量并重启程序

### 3. 模型文件缺失

**问题**：程序提示找不到模型文件
**解决方案**：
- 运行训练脚本生成模型：
  - 使用人工数据：`python train_model.py`
  - 使用LLM数据：`python train_llm_model.py`
- 或从备份源获取预训练模型文件

### 4. 内存不足

**问题**：训练过程中出现内存不足错误
**解决方案**：
- 减少数据集大小
- 调整批处理大小参数（如果支持）

### 5. Web界面无法访问

**问题**：访问 http://localhost:5000 失败
**解决方案**：
- 确认已运行 `python webapp/app.py`
- 检查端口5000是否被其他程序占用
- 检查防火墙设置

## 清理与卸载

### 停止服务
- 按 `Ctrl+C` 停止运行中的Python服务

### 退出虚拟环境
```bash
deactivate
```

## 性能优化建议

1. 对于大量邮件批量检测，建议使用命令行模式而非Web界面
2. 定期更新模型以适应新的钓鱼邮件特征
3. 在生产环境中使用Gunicorn等WSGI服务器部署Web应用
4. 使用GPU加速（如果可用）以提高LLM检测速度