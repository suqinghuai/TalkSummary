# TalkSummary

## 项目介绍

TalkSummary 是一个基于大语言模型的聊天记录整理总结工具，能够自动对聊天记录进行分批总结，并进行深度分析。

### 主要功能

- **智能分批总结**：自动将聊天记录按消息条数分块，分批发送给大模型进行总结
- **Token超限处理**：自动检测并处理模型上下文长度限制，超大文件自动切割
- **深度分析**：基于总结内容进行事件进展、双方关系、人物性格等多维度分析
- **Markdown输出**：所有结果以Markdown格式保存，便于阅读和分享

### 支持的聊天记录格式

- TXT格式
- 消息之间以空行分隔
- 支持多行消息（如时间戳+文本+表情包）

## 快速开始

### 面向使用者(使用exe文件)

1. **下载程序**
   - 从项目发布页下载最新版本的 `TalkSummary.exe`

2. **配置API**
   - 打开 `config.ini` 文件
   - 填写API密钥和相关配置

3. **准备聊天记录**
   - 将聊天记录保存为TXT文件，放在程序同目录下
   - 确保消息之间以空行分隔

4. **运行程序**
   - 双击 `TalkSummary.exe`
   - 按照提示选择要处理的文件

### 面向开发者（从源码运行）

```bash
# 克隆项目
git clone <项目地址>

# 进入项目目录
cd <项目目录>

# 激活虚拟环境
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt

# 运行程序
python main.py
```

### 命令行参数

```bash
# 交互式选择文件
python main.py

# 指定单个文件处理
python main.py --file 聊天记录.txt

# 处理所有文件
python main.py --all
```

## 配置说明

配置文件 `config.ini` 包含以下参数：

```ini
[AI]
api_key = your_api_key        # API密钥
url = https://api.example.com # API地址
model = your_model_name       # 模型名称
temperature = 0.3             # 温度参数

[analysis]
max_tokens = 128000           # 模型最大上下文长度
chunk_size = 1000             # 单次总结处理的消息数
summary_size = 1000           # 单次总结生成的token数
overlap_ratio = 0.2           # 分块重叠比例
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `api_key` | 大模型API密钥 | - |
| `url` | API服务地址 | - |
| `model` | 使用的模型名称 | - |
| `temperature` | 生成温度，值越低越确定性 | 0.3 |
| `max_tokens` | 模型最大上下文长度（token） | 128000 |
| `chunk_size` | 单次处理的消息条数 | 1000 |
| `summary_size` | 单次总结的最大token数 | 1000 |
| `overlap_ratio` | 分块重叠比例，保持上下文连贯 | 0.2 |

## 实现方法

### 工作流程

1. **文件扫描**：扫描目录下所有TXT文件（排除requirements.txt）
2. **消息解析**：按空行分割消息，统计消息条数
3. **Token估算**：估算总结所需的token数
4. **智能切割**：如果token超限，自动切割文件
5. **分批总结**：将消息分块发送给大模型总结
6. **深度分析**：基于总结内容进行多维度分析
7. **结果保存**：将结果写入Markdown文件

### 核心算法

#### 消息解析
```
使用正则表达式 \n\s*\n 按空行分割消息
支持多行消息（如时间戳+文本+表情包）
```

#### 分块策略
```
每个块包含 chunk_size 条消息
相邻块之间有 overlap_ratio * chunk_size 条消息重叠
确保上下文连贯性
```

#### Token估算
```
估算公式：总token数 ≈ 总结块数 × 单次总结token数
总结块数 = 1 + ceil((消息数 - chunk_size) / (chunk_size × (1 - overlap_ratio)))
```

#### 文件切割
```
当估算token数 > max_tokens时触发切割
每份消息数 ≈ (max_tokens / summary_size) × chunk_size × 0.8
预留20%余量确保安全
```

### 技术栈

- **语言**：Python 3.12+
- **框架**：OpenAI Python SDK
- **依赖**：
  - `openai==2.33.0`
  - `pyinstaller`（用于打包）

## 版本日志

### v1.0.0 (2026-04-29)

- ✅ 基础功能实现
- ✅ 聊天记录分批总结
- ✅ Markdown格式输出
- ✅ 配置文件支持
- ✅ 命令行参数支持
- ✅ 智能文件切割
- ✅ Token超限自动处理
- ✅ 分块重叠机制
- ✅ 重试机制（限流处理）
- ✅ 交互式文件选择
- ✅ 消息解析优化（空行分隔）
- ✅ 深度分析功能增强
- ✅ 代码结构优化
- ✅ 详细日志输出

## 许可证

本项目采用 Prosperity Public License 2.0.0 许可证，详见 LICENSE 文件。