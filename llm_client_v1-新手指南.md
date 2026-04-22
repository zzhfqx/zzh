
# LLM Client V1 新手入门指南

## 一、这个文件是做什么的？

这是一个**大语言模型（LLM）调用工具库**，就像一个"万能遥控器"，可以一键调用不同的 AI 模型服务。

### 它能帮你做：
- ✅ 调用本地模型（Ollama）
- ✅ 调用云端 API（Nvidia、硅基流动等）
- ✅ 支持文字对话
- ✅ 支持图片理解（视觉模型）
- ✅ 自动重试（遇到网络问题自动重连）
- ✅ 性能统计（显示生成速度、Token 用量等）

---

## 二、文件结构速览

```
llm_client_v1.py
├── env_config 类        # 配置中心（填 API 密钥、选模型）
├── LLM_Ollama 类        # Ollama 专用处理器
├── LLM_OpenAI 类        # OpenAI 格式处理器（兼容很多云端服务）
└── LLM 类               # 主入口（你主要用这个！）
```

---

## 三、快速开始（5分钟上手）

### 步骤 1：配置你的模型

打开文件，找到 `env_config` 类（第 20 行开始），这里有很多配置选项，**用哪个就把哪个前面的 # 删掉**：

```python
### 示例：使用本地 Ollama 的 qwen3.5:4b 模型
llm_api_key = ""                          # 本地不需要密钥
llm_base_url = 'http://172.29.247.57:11434'  # 改成你的 Ollama 地址
llm_model_name = "qwen3.5:4b"            # 模型名称
```

### 步骤 2：写代码调用

```python
import asyncio
from llm_client_v1 import LLM

async def main():
    # 1. 创建客户端
    async with LLM(
        think=True,          # 是否开启思考模式（DeepSeek/R1 等模型用）
        stream=True,         # 流式输出（字一个一个蹦出来）
        print_chunk=True,    # 实时打印内容
        print_usage=True,    # 显示 Token 用量统计
        backend="ollama"     # 后端类型："ollama" 或 "openai"
    ) as client:
        
        # 2. 发送问题
        prompt = "你好，请介绍一下自己"
        response = await client.acall_llm(prompt)
        
        # 3. 打印结果
        print("\n最终回答:", response)

# 运行
asyncio.run(main())
```

### 步骤 3：运行测试

文件底部已经写好了测试代码，直接运行这个文件就能测试！

```python
# 文件最后几行的测试代码（第 713 行）
async with LLM(think=True, stream=True, print_chunk=True, print_usage=True, backend="ollama") as client:
    prompt = "你是谁"
    llm_res = await client.acall_llm(prompt)
```

---

## 四、核心功能详解

### 1. 文字对话（最常用）

```python
async with LLM(...) as client:
    response = await client.acall_llm("写一首关于春天的诗")
```

### 2. JSON 格式输出

让 AI 严格返回 JSON 格式：

```python
response = await client.acall_llm(
    prompt="返回你的名字和版本，用 JSON 格式",
    return_json=True
)
# 返回的直接是 Python 字典，不用自己解析！
print(response["姓名"])
```

### 3. 图片理解（视觉模型）

```python
response = await client.acall_llm(
    prompt="描述这张图片里有什么",
    img_paths=["test_img/t1.png", "test_img/t2.png"]  # 支持多张图
)
```

### 4. 调整模型参数

```python
response = await client.acall_llm(
    prompt="给我讲个笑话",
    temperature=0.7,      # 创意程度：0=保守，1=放飞自我
    seed=42,              # 随机种子（固定后结果可复现）
    max_retries=5         # 失败重试次数
)
```

---

## 五、参数说明（LLM 初始化）

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `think` | 是否开启思考模式 | 有思考能力的模型用 `True`，否则 `False` |
| `stream` | 流式输出 | `True`（看着字一个个蹦出来更有感觉） |
| `print_chunk` | 实时打印内容 | `True` |
| `print_usage` | 显示统计信息 | `True`（帮你了解 Token 消耗） |
| `backend` | 后端类型 | `"ollama"` 或 `"openai"` |

---

## 六、支持的模型服务

### 1. 本地 Ollama（免费、隐私）
- **优点**：数据不联网、免费、速度快
- **配置**：
  ```python
  llm_base_url = 'http://localhost:11434'  # 或你的局域网地址
  llm_model_name = "qwen3.5:4b"
  backend = "ollama"
  ```

### 2. Nvidia API（云端强大模型）
- **优点**：模型能力强、速度快
- **配置**：
  ```python
  llm_base_url = "https://integrate.api.nvidia.com/v1"
  llm_api_key = "nvapi-你的密钥"
  llm_model_name = "nvidia/nemotron-nano-12b-v2-vl"
  backend = "openai"
  ```

### 3. 硅基流动（国内云端）
- **优点**：国内访问快、模型丰富
- **配置**：
  ```python
  llm_base_url = "https://api.siliconflow.cn/v1/"
  llm_api_key = "sk-你的密钥"
  llm_model_name = "Qwen/Qwen3-8B"
  backend = "openai"
  ```

---

## 七、Ollama / OpenAI / Claude 响应格式详解

### 1. Ollama 支持的格式

根据代码（第 255-256 行），Ollama 支持两种格式：

#### 格式 1：简单 JSON 格式
```python
# 方法 A：使用 return_json=True
response = await client.acall_llm(
    prompt="返回你的名字和版本",
    return_json=True
)

# 方法 B：手动指定 format（底层实现）
call_kwargs["format"] = "json"
```

#### 格式 2：JSON Schema 格式（严格校验）
Ollama 支持完整的 JSON Schema 定义，可以指定字段类型、必填项等：
```python
response_format = {
    "type": "object",
    "properties": {
        "fill_str": {"type": "string"},
        "confidence": {"type": "number"}
    },
    "required": ["fill_str"]
}

response = await client.acall_llm(
    prompt="识别验证码",
    return_json=True,
    response_format=response_format
)
```

---

### 2. OpenAI 格式（代码中的实现）

OpenAI 兼容格式有两种（第 470-471 行）：

#### 格式 1：简单 JSON Object
```python
response_format = {"type": "json_object"}
```

#### 格式 2：完整 JSON Schema（OpenAI 风格）
```python
response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "person_info",           # Schema 名称（必需）
        "strict": True,                   # 严格模式
        "schema": {
            "type": "object",
            "properties": {
                "姓名": {"type": "string"},
                "年龄": {"type": "integer"}
            },
            "required": ["姓名", "年龄"],
            "additionalProperties": False  # 严格模式下必须设为 False
        }
    }
}
```

---

### 3. Claude 格式（补充说明）

虽然这个代码库中没有直接支持 Claude，但 Claude 的格式如下：

#### Claude Messages API 格式：
```python
# Claude 原生请求格式示例
{
    "model": "claude-3-opus-20240229",
    "max_tokens": 1024,
    "messages": [
        {"role": "user", "content": "你好"}
    ]
}
```

#### Claude 的 JSON 模式：
```python
# Claude 使用 JSON Schema 直接放在 system prompt 或消息中
# 或者通过 Anthropic Claude SDK 的工具调用（tool_use）

response_format = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "number"}
    },
    "required": ["name", "age"]
}
```

#### Claude 工具调用格式（用于结构化输出）：
```python
tools = [{
    "name": "output_result",
    "description": "输出结果",
    "input_schema": {
        "type": "object",
        "properties": {
            "fill_str": {"type": "string"}
        },
        "required": ["fill_str"]
    }
}]
```

---

### 格式对比总结表

| 特性 | Ollama 格式 | OpenAI 格式 | Claude 格式 |
|------|------------|-------------|-------------|
| 简单 JSON | `"json"` | `{"type": "json_object"}` | 提示词引导 |
| JSON Schema | 直接传 Schema | 包裹在 `json_schema` 里 | 工具调用 `input_schema` |
| 严格模式 | 支持 | `strict: True` | 支持 |
| 额外字段禁止 | 支持 | `additionalProperties: False` | 支持 |

---

## 八、常见问题

### Q: 报错 "connection refused" 怎么办？
**A**: 检查 Ollama 是否启动，地址和端口是否正确。

### Q: 什么是 Token？
**A**: Token 是 AI 处理文本的基本单位，大概 1 个汉字 = 1-2 个 Token，1 个英文单词 = 1-3 个 Token。

### Q: TTFT 和 TPS 是什么？
- **TTFT** (Time To First Token)：从发送问题到看到第一个字的时间（越短越好）
- **TPS** (Tokens Per Second)：每秒生成多少个 Token（越高越快）

### Q: 怎么知道用了多少 Token？
**A**: 设置 `print_usage=True`，调用后会显示：
```
=== Usage ===========================
输入Token      | 15
输出Token      | 128
总计Token      | 143
总耗时         | 2.345 s
首字延迟(TTFT) | 0.521 s
速度(TPS)      | 54.6 tokens/s
=====================================
```

---

## 九、代码示例集锦

### 示例 1：简单问答
```python
async with LLM(stream=True, print_chunk=True, backend="ollama") as client:
    res = await client.acall_llm("1+1等于几？")
```

### 示例 2：JSON 结构化输出
```python
async with LLM(...) as client:
    res = await client.acall_llm(
        prompt="返回：姓名、年龄、职业",
        return_json=True
    )
    print(res["姓名"])  # 直接当字典用
```

### 示例 3：图片识别验证码
```python
async with LLM(...) as client:
    res = await client.acall_llm(
        prompt="识别验证码中的数学题并计算结果，格式：{\"result\": \"数字\"}",
        img_paths=["captcha.png"],
        return_json=True
    )
    print("答案:", res["result"])
```

---

## 十、小白Tips

1. **先跑通示例**：文件底部的测试代码直接运行，看到输出再改自己的
2. **注释掉不用的配置**：配置项前面加 `#` 就不会生效
3. **看报错信息**：报错会提示是网络问题、密钥问题还是模型问题
4. **Token 太长会被截断**：如果提示词太长，会自动截断到 30000 字符（可在 `env_config` 改）

---

## 十一、技术进阶（可选）

### 想了解内部工作原理？

```
你的代码
    ↓
LLM.acall_llm()  ← 主入口，处理图片/文字
    ↓
选择后端：LLM_OpenAI 或 LLM_Ollama
    ↓
acall_base()  ← 负责重试、错误处理
    ↓
_process_stream()  ← 处理流式输出
    ↓
_usage_process()  ← 统计 Token 和速度
```

### 想修改默认配置？

在 `env_config` 类里改：
```python
Limit_Token_Force = 30000      # 最大提示词长度
Rate_Limit_Wait = 60            # 触发限流时等待多少秒
```

---

祝你使用愉快！有问题先看报错信息，大部分问题都能解决~ 🚀

