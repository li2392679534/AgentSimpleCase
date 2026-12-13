# 测试 OpenCode 的模型是否可用（模板文件，可复制到任意项目根目录）

import os
import sys
import uuid

from openai import OpenAI

# 为当前会话生成一个稳定的 ID
session_id = str(uuid.uuid4())

# 从环境变量中获取 OpenCode API Key
OPENCODE_API_KEY = os.getenv("OPENCODE_API_KEY")
if not OPENCODE_API_KEY:
    sys.exit("请先设置环境变量 OPENCODE_API_KEY")
print(OPENCODE_API_KEY)

# 初始化 OpenCode 的 OpenAI 兼容客户端
client = OpenAI(
    api_key=OPENCODE_API_KEY,
    base_url="https://opencode.ai/inference/go/openai/v1",
    default_headers={
        "x-opencode-session": session_id,
    },
)

# 测试模型是否可用
res = client.chat.completions.create(
    model="deepseek-v4-pro",  # 按需替换为实际要用的模型名
    messages=[{"role": "user", "content": "你好，你是谁？"}],
)

print(res.choices[0].message.content)
