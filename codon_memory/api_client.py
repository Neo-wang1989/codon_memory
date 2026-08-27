"""在线大模型客户端：OpenAI 兼容 API（生成 + 嵌入）。

推荐服务商（均提供 OpenAI 兼容端点）：
- deepseek    https://api.deepseek.com/v1             chat: deepseek-chat
- qwen        https://dashscope.aliyuncs.com/compatible-mode/v1
               chat: qwen-plus    embed: text-embedding-v3
- moonshot    https://api.moonshot.cn/v1              chat: kimi-latest
- zhipu       https://open.bigmodel.cn/api/paas/v4    chat: glm-4
- siliconflow https://api.siliconflow.cn/v1           chat: Qwen/Qwen2.5-7B-Instruct
                                                      embed: BAAI/bge-m3
- openai      https://api.openai.com/v1               chat: gpt-4o-mini

配置：环境变量 LLM_API_KEY / LLM_BASE_URL / LLM_CHAT_MODEL / LLM_EMBED_MODEL，
或直接传构造参数 / 用 PROVIDERS 预设名。
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

PROVIDERS: Dict[str, dict] = {
    "deepseek": {"base": "https://api.deepseek.com/v1", "chat": "deepseek-chat"},
    "qwen": {"base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
             "chat": "qwen-plus", "embed": "text-embedding-v3"},
    "moonshot": {"base": "https://api.moonshot.cn/v1", "chat": "kimi-latest"},
    "zhipu": {"base": "https://open.bigmodel.cn/api/paas/v4", "chat": "glm-4"},
    "siliconflow": {"base": "https://api.siliconflow.cn/v1",
                    "chat": "Qwen/Qwen2.5-7B-Instruct", "embed": "BAAI/bge-m3"},
    "openai": {"base": "https://api.openai.com/v1",
               "chat": "gpt-4o-mini", "embed": "text-embedding-3-small"},
}


def _post_json(url: str, payload: dict, api_key: str, timeout: int) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


class ApiChatClient:
    """OpenAI 兼容 Chat Completions 客户端。"""

    def __init__(self, model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 provider: Optional[str] = None,
                 timeout: int = 180):
        if provider:
            base_url = base_url or PROVIDERS[provider]["base"]
            model = model or PROVIDERS[provider]["chat"]
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("LLM_CHAT_MODEL", "deepseek-chat")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.timeout = timeout
        self.last_usage: Dict[str, int] = {"prompt": 0, "completion": 0,
                                           "total": 0}
        self.usage_total: Dict[str, int] = {"prompt": 0, "completion": 0,
                                            "total": 0}
        if not self.api_key:
            raise ValueError("缺少 API Key：设置环境变量 LLM_API_KEY 或传 api_key")
        if not self.base_url:
            raise ValueError("缺少 API 地址：设置 LLM_BASE_URL 或传 base_url/provider")

    def chat(self, messages: List[dict], max_tokens: int = 400,
             temperature: float = 0.0, retries: int = 4,
             thinking: Optional[dict] = None) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "max_tokens": max_tokens, "temperature": temperature}
        if thinking is not None:
            payload["thinking"] = thinking
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                data = _post_json(self.base_url + "/chat/completions", payload,
                                  self.api_key, self.timeout)
                msg = data["choices"][0]["message"]
                usage = data.get("usage") or {}
                self.last_usage = {
                    "prompt": int(usage.get("prompt_tokens", 0)),
                    "completion": int(usage.get("completion_tokens", 0)),
                    "total": int(usage.get("total_tokens", 0)),
                }
                for _k in self.last_usage:
                    self.usage_total[_k] += self.last_usage[_k]
                content = msg.get("content") or ""
                if content.strip():
                    return content.strip()
                # content 为空：退而用推理尾部兜底（DeepSeek 推理模型偶发）
                reasoning = msg.get("reasoning_content") or ""
                tail = reasoning.strip().split()[-80:]
                if tail:
                    return " ".join(tail)
                last_err = RuntimeError("空回复")
                time.sleep(1.0 * (attempt + 1))
            except urllib.error.HTTPError as e:
                last_err = e
                body = e.read().decode(errors="replace")[:200]
                retryable = e.code in (429, 500, 502, 503, 504)
                if not retryable:
                    raise RuntimeError(f"API {e.code}: {body}") from e
                time.sleep(1.5 * (attempt + 1))
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"API 重试 {retries} 次仍失败: {last_err}")


class ApiEmbedder:
    """OpenAI 兼容 Embeddings 客户端（实现 TextEmbedder 协议）。"""

    def __init__(self, model: Optional[str] = None,
                 base_url: Optional[str] = None,
                 api_key: Optional[str] = None,
                 provider: Optional[str] = None,
                 batch_size: int = 32, timeout: int = 180):
        if provider:
            base_url = base_url or PROVIDERS[provider]["base"]
            model = model or PROVIDERS[provider].get("embed")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
        self.model = model or os.environ.get("LLM_EMBED_MODEL", "text-embedding-v3")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.batch_size = batch_size
        self.timeout = timeout
        self.dim = 0
        if not self.api_key:
            raise ValueError("缺少 API Key：设置环境变量 LLM_API_KEY 或传 api_key")
        _ = self.embed(["probe"])   # 探测维度

    def embed(self, texts: Sequence[str]) -> torch.Tensor:
        out: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i:i + self.batch_size])
            data = _post_json(self.base_url + "/embeddings",
                              {"model": self.model, "input": batch},
                              self.api_key, self.timeout)
            ordered = sorted(data["data"], key=lambda d: d["index"])
            out.extend(d["embedding"] for d in ordered)
        arr = np.asarray(out, dtype=np.float32)
        self.dim = arr.shape[1]
        return torch.from_numpy(arr)
