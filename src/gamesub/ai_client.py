"""OpenAI 兼容的最小客户端（只用到 chat/completions）。

需求 F4.1：`base_url` / `model` / Key 可配，Key 走 DPAPI。这里刻意不引 openai SDK
（多一个重依赖、且它的错误类型对界面不友好），直接用 requests。

约定：
- 401/403 → 「Key 无效或无权限」；402 → 「余额不足」；429 → 「限流」；
- 5xx / 连接错误 → 重试一次再报错；
- 所有异常都抛 :class:`AiError`，消息是能直接显示在界面上的中文。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

import requests

from .logging_setup import get_logger

log = get_logger(__name__)

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class AiError(RuntimeError):
    """调用 AI 失败；消息可直接展示给用户。"""


@dataclass
class ChatResult:
    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


def _join_url(base_url: str, path: str) -> str:
    base = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/{path.lstrip('/')}"


def _explain_status(status: int, body: str) -> str:
    snippet = body.strip().replace("\n", " ")[:300]
    if status in (401, 403):
        return f"API Key 无效或没有权限（HTTP {status}）：{snippet}"
    if status == 402:
        return f"账户余额不足（HTTP 402）：{snippet}"
    if status == 429:
        return f"请求太频繁被限流（HTTP 429）：{snippet}"
    if status >= 500:
        return f"服务端错误（HTTP {status}）：{snippet}"
    return f"接口返回 HTTP {status}：{snippet}"


class AiClient:
    """一个 base_url + key + model 的组合；线程内复用 session。"""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = "",
        model: str = DEFAULT_MODEL,
        *,
        timeout: float = 90.0,
        extra_headers: dict[str, str] | None = None,
        max_retries: int = 1,
    ) -> None:
        self.base_url = base_url or DEFAULT_BASE_URL
        self.api_key = (api_key or "").strip()
        self.model = model or DEFAULT_MODEL
        self.timeout = float(timeout)
        self.extra_headers = dict(extra_headers or {})
        self.max_retries = max(0, int(max_retries))
        self._session = requests.Session()
        self._direct_session: requests.Session | None = None

    # ---------- 基础信息 ----------
    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def describe(self) -> str:
        """给界面/日志看的描述，绝不包含 Key 本身。"""
        masked = (self.api_key[:5] + "…" + self.api_key[-4:]) if len(self.api_key) > 12 else "未配置"
        return f"{self.model} @ {self.base_url}（Key {masked}）"

    def close(self) -> None:
        self._session.close()

    # ---------- 调用 ----------
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        return headers

    def chat(
        self,
        messages: Iterable[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> ChatResult:
        if not self.configured:
            raise AiError("还没有配置 API Key（设置 → AI，或环境变量 GAMESUB_API_KEY）")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        url = _join_url(self.base_url, "chat/completions")
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._session.post(
                    url, headers=self._headers(), json=payload, timeout=self.timeout
                )
            except requests.exceptions.RequestException as exc:
                last_error = f"连不上接口（{type(exc).__name__}）：{exc}"
                log.warning("AI 请求失败（第 %d 次）：%s", attempt + 1, last_error)
                # 本机注册表里常有残留代理（ProxyServer=127.0.0.1:7890 但没在跑），
                # 第一次失败后换成忽略环境代理的 session 再试，用户不必自己设 NO_PROXY。
                if not self._direct_session and isinstance(
                    exc, (requests.exceptions.ProxyError, requests.exceptions.ConnectionError)
                ):
                    log.info("连接失败，忽略系统/环境代理后重试")
                    self._direct_session = requests.Session()
                    self._direct_session.trust_env = False
                    self._session = self._direct_session
                    continue
                if attempt >= self.max_retries:
                    raise AiError(last_error) from exc
                continue

            if resp.status_code >= 400:
                message = _explain_status(resp.status_code, resp.text)
                log.warning("AI 返回错误（第 %d 次）：%s", attempt + 1, message)
                if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                    last_error = message
                    continue
                raise AiError(message)

            try:
                data = resp.json()
            except ValueError as exc:
                raise AiError(f"接口返回的不是 JSON：{resp.text[:200]}") from exc

            try:
                text = data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError) as exc:
                raise AiError(f"接口返回结构不对：{str(data)[:300]}") from exc

            usage = data.get("usage") or {}
            return ChatResult(
                text=text,
                model=str(data.get("model", self.model)),
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                raw=data,
            )

        raise AiError(last_error or "未知错误")

    def test(self) -> tuple[bool, str]:
        """「测试连接」按钮用：发一句最短的话，返回 (是否成功, 说明)。"""
        try:
            result = self.chat(
                [
                    {"role": "system", "content": "你是连通性测试助手，只回答两个字。"},
                    {"role": "user", "content": "请只回复：OK"},
                ],
                temperature=0.0,
                max_tokens=8,
            )
        except AiError as exc:
            return False, str(exc)
        text = (result.text or "").strip()
        return True, f"连接正常（{result.model}）：{text[:40]}"


def client_from_config(cfg: dict[str, Any], api_key: str) -> AiClient:
    """由 config 的 ``[ai]`` 段构造客户端。"""
    ai = cfg.get("ai") or {}
    headers = ai.get("extra_headers") or {}
    if not isinstance(headers, dict):
        headers = {}
    return AiClient(
        base_url=str(ai.get("base_url") or DEFAULT_BASE_URL),
        api_key=api_key,
        model=str(ai.get("model") or DEFAULT_MODEL),
        timeout=float(ai.get("timeout", 90) or 90),
        extra_headers={str(k): str(v) for k, v in headers.items()},
    )


def parse_json_reply(text: str) -> Any:
    """从模型回复里抠出 JSON（容忍 ```json 围栏和前后废话）。"""
    raw = (text or "").strip()
    if not raw:
        raise AiError("模型返回了空内容")
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        raw = raw[start : end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AiError(f"模型返回的不是合法 JSON：{exc}") from exc
