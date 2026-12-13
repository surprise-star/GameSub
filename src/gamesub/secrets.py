"""API Key 的本地加密存储（Windows DPAPI）。

设计口径见需求 13.6：`CryptProtectData`（`CRYPTPROTECT_UI_FORBIDDEN`），密文 base64
写进 `config.toml` 的 `[ai] api_key_dpapi`，**磁盘上不留明文**；优先级
环境变量 `GAMESUB_API_KEY` > DPAPI > 未配置。

DPAPI 绑定「当前用户 + 当前机器」，换机或换用户解不开，属预期行为。
"""
from __future__ import annotations

import base64
import ctypes
import os
from ctypes import wintypes
from typing import Any

from .logging_setup import get_logger

log = get_logger(__name__)

Config = dict[str, Any]

ENV_KEY = "GAMESUB_API_KEY"
CRYPTPROTECT_UI_FORBIDDEN = 0x01


class SecretError(RuntimeError):
    """DPAPI 加解密失败（或当前平台不支持）。"""


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _as_blob(data: bytes) -> tuple[_DATA_BLOB, ctypes.Array]:
    buf = ctypes.create_string_buffer(data, len(data))
    return _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf


def _crypt32():
    if os.name != "nt":
        raise SecretError("DPAPI 只在 Windows 上可用")
    return ctypes.WinDLL("crypt32", use_last_error=True)


def _kernel32():
    return ctypes.WinDLL("kernel32", use_last_error=True)


def protect(text: str) -> str:
    """明文 → base64(DPAPI 密文)。"""
    if text == "":
        return ""
    crypt32 = _crypt32()
    data_in, _keep = _as_blob(text.encode("utf-8"))
    data_out = _DATA_BLOB()
    ok = crypt32.CryptProtectData(
        ctypes.byref(data_in),
        None,
        None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(data_out),
    )
    if not ok:
        raise SecretError(f"CryptProtectData 失败：{ctypes.get_last_error()}")
    try:
        blob = ctypes.string_at(data_out.pbData, data_out.cbData)
    finally:
        _kernel32().LocalFree(data_out.pbData)
    return base64.b64encode(blob).decode("ascii")


def unprotect(blob_b64: str) -> str:
    """base64(DPAPI 密文) → 明文。"""
    if not blob_b64:
        return ""
    try:
        raw = base64.b64decode(blob_b64, validate=True)
    except Exception as exc:  # noqa: BLE001 - 用户可能手改了配置
        raise SecretError(f"密文不是合法 base64：{exc}") from exc

    crypt32 = _crypt32()
    data_in, _keep = _as_blob(raw)
    data_out = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(data_in),
        None,
        None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(data_out),
    )
    if not ok:
        raise SecretError(f"CryptUnprotectData 失败（换机器/换用户会这样）：{ctypes.get_last_error()}")
    try:
        return ctypes.string_at(data_out.pbData, data_out.cbData).decode("utf-8")
    finally:
        _kernel32().LocalFree(data_out.pbData)


def resolve_api_key(cfg: Config) -> tuple[str, str]:
    """返回 ``(key, source)``，source ∈ {"env", "dpapi", "none"}。"""
    env = os.environ.get(ENV_KEY, "").strip()
    if env:
        return env, "env"
    blob = str(cfg.get("ai", {}).get("api_key_dpapi", "") or "")
    if not blob:
        return "", "none"
    try:
        return unprotect(blob), "dpapi"
    except SecretError as exc:
        log.warning("API Key 解密失败：%s", exc)
        return "", "none"


def store_api_key(cfg: Config, key: str) -> str:
    """把明文加密后写进 ``cfg["ai"]["api_key_dpapi"]``，返回密文。

    调用方负责 ``save_config``；本函数不落盘，避免半截状态。
    """
    blob = protect(key.strip())
    cfg.setdefault("ai", {})["api_key_dpapi"] = blob
    return blob
