"""Hosted-model adapters (standard library HTTP). Keys are read server-side from environment variables and never
leave the backend.

No model identifiers are built in. The dashboard offers only identifiers that either the provider's own model-list
endpoint returns for the configured key, or that the researcher wrote in <PROVIDER>_MODELS in .env.
"""
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

PROVIDERS = {
    "openai": ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "anthropic": ("anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
    "gemini": ("gemini", "https://generativelanguage.googleapis.com/v1beta", "GEMINI_API_KEY"),
    "mistral": ("openai", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "openrouter": ("openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together": ("openai", "https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "huggingface": ("openai", "https://router.huggingface.co/v1", "HF_TOKEN"),
    "custom": ("openai", "", "CUSTOM_API_KEY"),
}
# Model families reachable through each provider (for the dashboard's description; the model list itself always comes
# from the provider). Llama and Mistral models are available through OpenRouter, Together and Hugging Face.
LABELS = {"openai": "OpenAI", "anthropic": "Anthropic Claude", "gemini": "Google Gemini", "mistral": "Mistral",
          "openrouter": "OpenRouter (Llama, Mistral, Qwen and others)", "together": "Together (Llama, Mistral and others)",
          "huggingface": "Hugging Face", "custom": "Custom OpenAI-compatible endpoint"}
MAX_BACKOFF_S = 8.0
MAX_TOKENS = 400


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, fatal: bool = False):
        super().__init__(message)
        self.status, self.fatal = status, fatal


@dataclass
class Completion:
    text: str
    returned_model: str | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int


def _http(url: str, headers: dict, body: dict, timeout: float):
    request = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def base_url(provider: str) -> str:
    if provider == "custom":
        return os.environ.get("CUSTOM_BASE_URL", "").strip()
    return PROVIDERS[provider][1]


def configured(provider: str) -> bool:
    if provider not in PROVIDERS:
        return False
    env = PROVIDERS[provider][2]
    if provider == "custom" and not os.environ.get("CUSTOM_BASE_URL"):
        return False
    return bool(env and os.environ.get(env))


def is_local(provider: str) -> bool:
    """A custom endpoint on this computer (e.g. a self-hosted OpenAI-compatible server) answers one request at a time."""
    base = base_url(provider) if provider in PROVIDERS else ""
    return base.startswith("http://127.0.0.1") or base.startswith("http://localhost")


def timeout_for(provider: str, default: float) -> float:
    """A model served on this computer is usually slower than a hosted API."""
    if is_local(provider):
        try:
            return max(10.0, min(900.0, float(os.environ.get("LOCAL_TIMEOUT_S", "240"))))
        except ValueError:
            return 240.0
    return default


def _get(url: str, headers: dict, timeout: float):
    request = urllib.request.Request(url, method="GET", headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


def _chat_capable(provider: str, model_id: str, info: dict) -> bool:
    if provider == "gemini":
        return "generateContent" in (info.get("supportedGenerationMethods") or [])
    if provider == "openai":
        bad = ("embedding", "whisper", "tts", "dall-e", "moderation", "image", "audio", "realtime", "transcribe",
               "search", "davinci", "babbage", "computer-use")
        return not any(b in model_id for b in bad)
    return True


_MODEL_CACHE: dict = {}


def list_models(provider: str, timeout: float = 8.0, transport=_get) -> dict:
    """Cached: 10 minutes after success, 60 seconds after a failure, so page loads never wait on the network."""
    hit = _MODEL_CACHE.get(provider)
    if hit and time.monotonic() < hit[0] and transport is _get:
        return hit[1]
    result = _list_models(provider, timeout, transport)
    if transport is _get:
        ttl = 600 if not result["error"] else (10 if is_local(provider) else 60)
        _MODEL_CACHE[provider] = (time.monotonic() + ttl, result)
    return result


def _list_models(provider: str, timeout: float, transport) -> dict:
    """Exact identifiers the provider currently lists for this key, or the explicit <PROVIDER>_MODELS override.
    Returns {"models": [...], "source": "provider" | "env", "error": None | text}. Never raises."""
    override = [m.strip() for m in os.environ.get(f"{provider.upper()}_MODELS", "").split(",") if m.strip()]
    if override:
        return {"models": override, "source": "env", "error": None}
    if not configured(provider):
        return {"models": [], "source": None, "error": "not configured"}
    style, _, env = PROVIDERS[provider]
    key = os.environ[env]
    base = base_url(provider).rstrip("/")
    try:
        if style == "anthropic":
            data = transport(f"{base}/models?limit=100", {"x-api-key": key, "anthropic-version": "2023-06-01"}, timeout)
            items = [(m["id"], m) for m in data.get("data", [])]
        elif style == "gemini":
            data = transport(f"{base}/models?pageSize=200", {"x-goog-api-key": key}, timeout)
            items = [(m["name"].removeprefix("models/"), m) for m in data.get("models", [])]
        else:
            data = transport(f"{base}/models", {"Authorization": f"Bearer {key}"}, timeout)
            items = [(m["id"], m) for m in data.get("data", [])]
    except urllib.error.HTTPError as err:
        return {"models": [], "source": "provider",
                "error": "invalid or unauthorised API key" if err.code in (401, 403) else f"provider returned HTTP {err.code}"}
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        return {"models": [], "source": "provider", "error": "provider not reachable (offline?)"}
    except (KeyError, ValueError, TypeError):
        return {"models": [], "source": "provider", "error": "unexpected model-list format"}
    models = sorted({mid for mid, info in items if _chat_capable(provider, mid, info)})
    return {"models": models, "source": "provider", "error": None if models else "provider listed no chat models"}


def _build(style, base, key, model, prompt, provider, system=None):
    """Request body. No sampling parameters (temperature etc.) are sent: every model runs with its provider's defaults.
    `system` is the optional system prompt of a deployment-condition experiment."""
    if style == "anthropic":
        body = {"model": model, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": prompt}]}
        if system:
            body["system"] = system
        return (f"{base}/messages", {"x-api-key": key, "anthropic-version": "2023-06-01"}, body)
    if style == "gemini":
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": MAX_TOKENS}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return (f"{base}/models/{model}:generateContent", {"x-goog-api-key": key}, body)
    limit = "max_completion_tokens" if provider == "openai" else "max_tokens"
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return (f"{base}/chat/completions", {"Authorization": f"Bearer {key}"}, {"model": model, limit: MAX_TOKENS, "messages": messages})


def _parse(style, data):
    if style == "anthropic":
        usage = data.get("usage", {})
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return text, data.get("model"), usage.get("input_tokens"), usage.get("output_tokens")
    if style == "gemini":
        usage = data.get("usageMetadata", {})
        candidates = data.get("candidates") or [{}]
        text = "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", []))
        return text, data.get("modelVersion"), usage.get("promptTokenCount"), usage.get("candidatesTokenCount")
    usage = data.get("usage") or {}
    text = data["choices"][0]["message"].get("content") or ""
    return text, data.get("model"), usage.get("prompt_tokens"), usage.get("completion_tokens")


def _quota_exhausted(err) -> bool:
    """A 429 can mean 'slow down' (retry) or 'no quota left' (stop). Providers say which in the error body."""
    try:
        body = err.read().decode("utf-8", "replace").lower()
    except Exception:
        return False
    return any(k in body for k in ("insufficient_quota", "quota exceeded", "exceeded your current quota", "billing",
                                   "resource_exhausted", "credit balance"))


def complete(provider: str, model: str, prompt: str, endpoint: str | None = None, *, system: str | None = None,
             retries: int = 2, timeout: float = 45, transport=_http, sleep=time.sleep) -> Completion:
    """One bounded call: timeout per attempt, at most `retries` retries on 408/429/5xx/network errors with capped
    backoff (Retry-After honoured up to MAX_BACKOFF_S). Authentication and not-found errors are fatal (no retry)."""
    if provider not in PROVIDERS:
        raise ProviderError(f"unknown provider {provider!r}", fatal=True)
    style, _, env = PROVIDERS[provider]
    key = os.environ.get(env, "")
    if not key:
        raise ProviderError(f"{env} is not set on the server", fatal=True)
    base = (endpoint if provider == "custom" and endpoint else base_url(provider)) or ""
    if not base.startswith("https://") and not base.startswith("http://127.0.0.1") \
            and not base.startswith("http://localhost"):
        raise ProviderError("endpoint must use https (or be local)", fatal=True)
    url, headers, body = _build(style, base.rstrip("/"), key, model, prompt, provider, system)
    for attempt in range(retries + 1):
        start = time.perf_counter()
        try:
            data = transport(url, headers, body, timeout)
            text, returned, tin, tout = _parse(style, data)
            if not (text or "").strip():
                # recorded as a failed request (never scored, never replaced by anything)
                raise ProviderError("empty response from provider (no text returned)")
            return Completion(text, returned, tin, tout, int((time.perf_counter() - start) * 1000))
        except urllib.error.HTTPError as err:
            if err.code in (401, 403):
                raise ProviderError("invalid or unauthorised API credentials", err.code, fatal=True) from None
            if err.code == 404:
                raise ProviderError("model or endpoint not found", err.code, fatal=True) from None
            if err.code == 402 or (err.code == 429 and _quota_exhausted(err)):
                raise ProviderError("API quota or credit exhausted for this key", err.code, fatal=True) from None
            if err.code not in (408, 429, 500, 502, 503, 504, 529) or attempt == retries:
                raise ProviderError(f"provider returned HTTP {err.code}", err.code) from None
            retry_after = err.headers.get("Retry-After") if err.headers else None
            sleep(min(MAX_BACKOFF_S, float(retry_after) if (retry_after or "").isdigit() else 2.0 ** attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            if attempt == retries:
                raise ProviderError(f"network error: {type(err).__name__}") from None
            sleep(min(MAX_BACKOFF_S, 2.0 ** attempt))
        except (KeyError, IndexError, ValueError):
            raise ProviderError("unexpected response format from provider") from None
