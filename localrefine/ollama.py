"""Ollama client.

Every call goes only to the Settings.ollama_base_url address.
No proxy is used: HTTP_PROXY must not send the code elsewhere.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class OllamaError(Exception):
    """An Ollama call error that should be shown to the user."""


class OllamaUnavailable(OllamaError):
    """The service does not respond, or the call stopped on a timeout."""


def service_down(exc: BaseException) -> bool:
    """True when Ollama itself is gone. A timeout is one model, not the service."""
    if not isinstance(exc, OllamaUnavailable):
        return False
    text = str(exc).lower()
    return "timeout" not in text and "timed out" not in text


class ModelNotFound(OllamaError):
    """The requested tag is not installed."""


class EmptyModelResponse(OllamaError):
    """The model replied, but the visible text was empty."""


@dataclass(frozen=True)
class ChatResult:
    """Text and timing for one call.

    tokens_per_second is computed from Ollama's eval_count / eval_duration figures.
    wall_seconds is the time the user waited, including queueing.
    """

    content: str
    wall_seconds: float
    prompt_tokens: int
    output_tokens: int
    prompt_seconds: float
    eval_seconds: float
    total_seconds: float
    tokens_per_second: float
    # True when Ollama stopped because num_predict was reached (done_reason "length").
    truncated: bool = False


CallObserver = Callable[[str, str, ChatResult], None]


def chat_result(content: str, body: dict[str, Any], wall_seconds: float) -> ChatResult:
    """Build a measurement from an Ollama response. Times are nanoseconds."""
    output_tokens = _nonneg_int(body.get("eval_count"))
    eval_seconds = _ns_to_seconds(body.get("eval_duration"))
    prompt_tokens = _nonneg_int(body.get("prompt_eval_count"))
    prompt_seconds = _ns_to_seconds(body.get("prompt_eval_duration"))
    total_seconds = _ns_to_seconds(body.get("total_duration")) or wall_seconds
    if output_tokens <= 0:
        output_tokens = max(1, len(content.split()))
    if eval_seconds > 0:
        tokens_per_second = output_tokens / eval_seconds
    elif wall_seconds > 0:
        tokens_per_second = output_tokens / wall_seconds
    else:
        tokens_per_second = 0.0
    truncated = str(body.get("done_reason") or "").lower() == "length"
    return ChatResult(
        content=content,
        wall_seconds=max(0.0, wall_seconds),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prompt_seconds=prompt_seconds,
        eval_seconds=eval_seconds,
        total_seconds=max(0.0, total_seconds),
        tokens_per_second=tokens_per_second,
        truncated=truncated,
    )


@dataclass(frozen=True)
class InstalledModel:
    """One tag installed in Ollama. Size is in bytes."""

    name: str
    tag: str
    size_bytes: int
    digest: str
    modified_at: str
    family: str = ""
    parameter_size: str = ""
    quantization: str = ""

    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024 ** 3)

    @property
    def version(self) -> str:
        """Short identifier: the tag and the start of the digest."""
        short = self.digest.removeprefix("sha256:")[:12]
        if self.tag and short:
            return f"{self.tag} · {short}"
        return self.tag or short or "–"


def parse_installed_model(item: dict[str, Any]) -> InstalledModel | None:
    """Read one /api/tags item. An invalid item is skipped."""
    name = str(item.get("name") or item.get("model") or "").strip()
    if not name:
        return None
    tag = name.split(":", 1)[1] if ":" in name else ""
    details = item.get("details") if isinstance(item.get("details"), dict) else {}
    try:
        size = int(item.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    return InstalledModel(
        name=name,
        tag=tag,
        size_bytes=max(0, size),
        digest=str(item.get("digest") or ""),
        modified_at=str(item.get("modified_at") or ""),
        family=str(details.get("family") or ""),
        parameter_size=str(details.get("parameter_size") or ""),
        quantization=str(details.get("quantization_level") or ""),
    )


class ChatClient(Protocol):
    """Both OllamaClient and the test script implement this."""

    base_url: str

    def health(self) -> str: ...

    def list_models(self) -> list[str]: ...

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_predict: int = 1024,
        num_ctx: int = 0,
        think: bool = False,
    ) -> ChatResult: ...


def is_embedding_model(name: str) -> bool:
    """Embedding models are not used for chat or evaluation."""
    lowered = name.lower()
    return any(part in lowered for part in ("embed", "embedding"))


def probe_tags(base_url: str, timeout: float = 2.0) -> int:
    """Return the number of installed tags. Raises if the service does not respond."""
    url = base_url.rstrip("/") + "/api/tags"
    request = urllib.request.Request(url, method="GET")
    try:
        with _opener().open(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise OllamaUnavailable(str(exc)) from exc
    models = payload.get("models") or []
    return len(models)


class OllamaClient:
    """Synchronous client for Ollama's native /api/chat interface."""

    def __init__(self, base_url: str, *, timeout_seconds: float = 600) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        # The caller sets this when the model's share of RAM should be locked.
        self.extra_options = None

    def health(self) -> str:
        """Version string, or 'ok' if /api/version is missing but tags are visible."""
        self.list_models()
        try:
            payload = self._get("/api/version", timeout=5)
        except OllamaError:
            return "ok"
        version = payload.get("version")
        return str(version) if version else "ok"

    def list_model_info(self) -> list[InstalledModel]:
        """Installed tags with size, digest, and family."""
        payload = self._get("/api/tags", timeout=10)
        models: list[InstalledModel] = []
        for item in payload.get("models") or []:
            if not isinstance(item, dict):
                continue
            parsed = parse_installed_model(item)
            if parsed is not None:
                models.append(parsed)
        return models

    def list_models(self) -> list[str]:
        return [model.name for model in self.list_model_info()]

    def unload_model(self, model: str) -> None:
        """Unload the model from memory. The next load gets the new memory settings."""
        self._post("/api/generate", {"model": model, "keep_alive": 0, "stream": False}, timeout=120)

    def load_model(self, model: str, *, mlock: bool) -> None:
        """Load the model ahead of time. Layers fill VRAM first, then RAM."""
        payload: dict[str, Any] = {"model": model, "keep_alive": -1, "stream": False}
        if mlock:
            payload["options"] = {"use_mlock": True}
        self._post("/api/generate", payload, timeout=self.timeout_seconds)

    def ensure_model(self, model: str) -> None:
        installed = set(self.list_models())
        if model not in installed:
            raise ModelNotFound(
                f"model is not installed: {model}. Run: ollama pull {model}"
            )

    def pull_model(self, model: str) -> None:
        """Download one tag. The caller decides when this runs."""
        name = model.strip()
        if not name or any(character.isspace() for character in name) or ".." in name:
            raise OllamaError("model name is not valid")
        body = self._post(
            "/api/pull",
            {"name": name, "stream": False},
            timeout=max(self.timeout_seconds, 3600),
        )
        if body.get("error"):
            raise OllamaError(str(body["error"]))
        status = str(body.get("status") or "")
        if status and "success" not in status.lower():
            raise OllamaError(status)

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        num_predict: int = 1024,
        num_ctx: int = 0,
        think: bool = False,
    ) -> ChatResult:
        """One chat reply. A dropped connection is retried; a timeout is not."""
        delays = (0.0, 0.4, 1.2)
        last: OllamaUnavailable | None = None
        for attempt, delay in enumerate(delays):
            if delay:
                time.sleep(delay)
            try:
                return self._chat_once(
                    model,
                    messages,
                    temperature=temperature,
                    num_predict=num_predict,
                    num_ctx=num_ctx,
                    think=think,
                )
            except OllamaUnavailable as exc:
                last = exc
                if "timeout" in str(exc).lower() or attempt == len(delays) - 1:
                    raise
        assert last is not None
        raise last

    def _chat_once(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        num_predict: int,
        num_ctx: int,
        think: bool,
    ) -> ChatResult:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": num_predict,
        }
        # num_ctx is sent only if the user set it. The default 0
        # keeps the context baked into the model tag.
        if num_ctx and num_ctx > 0:
            options["num_ctx"] = num_ctx
        if self.extra_options is not None:
            try:
                extra = self.extra_options(model) or {}
            except Exception:
                extra = {}
            if isinstance(extra, dict):
                for key, value in extra.items():
                    options.setdefault(key, value)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": -1,
            "options": options,
            "think": bool(think),
        }
        # Wall clock includes queueing. Ollama's own durations do not.
        started = time.perf_counter()
        try:
            body = self._post("/api/chat", payload, timeout=self.timeout_seconds)
        except OllamaError as exc:
            message = str(exc).lower()
            # An old Ollama does not know the think field. Too small a lock limit rejects mlock.
            if "think" in message:
                payload.pop("think", None)
                body = self._post("/api/chat", payload, timeout=self.timeout_seconds)
            elif "mlock" in message and options.pop("use_mlock", None):
                payload["options"] = options
                body = self._post("/api/chat", payload, timeout=self.timeout_seconds)
            else:
                raise
        wall_seconds = time.perf_counter() - started
        if body.get("error"):
            message = str(body["error"])
            if "not found" in message.lower():
                raise ModelNotFound(message)
            raise OllamaError(message)
        message = body.get("message") or {}
        content = str(message.get("content") or "").strip()
        if not content:
            raise EmptyModelResponse(
                f"{model} returned an empty response. "
                "If the model uses thinking, keep think=false or increase num_predict."
            )
        return chat_result(content, body, wall_seconds)

    def _get(self, path: str, timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(self.base_url + path, method="GET")
        return self._read(request, timeout)

    def _post(self, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "LocalRefine/0.1"},
            method="POST",
        )
        return self._read(request, timeout)

    def _read(self, request: urllib.request.Request, timeout: float) -> dict[str, Any]:
        try:
            with _opener().open(request, timeout=timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            if exc.code == 404:
                raise ModelNotFound(detail or "model not found") from exc
            raise OllamaError(f"HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            raise OllamaUnavailable(
                f"timeout ({timeout:.0f} s) at {self.base_url}"
            ) from exc
        except urllib.error.URLError as exc:
            raise OllamaUnavailable(
                f"Ollama is not responding at {self.base_url}: {exc.reason}"
            ) from exc
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama returned non-JSON") from exc
        if not isinstance(parsed, dict):
            raise OllamaError("Ollama returned an unexpected response")
        return parsed


def _ns_to_seconds(value: Any) -> float:
    try:
        number = float(value or 0)
    except (TypeError, ValueError):
        return 0.0
    if number <= 0:
        return 0.0
    return number / 1_000_000_000


def _nonneg_int(value: Any) -> int:
    try:
        number = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, number)


def _opener() -> urllib.request.OpenerDirector:
    """Direct connection. The environment's HTTP proxy must not forward the code."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))
