"""Ollama-asiakas.

Kaikki kutsut menevät vain Settings.ollama_base_url -osoitteeseen.
Välityspalvelinta ei käytetä: HTTP_PROXY ei saa viedä koodia muualle.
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
    """Ollama-kutsun virhe, joka kannattaa näyttää käyttäjälle."""


class OllamaUnavailable(OllamaError):
    """Palvelu ei vastaa tai kutsu katkesi aikakatkaisuun."""


class ModelNotFound(OllamaError):
    """Pyydettyä tagia ei ole asennettu."""


class EmptyModelResponse(OllamaError):
    """Malli vastasi, mutta näkyvä teksti oli tyhjä."""


@dataclass(frozen=True)
class ChatResult:
    """Yhden kutsun teksti ja aika.

    tokens_per_second lasketaan Ollaman eval_count / eval_duration -luvuista.
    wall_seconds on se aika, jonka käyttäjä odotti, jonotus mukaan lukien.
    """

    content: str
    wall_seconds: float
    prompt_tokens: int
    output_tokens: int
    prompt_seconds: float
    eval_seconds: float
    total_seconds: float
    tokens_per_second: float


CallObserver = Callable[[str, str, ChatResult], None]


def chat_result(content: str, body: dict[str, Any], wall_seconds: float) -> ChatResult:
    """Kokoa mittaustulos Ollaman vastauksesta. Ajat ovat nanosekunteja."""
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
    return ChatResult(
        content=content,
        wall_seconds=max(0.0, wall_seconds),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        prompt_seconds=prompt_seconds,
        eval_seconds=eval_seconds,
        total_seconds=max(0.0, total_seconds),
        tokens_per_second=tokens_per_second,
    )


class ChatClient(Protocol):
    """Sekä OllamaClient että testien scripti toteuttavat tämän."""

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
    """Upotusmalleja ei käytetä chattiin eikä arviointiin."""
    lowered = name.lower()
    return any(part in lowered for part in ("embed", "embedding"))


def probe_tags(base_url: str, timeout: float = 2.0) -> int:
    """Palauta asennettujen tagien määrä. Heittää, jos palvelu ei vastaa."""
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
    """Synkroninen asiakas Ollaman natiiviin /api/chat -rajapintaan."""

    def __init__(self, base_url: str, *, timeout_seconds: float = 600) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def health(self) -> str:
        """Versiomerkkijono, tai 'ok' jos /api/version puuttuu mutta tagit näkyvät."""
        self.list_models()
        try:
            payload = self._get("/api/version", timeout=5)
        except OllamaError:
            return "ok"
        version = payload.get("version")
        return str(version) if version else "ok"

    def list_models(self) -> list[str]:
        payload = self._get("/api/tags", timeout=10)
        names: list[str] = []
        for item in payload.get("models") or []:
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                names.append(name)
        return names

    def ensure_model(self, model: str) -> None:
        installed = set(self.list_models())
        if model not in installed:
            raise ModelNotFound(
                f"mallia ei ole asennettu: {model}. Aja: ollama pull {model}"
            )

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
        """Yksi chat-vastaus. Yhteysvirhe yritetään kerran uudelleen, aikakatkaisua ei."""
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
            if "aikakatkaisu" in str(exc).lower():
                raise
            return self._chat_once(
                model,
                messages,
                temperature=temperature,
                num_predict=num_predict,
                num_ctx=num_ctx,
                think=think,
            )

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
        # num_ctx lähetetään vain jos käyttäjä on asettanut sen. Oletus 0
        # säilyttää mallitagiin leivotun kontekstin.
        if num_ctx and num_ctx > 0:
            options["num_ctx"] = num_ctx
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options,
            "think": bool(think),
        }
        # Seinäkello sisältää jonotuksen. Ollaman omat kestot eivät sitä sisällä.
        started = time.perf_counter()
        try:
            body = self._post("/api/chat", payload, timeout=self.timeout_seconds)
        except OllamaError as exc:
            # Vanha Ollama ei tunne think-kenttää. Yritetään ilman sitä.
            if "think" in str(exc).lower():
                payload.pop("think", None)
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
                f"{model} palautti tyhjän vastauksen. "
                "Jos malli käyttää ajattelua, pidä think=false tai kasvata num_predict."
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
                raise ModelNotFound(detail or "mallia ei löydy") from exc
            raise OllamaError(f"HTTP {exc.code}: {detail}") from exc
        except TimeoutError as exc:
            raise OllamaUnavailable(
                f"aikakatkaisu ({timeout:.0f} s) osoitteessa {self.base_url}"
            ) from exc
        except urllib.error.URLError as exc:
            raise OllamaUnavailable(
                f"Ollama ei vastaa osoitteessa {self.base_url}: {exc.reason}"
            ) from exc
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise OllamaError("Ollama palautti ei-JSONia") from exc
        if not isinstance(parsed, dict):
            raise OllamaError("Ollama palautti odottamattoman vastauksen")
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
    """Suora yhteys. Ympäristön HTTP-proxy ei saa välittää koodia."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))
