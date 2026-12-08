"""Google Gemini Interactions API wrapper (`google-genai >= 3.5.0`).

Provides:
- Primary model `gemini-4-hydrogen` with automatic retry + fallback to
  `gemini-3.5-flash-lite` on `429` rate-limit or transient server/network errors.
- Guard against deprecated `gemini-2.5-*`, `gemini-2.0-*`, and `gemini-1.5-*` models.
- Unary multi-turn function-calling execution (`run_with_tools` / `arun_with_tools`).
- Async SSE streaming with live text deltas + inline tool-call execution loop
  (`astream_with_tools`).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Literal

from google import genai
from google.genai import types

from backend.app.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEPRECATED_MODEL_PREFIXES: tuple[str, ...] = (
    "gemini-2.5",
    "gemini-2.0",
    "gemini-1.5",
    "gemini-1.0",
    "gemini-pro",
)

TRANSIENT_ERROR_MARKERS: tuple[str, ...] = (
    "429",
    "resource_exhausted",
    "rate limit",
    "quota",
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "overloaded",
    "deadline_exceeded",
    "timed out",
    "timeout",
    "connection reset",
    "temporarily unavailable",
)


class GeminiClientError(RuntimeError):
    """Base error for Gemini client failures."""


class GeminiConfigError(GeminiClientError):
    """Raised when GEMINI_API_KEY is missing or an unsupported model is configured."""


class GeminiUnavailableError(GeminiClientError):
    """Raised when primary and fallback Gemini models are exhausted or unavailable."""


@dataclass
class ToolCallRecord:
    """Record of a single executed function call within an interaction loop."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    is_error: bool = False


@dataclass
class GeminiTurnResult:
    """Aggregated result of a unary or streamed interaction loop."""

    text: str
    model: str
    fallback_used: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_records: list[ToolCallRecord] = field(default_factory=list)
    interaction_id: str | None = None


@dataclass
class GeminiStreamEvent:
    """Normalized event emitted by `astream_with_tools`."""

    type: Literal["delta", "tool_call", "done"]
    text: str = ""
    tool_record: ToolCallRecord | None = None
    result: GeminiTurnResult | None = None


ToolHandler = Callable[
    [str, dict[str, Any]],
    dict[str, Any] | Awaitable[dict[str, Any]],
]


def _validate_model_name(model_name: str) -> str:
    cleaned = (model_name or "").strip()
    if not cleaned:
        raise GeminiConfigError("Gemini model name must not be empty.")
    lower = cleaned.lower()
    if any(lower.startswith(prefix) for prefix in DEPRECATED_MODEL_PREFIXES):
        raise GeminiConfigError(
            f"Deprecated Gemini model '{cleaned}' is not permitted. "
            "Use 'gemini-4-hydrogen' (primary) and 'gemini-3.5-flash-lite' (fallback)."
        )
    return cleaned


DAILY_QUOTA_MARKERS: tuple[str, ...] = (
    "requests per day",
    "per day",
    "daily limit",
    "daily quota",
)
_LONG_RETRY_HOURS_RE = re.compile(r"retry\s+in\s+\d+\s*h", re.IGNORECASE)


def _is_daily_quota_error(exc: Exception) -> bool:
    """Detect daily (RPD) quota exhaustion so we skip pointless immediate retries."""
    msg = str(exc).lower()
    if any(marker in msg for marker in DAILY_QUOTA_MARKERS):
        return True
    return bool(_LONG_RETRY_HOURS_RE.search(msg))


def _is_transient_error(exc: Exception) -> bool:
    """Detect HTTP 429, 5xx, quota, timeout, or transient transport errors."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code in (408, 429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_ERROR_MARKERS)


def _extract_usage(usage_obj: Any) -> tuple[int, int, int]:
    """Safely extract (prompt_tokens, completion_tokens, total_tokens) from Usage."""
    if usage_obj is None:
        return 0, 0, 0
    prompt_tokens = int(getattr(usage_obj, "total_input_tokens", None) or 0)
    completion_tokens = int(getattr(usage_obj, "total_output_tokens", None) or 0)
    total_tokens = int(
        getattr(usage_obj, "total_tokens", None)
        or (prompt_tokens + completion_tokens)
    )
    return prompt_tokens, completion_tokens, total_tokens


def _extract_function_calls(interaction: Any) -> list[tuple[str, str, dict[str, Any]]]:
    """Return [(call_id, name, arguments)] for all function_call steps in an Interaction."""
    calls: list[tuple[str, str, dict[str, Any]]] = []
    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        if getattr(step, "type", None) == "function_call":
            call_id = str(getattr(step, "id", "") or "")
            name = str(getattr(step, "name", "") or "")
            raw_args = getattr(step, "arguments", None)
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    args = parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    args = {}
            else:
                args = {}
            if call_id and name:
                calls.append((call_id, name, args))
    return calls


def _extract_text(interaction: Any) -> str:
    """Extract final model text from an Interaction using `output_text` with step fallback."""
    out = getattr(interaction, "output_text", None)
    if isinstance(out, str) and out:
        return out
    parts: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output":
            for item in getattr(step, "content", None) or []:
                if getattr(item, "type", None) == "text":
                    txt = getattr(item, "text", None)
                    if txt:
                        parts.append(txt)
    return "".join(parts)


async def _invoke_tool_async(
    handler: ToolHandler, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    res = handler(name, arguments)
    if inspect.isawaitable(res):
        return await res
    return res


def _invoke_tool_sync(
    handler: ToolHandler, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    res = handler(name, arguments)
    if inspect.isawaitable(res):
        raise GeminiClientError(
            "Async tool handler passed to synchronous run_with_tools(); use arun_with_tools()."
        )
    return res


class GeminiInteractionsClient:
    """High-level wrapper over `google-genai` Interactions API with fallback & streaming."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        api_key: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        max_retries_per_model: int = 3,
        base_backoff_seconds: float = 1.0,
        timeout_seconds: float = 30.0,
        primary_cooldown_seconds: float = 60.0,
        daily_quota_cooldown_seconds: float = 3600.0,
    ) -> None:
        self._settings = settings or get_settings()
        self._api_key = (
            api_key if api_key is not None else self._settings.gemini_api_key
        ).strip()
        self.primary_model = _validate_model_name(
            primary_model or self._settings.gemini_primary_model
        )
        self.fallback_model = _validate_model_name(
            fallback_model or self._settings.gemini_fallback_model
        )
        self.max_retries_per_model = max(1, max_retries_per_model)
        self.base_backoff_seconds = base_backoff_seconds
        self.timeout_seconds = timeout_seconds
        self.primary_cooldown_seconds = max(0.0, primary_cooldown_seconds)
        self.daily_quota_cooldown_seconds = max(0.0, daily_quota_cooldown_seconds)
        self._primary_cooldown_until: float = 0.0
        self._daily_cooldowns: dict[str, float] = {}
        self._client: genai.Client | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_key != "your_gemini_api_key_here")

    def _get_client(self) -> genai.Client:
        if not self.is_configured:
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in `.env`."
            )
        if self._client is None:
            # Disable slow hidden SDK-level retries (`attempts=1`) so this wrapper
            # controls bounded exponential backoff and fast failover to the fallback model.
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._client

    def _model_sequence(self) -> list[tuple[str, bool]]:
        has_distinct_fallback = bool(
            self.fallback_model and self.fallback_model != self.primary_model
        )
        if not has_distinct_fallback:
            return [(self.primary_model, False)]
        now = time.monotonic()
        primary_daily_exhausted = now < self._daily_cooldowns.get(self.primary_model, 0.0)
        fallback_daily_exhausted = now < self._daily_cooldowns.get(self.fallback_model, 0.0)
        if primary_daily_exhausted and not fallback_daily_exhausted:
            # Skip hammering a daily-exhausted primary model while fallback is healthy
            return [(self.fallback_model, True)]
        if fallback_daily_exhausted and not primary_daily_exhausted:
            return [(self.primary_model, False)]
        if now < self._primary_cooldown_until:
            return [(self.fallback_model, True), (self.primary_model, False)]
        return [(self.primary_model, False), (self.fallback_model, True)]

    def _note_primary_transient_exhausted(self) -> None:
        if self.primary_cooldown_seconds > 0:
            self._primary_cooldown_until = (
                time.monotonic() + self.primary_cooldown_seconds
            )

    def _note_daily_quota_exhausted(self, model_name: str) -> None:
        if self.daily_quota_cooldown_seconds > 0:
            until = time.monotonic() + self.daily_quota_cooldown_seconds
            self._daily_cooldowns[model_name] = until
            if model_name == self.primary_model:
                self._primary_cooldown_until = max(self._primary_cooldown_until, until)

    def _build_kwargs(
        self,
        *,
        model: str,
        input_payload: Any,
        system_instruction: str,
        tools: list[dict[str, Any]] | None,
        previous_interaction_id: str | None,
        temperature: float,
        max_output_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        # Note: tools, system_instruction, and generation_config are interaction-scoped
        # in the Interactions API and must be re-specified on every turn.
        kwargs: dict[str, Any] = {
            "model": model,
            "input": input_payload,
            "system_instruction": system_instruction,
            "generation_config": {
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            },
            "store": True,
            "stream": stream,
            "timeout": self.timeout_seconds,
        }
        if tools:
            kwargs["tools"] = tools
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        return kwargs

    # -----------------------------------------------------------------------
    # Synchronous Unary Tool-Calling Loop
    # -----------------------------------------------------------------------

    def _run_loop_sync_for_model(
        self,
        *,
        client: genai.Client,
        model: str,
        fallback_used: bool,
        user_input: str,
        system_instruction: str,
        tools: list[dict[str, Any]] | None,
        tool_handler: ToolHandler | None,
        temperature: float,
        max_output_tokens: int,
        max_tool_rounds: int,
    ) -> GeminiTurnResult:
        current_input: Any = user_input
        previous_id: str | None = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        tool_records: list[ToolCallRecord] = []

        for _round in range(max_tool_rounds + 1):
            allow_tools = tools if (tool_handler is not None and _round < max_tool_rounds) else None
            kwargs = self._build_kwargs(
                model=model,
                input_payload=current_input,
                system_instruction=system_instruction,
                tools=allow_tools,
                previous_interaction_id=previous_id,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                stream=False,
            )
            interaction = client.interactions.create(**kwargs)
            p_tok, c_tok, t_tok = _extract_usage(getattr(interaction, "usage", None))
            prompt_tokens += p_tok
            completion_tokens += c_tok
            total_tokens += t_tok
            previous_id = getattr(interaction, "id", None)

            function_calls = _extract_function_calls(interaction) if allow_tools else []
            if not function_calls or tool_handler is None or _round >= max_tool_rounds:
                return GeminiTurnResult(
                    text=_extract_text(interaction),
                    model=model,
                    fallback_used=fallback_used,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    tool_records=tool_records,
                    interaction_id=previous_id,
                )

            result_steps: list[dict[str, Any]] = []
            for call_id, name, args in function_calls:
                result_dict = _invoke_tool_sync(tool_handler, name, args)
                is_err = not bool(result_dict.get("ok", True))
                tool_records.append(
                    ToolCallRecord(
                        call_id=call_id,
                        name=name,
                        arguments=args,
                        result=result_dict,
                        is_error=is_err,
                    )
                )
                result_steps.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": json.dumps(result_dict, ensure_ascii=False),
                        "is_error": is_err,
                    }
                )
            current_input = result_steps

        raise GeminiUnavailableError("Exceeded maximum tool-call rounds without completion.")

    def run_with_tools(
        self,
        *,
        user_input: str,
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
        tool_handler: ToolHandler | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1200,
        max_tool_rounds: int = 6,
    ) -> GeminiTurnResult:
        """Execute a synchronous grounded interaction with retries and fallback."""
        client = self._get_client()
        last_error: Exception | None = None

        for model_name, is_fallback in self._model_sequence():
            for attempt in range(self.max_retries_per_model):
                try:
                    return self._run_loop_sync_for_model(
                        client=client,
                        model=model_name,
                        fallback_used=is_fallback,
                        user_input=user_input,
                        system_instruction=system_instruction,
                        tools=tools,
                        tool_handler=tool_handler,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        max_tool_rounds=max_tool_rounds,
                    )
                except GeminiClientError:
                    raise
                except Exception as exc:
                    last_error = exc
                    daily_quota = _is_daily_quota_error(exc)
                    transient = _is_transient_error(exc)
                    logger.warning(
                        "Gemini sync call failed (model=%s, attempt=%d/%d, transient=%s, daily_quota=%s): %s",
                        model_name,
                        attempt + 1,
                        self.max_retries_per_model,
                        transient,
                        daily_quota,
                        exc,
                    )
                    if daily_quota:
                        self._note_daily_quota_exhausted(model_name)
                        break
                    if transient and attempt + 1 < self.max_retries_per_model:
                        time.sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    if not is_fallback and transient:
                        self._note_primary_transient_exhausted()
                    # Move to fallback model on transient/model failure
                    break

        raise GeminiUnavailableError(
            f"Gemini API unavailable across {self.primary_model} and {self.fallback_model}: {last_error}"
        ) from last_error

    # -----------------------------------------------------------------------
    # Async Unary Tool-Calling Loop
    # -----------------------------------------------------------------------

    async def _run_loop_async_for_model(
        self,
        *,
        client: genai.Client,
        model: str,
        fallback_used: bool,
        user_input: str,
        system_instruction: str,
        tools: list[dict[str, Any]] | None,
        tool_handler: ToolHandler | None,
        temperature: float,
        max_output_tokens: int,
        max_tool_rounds: int,
    ) -> GeminiTurnResult:
        current_input: Any = user_input
        previous_id: str | None = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        tool_records: list[ToolCallRecord] = []

        for _round in range(max_tool_rounds + 1):
            allow_tools = tools if (tool_handler is not None and _round < max_tool_rounds) else None
            kwargs = self._build_kwargs(
                model=model,
                input_payload=current_input,
                system_instruction=system_instruction,
                tools=allow_tools,
                previous_interaction_id=previous_id,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                stream=False,
            )
            interaction = await client.aio.interactions.create(**kwargs)
            p_tok, c_tok, t_tok = _extract_usage(getattr(interaction, "usage", None))
            prompt_tokens += p_tok
            completion_tokens += c_tok
            total_tokens += t_tok
            previous_id = getattr(interaction, "id", None)

            function_calls = _extract_function_calls(interaction) if allow_tools else []
            if not function_calls or tool_handler is None or _round >= max_tool_rounds:
                return GeminiTurnResult(
                    text=_extract_text(interaction),
                    model=model,
                    fallback_used=fallback_used,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    tool_records=tool_records,
                    interaction_id=previous_id,
                )

            result_steps: list[dict[str, Any]] = []
            for call_id, name, args in function_calls:
                result_dict = await _invoke_tool_async(tool_handler, name, args)
                is_err = not bool(result_dict.get("ok", True))
                tool_records.append(
                    ToolCallRecord(
                        call_id=call_id,
                        name=name,
                        arguments=args,
                        result=result_dict,
                        is_error=is_err,
                    )
                )
                result_steps.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": json.dumps(result_dict, ensure_ascii=False),
                        "is_error": is_err,
                    }
                )
            current_input = result_steps

        raise GeminiUnavailableError("Exceeded maximum tool-call rounds without completion.")

    async def arun_with_tools(
        self,
        *,
        user_input: str,
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
        tool_handler: ToolHandler | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1200,
        max_tool_rounds: int = 6,
    ) -> GeminiTurnResult:
        """Execute an async unary grounded interaction with retries and fallback."""
        client = self._get_client()
        last_error: Exception | None = None

        for model_name, is_fallback in self._model_sequence():
            for attempt in range(self.max_retries_per_model):
                try:
                    return await self._run_loop_async_for_model(
                        client=client,
                        model=model_name,
                        fallback_used=is_fallback,
                        user_input=user_input,
                        system_instruction=system_instruction,
                        tools=tools,
                        tool_handler=tool_handler,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        max_tool_rounds=max_tool_rounds,
                    )
                except GeminiClientError:
                    raise
                except Exception as exc:
                    last_error = exc
                    daily_quota = _is_daily_quota_error(exc)
                    transient = _is_transient_error(exc)
                    logger.warning(
                        "Gemini async call failed (model=%s, attempt=%d/%d, transient=%s, daily_quota=%s): %s",
                        model_name,
                        attempt + 1,
                        self.max_retries_per_model,
                        transient,
                        daily_quota,
                        exc,
                    )
                    if daily_quota:
                        self._note_daily_quota_exhausted(model_name)
                        break
                    if transient and attempt + 1 < self.max_retries_per_model:
                        await asyncio.sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    if not is_fallback and transient:
                        self._note_primary_transient_exhausted()
                    break

        raise GeminiUnavailableError(
            f"Gemini API unavailable across {self.primary_model} and {self.fallback_model}: {last_error}"
        ) from last_error

    # -----------------------------------------------------------------------
    # Async SSE Streaming Tool-Calling Loop
    # -----------------------------------------------------------------------

    async def _stream_loop_for_model(
        self,
        *,
        client: genai.Client,
        model: str,
        fallback_used: bool,
        user_input: str,
        system_instruction: str,
        tools: list[dict[str, Any]] | None,
        tool_handler: ToolHandler | None,
        temperature: float,
        max_output_tokens: int,
        max_tool_rounds: int,
        emitted_flag: list[bool],
    ) -> AsyncIterator[GeminiStreamEvent]:
        current_input: Any = user_input
        previous_id: str | None = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        tool_records: list[ToolCallRecord] = []
        full_text_parts: list[str] = []

        for _round in range(max_tool_rounds + 1):
            allow_tools = tools if (tool_handler is not None and _round < max_tool_rounds) else None
            kwargs = self._build_kwargs(
                model=model,
                input_payload=current_input,
                system_instruction=system_instruction,
                tools=allow_tools,
                previous_interaction_id=previous_id,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                stream=True,
            )
            stream = await client.aio.interactions.create(**kwargs)

            pending_calls: dict[int, dict[str, Any]] = {}
            call_order: list[int] = []
            turn_interaction_id: str | None = None

            async for event in stream:
                ev_type = getattr(event, "event_type", None)

                if ev_type == "interaction.created":
                    inter = getattr(event, "interaction", None)
                    if inter is not None and getattr(inter, "id", None):
                        turn_interaction_id = str(inter.id)

                elif ev_type == "step.start":
                    step = getattr(event, "step", None)
                    idx = int(getattr(event, "index", len(call_order)))
                    if step is not None and getattr(step, "type", None) == "function_call":
                        raw_args = getattr(step, "arguments", None)
                        pending_calls[idx] = {
                            "id": str(getattr(step, "id", "") or ""),
                            "name": str(getattr(step, "name", "") or ""),
                            "arguments": raw_args if isinstance(raw_args, dict) else {},
                            "args_chunks": [],
                        }
                        call_order.append(idx)

                elif ev_type == "step.delta":
                    delta = getattr(event, "delta", None)
                    delta_type = getattr(delta, "type", None)
                    if delta_type == "text":
                        piece = getattr(delta, "text", None) or ""
                        if piece:
                            emitted_flag[0] = True
                            full_text_parts.append(piece)
                            yield GeminiStreamEvent(type="delta", text=piece)
                    elif delta_type == "arguments_delta":
                        idx = int(getattr(event, "index", -1))
                        arg_chunk = getattr(delta, "arguments", None) or ""
                        if idx in pending_calls and arg_chunk:
                            pending_calls[idx]["args_chunks"].append(arg_chunk)

                elif ev_type == "step.stop":
                    idx = int(getattr(event, "index", -1))
                    if idx in pending_calls and pending_calls[idx]["args_chunks"]:
                        joined = "".join(pending_calls[idx]["args_chunks"])
                        try:
                            parsed = json.loads(joined)
                            if isinstance(parsed, dict):
                                pending_calls[idx]["arguments"] = parsed
                        except json.JSONDecodeError:
                            pass

                elif ev_type == "interaction.completed":
                    inter = getattr(event, "interaction", None)
                    if inter is not None:
                        if getattr(inter, "id", None):
                            turn_interaction_id = str(inter.id)
                        p_tok, c_tok, t_tok = _extract_usage(
                            getattr(inter, "usage", None)
                        )
                        prompt_tokens += p_tok
                        completion_tokens += c_tok
                        total_tokens += t_tok

                elif ev_type == "error":
                    err_obj = getattr(event, "error", None)
                    raise RuntimeError(f"Gemini stream error event: {err_obj}")

            if turn_interaction_id:
                previous_id = turn_interaction_id

            if not call_order or tool_handler is None or _round >= max_tool_rounds:
                yield GeminiStreamEvent(
                    type="done",
                    result=GeminiTurnResult(
                        text="".join(full_text_parts),
                        model=model,
                        fallback_used=fallback_used,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        tool_records=tool_records,
                        interaction_id=previous_id,
                    ),
                )
                return

            result_steps: list[dict[str, Any]] = []
            for idx in call_order:
                info = pending_calls[idx]
                call_id = info["id"]
                name = info["name"]
                args = info["arguments"]
                if not call_id or not name:
                    continue
                result_dict = await _invoke_tool_async(tool_handler, name, args)
                is_err = not bool(result_dict.get("ok", True))
                record = ToolCallRecord(
                    call_id=call_id,
                    name=name,
                    arguments=args,
                    result=result_dict,
                    is_error=is_err,
                )
                tool_records.append(record)
                emitted_flag[0] = True
                yield GeminiStreamEvent(type="tool_call", tool_record=record)
                result_steps.append(
                    {
                        "type": "function_result",
                        "call_id": call_id,
                        "name": name,
                        "result": json.dumps(result_dict, ensure_ascii=False),
                        "is_error": is_err,
                    }
                )

            current_input = result_steps

        raise GeminiUnavailableError("Exceeded maximum streamed tool-call rounds.")

    async def astream_with_tools(
        self,
        *,
        user_input: str,
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
        tool_handler: ToolHandler | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 1200,
        max_tool_rounds: int = 6,
    ) -> AsyncIterator[GeminiStreamEvent]:
        """Stream interaction text deltas and tool calls with automatic pre-output fallback."""
        client = self._get_client()
        last_error: Exception | None = None

        for model_name, is_fallback in self._model_sequence():
            for attempt in range(self.max_retries_per_model):
                emitted_flag = [False]
                try:
                    async for ev in self._stream_loop_for_model(
                        client=client,
                        model=model_name,
                        fallback_used=is_fallback,
                        user_input=user_input,
                        system_instruction=system_instruction,
                        tools=tools,
                        tool_handler=tool_handler,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        max_tool_rounds=max_tool_rounds,
                        emitted_flag=emitted_flag,
                    ):
                        yield ev
                    return
                except GeminiClientError:
                    raise
                except Exception as exc:
                    last_error = exc
                    daily_quota = _is_daily_quota_error(exc)
                    transient = _is_transient_error(exc)
                    logger.warning(
                        "Gemini stream failed (model=%s, attempt=%d/%d, emitted=%s, transient=%s, daily_quota=%s): %s",
                        model_name,
                        attempt + 1,
                        self.max_retries_per_model,
                        emitted_flag[0],
                        transient,
                        daily_quota,
                        exc,
                    )
                    if emitted_flag[0]:
                        # Cannot transparently restart after streaming partial output to caller
                        raise GeminiUnavailableError(
                            f"Gemini stream interrupted mid-response ({model_name}): {exc}"
                        ) from exc
                    if daily_quota:
                        self._note_daily_quota_exhausted(model_name)
                        break
                    if transient and attempt + 1 < self.max_retries_per_model:
                        await asyncio.sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    if not is_fallback and transient:
                        self._note_primary_transient_exhausted()
                    break

        raise GeminiUnavailableError(
            f"Gemini streaming unavailable across {self.primary_model} and {self.fallback_model}: {last_error}"
        ) from last_error
