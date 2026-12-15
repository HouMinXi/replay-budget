"""Xingchi dispatch guard, independent of Hermes native compaction internals."""
from __future__ import annotations

import importlib
import logging
import threading
import time
import weakref
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

TRIGGER = 95


def _fallback_reply_count(messages: list[dict[str, Any]]) -> int:
    """Price replayed replies without the policy library.

    The guard must survive a missing package, so this duplicates the one rule it
    cannot delegate. ``test_policy_library_parity`` pins it against the library.
    """

    total = 0
    for row in messages:
        if not isinstance(row, Mapping):
            continue
        if row.get("role") == "assistant":
            calls = row.get("tool_calls")
            total += max(1, len(calls)) if isinstance(calls, list) else 1
        elif row.get("type") == "function_call":
            total += 1
    return total


def _fallback_over_budget(replies: int, budget: Any = None) -> bool:
    return replies >= TRIGGER


LIBRARY_IMPORT_ERROR = ""
try:
    from replay_budget import Policy, is_over_budget, reply_count
except ModuleNotFoundError:  # nothing installed under that name
    POLICY_LIBRARY_AVAILABLE = False
    LIBRARY_IMPORT_ERROR = "PolicyLibraryUnavailable"
    reply_count = _fallback_reply_count
    is_over_budget = _fallback_over_budget
except ImportError:  # installed, but the names this plugin needs are gone
    POLICY_LIBRARY_AVAILABLE = False
    LIBRARY_IMPORT_ERROR = "PolicyContractDrift: ImportError"
    reply_count = _fallback_reply_count
    is_over_budget = _fallback_over_budget
else:
    POLICY_LIBRARY_AVAILABLE = True


def _build_budget():
    """Return the policy and, when it cannot be built, the reason.

    Two independent failures look alike from here: the package is missing, or the
    host text the policy needs has moved. They need different repairs, so they get
    different names. Compaction is off in both, and the dispatch stop is unaffected.
    """

    if not POLICY_LIBRARY_AVAILABLE:
        return SimpleNamespace(trigger=TRIGGER), LIBRARY_IMPORT_ERROR
    try:
        from agent.context_compressor import _NO_USER_TASK_SENTINEL, HISTORICAL_TASK_HEADING
        from session_rules.turns import _LEGACY_ACTIVE_TASK_HEADING

        # The host parses its own heading back out of a summary, so it owns those
        # strings; the policy takes them rather than keeping a copy.
        budget = Policy(
            trigger=TRIGGER,
            headings=(HISTORICAL_TASK_HEADING, _LEGACY_ACTIVE_TASK_HEADING),
            no_user_task_sentinel=_NO_USER_TASK_SENTINEL,
        )
    except Exception as exc:  # noqa: BLE001 -- host drift or a library contract change
        return SimpleNamespace(trigger=TRIGGER), f"PolicyContractDrift: {type(exc).__name__}"
    return budget, None


BUDGET, POLICY_UNAVAILABLE_REASON = _build_budget()
POLICY_READY = POLICY_UNAVAILABLE_REASON is None
if not POLICY_LIBRARY_AVAILABLE:
    logger.warning(
        "Turn-cap policy library unavailable; the dispatch stop stays active on the "
        "built-in counting rule and compaction is disabled until it is installed.",
    )
elif not POLICY_READY:
    logger.warning(
        "Turn-cap compaction stays off (%s): the host strings or the library contract "
        "the policy needs have changed. The dispatch stop is unaffected.",
        POLICY_UNAVAILABLE_REASON,
    )

_ROUTE_UNSET = object()
_LOCAL_STOP_ID = "local-history-limit"
_PERSISTED_REPLY_NOTICE = (
    "Hermes saves this local notice as an assistant message, so each blocked retry adds one replayed "
    "reply without an upstream call."
)


def in_delegated_child() -> bool:
    """True inside a delegate_task child. The 95-reply rule and its dispatch stop are
    main-session policy, not a quota that sub-agents inherit."""
    try:
        from agent.delegation_context import is_delegated_child_context
    except Exception:  # noqa: BLE001 -- failed import grants no child exemption
        return False
    return bool(is_delegated_child_context())


def protected_route(model: str, provider: str, base_url="", config=None) -> bool | None:
    """Match the approved entry; None means the custom identity could not be resolved."""
    if model not in {"openai-api-pool", "Gemini-4", "offical-claude", "opus-omniroute", "onmi-gemini3.6"}:
        return False
    if provider == "custom:my-omni":
        return True
    if provider != "custom":
        return False
    if not base_url:
        return None
    try:
        from hermes_cli.config import load_config_readonly
        from hermes_cli.runtime_provider_custom import routed_custom_identity

        settings = load_config_readonly() if config is None else config
        identity = routed_custom_identity(base_url, model, config=settings)
        return identity == "custom:my-omni" if identity else None
    except Exception as exc:  # noqa: BLE001 -- unresolved identities must reach the local stop
        logger.warning("Turn-cap route lookup unavailable (%s); no route inferred.", type(exc).__name__)
        return None


class StatusRegistry:
    """Weak references only: session histories, credentials and expired agents are never retained."""

    def __init__(self, emit=None):
        self._engines = weakref.WeakValueDictionary()
        self._lock = threading.Lock()
        self._emit = emit
        self._compatibility_error = None
        self._compatibility_site = None
        self._compactor_available = False
        self._status_rpc_error = None

    def bind(self, engine):
        session_id = getattr(engine, "_session_id", "")
        if session_id:
            with self._lock:
                self._engines[session_id] = engine

    def guard_execution(self, request, next_call, *, model="", provider="", base_url="", api_mode="", **kwargs):
        session_id = kwargs.get("session_id", "")
        with self._lock:
            engine = self._engines.get(session_id)
        if engine is None or not engine._matches_runtime(model, provider, base_url):
            return guard_execution(request, next_call, model=model, provider=provider,
                                   base_url=base_url, api_mode=api_mode, **kwargs)
        return guard_execution(request, next_call, model=model, provider=provider,
                               base_url=base_url, api_mode=api_mode,
                               _route_is_protected=engine._route_is_protected, **kwargs)

    def status(self, params=None, *, session_id=None):
        with self._lock:
            engine = self._engines.get(session_id)
        status = {
            **(engine.get_status() if engine is not None else {}),
            "available": engine is not None and not self._compatibility_error,
            "session_bound": engine is not None,
            "compactor_available": self._compactor_available,
        }
        if self._status_rpc_error:
            status["status_rpc_error"] = self._status_rpc_error
        if self._compatibility_error:
            status.update({
                # Preserve the original compatibility-error status shape for existing consumers.
                "dispatch_guard_available": True,
                "compatibility_error": self._compatibility_error,
                "compatibility_site": self._compatibility_site,
            })
        return status

    def publish(self, engine):
        session_id = getattr(engine, "_session_id", "")
        with self._lock:
            if self._engines.get(session_id) is not engine:
                return
        if self._emit is not None and session_id:
            try:
                self._emit(session_id, "status", engine.get_status())
            except Exception:
                logger.debug("Turn-cap status delivery failed", exc_info=True)


def _local_stop(model, api_mode, text, response_id):
    """Use each native transport's response and zero-usage fields."""
    if api_mode == "anthropic_messages":
        return SimpleNamespace(
            id=response_id, model=model, type="message", role="assistant",
            stop_reason="end_turn", stop_sequence=None,
            usage=SimpleNamespace(input_tokens=0, output_tokens=0),
            content=[SimpleNamespace(type="text", text=text)],
        )
    if api_mode == "codex_responses":
        return SimpleNamespace(
            id=response_id, model=model, status="completed",
            usage=SimpleNamespace(input_tokens=0, output_tokens=0, total_tokens=0),
            output=[SimpleNamespace(type="message", role="assistant", status="completed",
                                    content=[SimpleNamespace(type="output_text", text=text)])],
        )
    return SimpleNamespace(
        id=response_id, model=model, created=int(time.time()),
        usage=SimpleNamespace(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        choices=[SimpleNamespace(index=0, finish_reason="stop", message=SimpleNamespace(
            role="assistant", content=text, tool_calls=None))],
    )


def guard_execution(request, next_call, *, model="", provider="", base_url="", api_mode="",
                   _route_is_protected=_ROUTE_UNSET, **kwargs):
    """Return a visible local stop, not an exception (execution middleware fails open)."""
    if in_delegated_child():
        return next_call(request)
    rows = request.get("messages", request.get("input", [])) if isinstance(request, dict) else None
    route = (
        protected_route(model, provider, base_url)
        if _route_is_protected is _ROUTE_UNSET else _route_is_protected
    )
    if route is not None and not route:  # Preserve legacy falsey unprotected callers.
        return next_call(request)
    malformed = not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
    if malformed:
        text = (
            "Xingchi malformed history: the target request does not contain a list of message objects. "
            "No upstream request was sent. History is preserved; inspect the request builder before retrying."
        )
        return _local_stop(model, api_mode, text, _LOCAL_STOP_ID)
    if not is_over_budget(reply_count(rows), BUDGET):
        return next_call(request)
    if route is None:
        text = (
            "Xingchi protected model has an unresolved custom route identity. "
            "No upstream request was sent. History is preserved; retry after the configured route and a "
            f"compatible compactor are available. {_PERSISTED_REPLY_NOTICE}"
        )
        return _local_stop(model, api_mode, text, _LOCAL_STOP_ID)
    text = (
        "Xingchi history limit: automatic compression did not reduce the outgoing history below "
        f"{BUDGET.trigger} replies. No upstream request was sent. History is preserved; retry /compress after "
        f"the configured summariser and a compatible compactor are available. {_PERSISTED_REPLY_NOTICE}"
    )
    return _local_stop(model, api_mode, text, _LOCAL_STOP_ID)


def __getattr__(name):
    if name == "TurnCapEngine":
        return importlib.import_module("._compactor", __name__).TurnCapEngine
    raise AttributeError(name)


def register(ctx):
    # Register the independent guard before importing version-sensitive helpers.
    register_middleware = getattr(ctx, "register_middleware", None)
    if not callable(register_middleware):
        raise TypeError("Xingchi protection requires Hermes LLM execution middleware")
    registry = StatusRegistry(emit=getattr(ctx, "emit_to_session", None))
    register_middleware("llm_execution", registry.guard_execution)
    register_rpc = getattr(ctx, "register_rpc", None)
    if callable(register_rpc):
        try:
            register_rpc("status", registry.status)
        except Exception as exc:  # noqa: BLE001 -- status is optional; guard and engine remain usable
            registry._status_rpc_error = type(exc).__name__
            logger.warning("Turn-cap status RPC registration failed (%s).", type(exc).__name__)
    else:
        registry._status_rpc_error = "Unavailable"
    if not POLICY_READY:
        registry._compactor_available = False
        registry._compatibility_error = POLICY_UNAVAILABLE_REASON
        return
    try:
        # Registration belongs to the general plugin, not the standalone engine loader.
        importlib.import_module("._compactor", __name__).register_compactor(ctx, registry)
        registry._compactor_available = True
    except Exception as exc:  # noqa: BLE001 -- keep the guard after any adapter initialization failure
        registry._compatibility_error = type(exc).__name__
        site = exc.__traceback__
        while site.tb_next is not None:
            site = site.tb_next
        registry._compatibility_site = f"{site.tb_frame.f_code.co_name}:{site.tb_lineno}"
        logger.warning(
            "Xingchi adapter initialization failed (%s at %s); dispatch guard remains active. "
            "Check configuration and host compatibility before enabling compaction.",
            registry._compatibility_error, registry._compatibility_site,
        )
