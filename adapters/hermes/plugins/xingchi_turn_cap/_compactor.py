"""Version-sensitive native compaction adapter; dispatch protection lives separately."""
from __future__ import annotations

import copy
import inspect
import logging
import time
from contextvars import ContextVar
from types import SimpleNamespace
from typing import Any

from agent.agent_init import _compression_threshold
from agent.context_compressor import (
    _SUMMARY_ROUTE_PIN,
    ContextCompressor,
    pin_summary_route,
)
from agent.conversation_compression import (
    _COMPRESSOR_ATTEMPT_GENERATION,
    _restore_compressor_attempt_state,
    _snapshot_compressor_attempt_state,
)
from agent.conversation_compression_scaffolding import has_scaffolding_flag
from agent.model_metadata import estimate_messages_tokens_rough
from session_rules.turns import STEER_DISPLAY_KIND

from replay_budget import advance_cut, after_compaction, ground_summary, is_over_budget

from . import BUDGET, in_delegated_child, protected_route, reply_count

_COMMITTED_SUMMARY_FIELDS = ("_previous_summary", "_summary_has_user_turn", "compression_count")
_NOTICE_DISPLAY_KINDS = frozenset({"async_delegation_complete", "process_complete"})
# Scope deferral to this summary call, not model switches, manual retries or other workers.
_DEFER_SUMMARY_COOLDOWN_CLEAR: ContextVar[Any] = ContextVar("xingchi_defer_summary_cooldown_clear", default=None)
_SUMMARY_RETRY_DELAY_SECONDS = 2.0
logger = logging.getLogger(__name__)


def _check_host_contract():
    """Reject incompatible compaction seams before registering an engine."""
    contracts = (
        (ContextCompressor.update_model, (None, "", 1, "", "", "", "", None), {}),
        (ContextCompressor.bind_session_state, (None, None, ""), {"persistence": None}),
        (ContextCompressor.compress, (None, [], None, None, False, "", False), {}),
        (ContextCompressor.should_compress_info, (None, None), {}),
        (ContextCompressor.should_defer_preflight_to_real_usage, (None, 1), {}),
        (ContextCompressor._automatic_compression_blocked, (None,), {"ignore_cooldown": False}),
        (ContextCompressor._feasibility_skip, (None, {}, [], 0, 0), {}),
        (ContextCompressor._finalize_compressed, (None, [], [], 0, False, 0), {}),
        (ContextCompressor._sanitize_tool_pairs, (None, []), {}),
        (ContextCompressor._clear_compression_failure_cooldown, (None,), {}),
        (ContextCompressor._record_summary_success, (None, ""), {}),
        (ContextCompressor._record_structural_no_op, (None, "", 0), {}),
        (ContextCompressor._apply_summary_route, (None, {}, None), {}),
        (ContextCompressor._call_summary_llm, (None, [], 0.0, frozenset()), {}),
        (pin_summary_route, ({},), {}),
        (ContextCompressor._on_summary_failure, (None, Exception(), [], None, ""), {}),
        (ContextCompressor._generate_summary, (None, [], None, "", False), {}),
        (ContextCompressor._build_static_fallback_summary, (None, [], None), {}),
        (ContextCompressor._transcript_has_real_user_turn, ([],), {}),
        (ContextCompressor._derive_auto_focus_topic, ([],), {}),
        (ContextCompressor._ground_historical_task_snapshot, ("", []), {}),
        (ContextCompressor._find_tail_cut_by_tokens, (None, [], 0, None), {"allow_split_turn": True}),
        (ContextCompressor._is_real_user_turn, ({},), {}),
        (ContextCompressor._is_context_summary_message, ({},), {}),
        (ContextCompressor._strip_summary_prefix, ("",), {}),
        (has_scaffolding_flag, ({},), {}),
        (ContextCompressor.on_session_reset, (None,), {}),
        (ContextCompressor.get_status, (None,), {}),
        (_snapshot_compressor_attempt_state, (None,), {}),
        (_restore_compressor_attempt_state, (None, {}), {
            "attempt_generation": None, "durable_cooldown_authoritative": False,
        }),
        (estimate_messages_tokens_rough, ([],), {}),
        (_compression_threshold, (None, {}), {}),
    )
    for target, args, kwargs in contracts:
        try:
            inspect.signature(target).bind(*args, **kwargs)
        except TypeError as exc:
            raise TypeError(f"Incompatible compaction method: {target.__qualname__}") from exc
    if not callable(_COMPRESSOR_ATTEMPT_GENERATION.get):
        raise TypeError("Compaction generation reader is unavailable")
    if not callable(_SUMMARY_ROUTE_PIN.get):
        raise TypeError("Summary route pin reader is unavailable")


_check_host_contract()


def register_compactor(ctx, registry):
    ctx.register_context_engine(TurnCapEngine(registry=registry, policy=BUDGET))


class TurnCapEngine(ContextCompressor):
    """Per-agent history policy; no lifetime counter or shared parent/child quota."""

    def __init__(self, config: dict[str, Any] | None = None, registry=None, *, policy=None):
        self._settings = copy.deepcopy(config)
        if config is None:
            from hermes_cli.config import load_config_readonly
            config = load_config_readonly()
        from hermes_cli.config import get_compatible_custom_providers

        cfg = config.get("compression", {})
        self._compression_settings = copy.deepcopy(cfg)
        self._route_config = copy.deepcopy(config)
        self._host_threshold_bound = False
        model_cfg = config.get("model", {})
        self._native_abort_on_summary_failure = bool(cfg.get("abort_on_summary_failure", False))
        self._registry = registry
        self._wire_replies = 0
        if policy is not None and not hasattr(policy, "trigger"):
            raise TypeError("policy must expose a trigger")
        self._policy = policy or BUDGET
        self._route_is_protected = False
        super().__init__(
            model="", threshold_percent=cfg.get("threshold", 0.5),
            protect_first_n=cfg.get("protect_first_n", 3),
            protect_last_n=cfg.get("protect_last_n", 20),
            summary_target_ratio=cfg.get("target_ratio", 0.2),
            threshold_tokens_cap=cfg.get("threshold_tokens"),
            model_thresholds=cfg.get("model_thresholds"),
            proactive_prune_tokens=cfg.get("proactive_prune_tokens", 0),
            proactive_prune_min_result_chars=cfg.get("proactive_prune_min_result_chars", 8000),
            proactive_prune_min_reclaim_tokens=cfg.get("proactive_prune_min_reclaim_tokens", 4096),
            min_tail_user_messages=cfg.get("min_tail_user_messages", 1),
            tail_mode=cfg.get("tail_mode", "lean"),
            abort_on_summary_failure=self._native_abort_on_summary_failure,
            max_tokens=model_cfg.get("max_tokens") if isinstance(model_cfg, dict) else None,
            custom_providers=get_compatible_custom_providers(config),
        )
        missing = set(_COMMITTED_SUMMARY_FIELDS).difference(_snapshot_compressor_attempt_state(self))
        if missing:
            raise TypeError("Missing compaction snapshot fields: " + ", ".join(sorted(missing)))

    @property
    def name(self) -> str:
        return "xingchi-turn-cap"

    def clone_for_agent(self):
        return type(self)(config=self._settings, registry=self._registry, policy=self._policy)

    @staticmethod
    def _summary_rows(messages):
        """Project verified notice kinds/flags to system evidence in a new summary list.

        Hidden and unknown kinds stay native; steer keeps its wrapper and content.
        Only changed rows are shallow-copied; this view never mutates input rows.
        """
        result = []
        for row in messages:
            if isinstance(row, dict) and row.get("role") == "user":
                kind = row.get("display_kind")
                if has_scaffolding_flag(row) or kind in _NOTICE_DISPLAY_KINDS:
                    row = {**row, "role": "system"}
                elif kind == STEER_DISPLAY_KIND:
                    # Native focus skips display kinds; preserve the known human steer wrapper.
                    row = {**row}
                    row.pop("display_kind", None)
            result.append(row)
        return result

    @classmethod
    def _transcript_has_real_user_turn(cls, messages):
        return super()._transcript_has_real_user_turn(cls._summary_rows(messages))

    @classmethod
    def _derive_auto_focus_topic(cls, messages):
        return super()._derive_auto_focus_topic(cls._summary_rows(messages))

    def _generate_summary(self, turns_to_summarize, focus_topic=None,
                          memory_context="", bypass_cooldown=False):
        return super()._generate_summary(
            self._summary_rows(turns_to_summarize), focus_topic, memory_context, bypass_cooldown,
        )

    def _build_static_fallback_summary(self, turns_to_summarize, reason=None):
        return super()._build_static_fallback_summary(self._summary_rows(turns_to_summarize), reason)

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        pinned_route = copy.deepcopy(_SUMMARY_ROUTE_PIN.get())
        try:
            return super()._call_summary_llm(messages, prompt_started_at, data_use)
        except TimeoutError as exc:
            error = str(exc).lower()
            # Native call_llm already retries fast blips and first-token timeouts.
            # Only a protected main-session stream stall gets one extra attempt here.
            # Each worker has at most one such retry; a host fallback may rerun the
            # whole worker on another route, while the outer ceiling owns the budget.
            if not self._guard_active():
                raise
            if "stream stalled: no new output for" not in error or "no-progress timeout" in error:
                raise
            logger.warning(
                "Summary stream stalled; retrying once on the same auxiliary route in %.0fs: %s",
                _SUMMARY_RETRY_DELAY_SECONDS, exc,
            )
            time.sleep(_SUMMARY_RETRY_DELAY_SECONDS)
            retry_started_at = time.monotonic()
            if pinned_route is not None:
                with pin_summary_route(pinned_route):
                    return super()._call_summary_llm(messages, retry_started_at, data_use)
            return super()._call_summary_llm(messages, retry_started_at, data_use)

    def update_model(self, model, context_length, base_url="", api_key="", provider="",
                     api_mode="", max_tokens=None):
        if not self._host_threshold_bound:
            # Native construction resolves this once; later model switches retain that baseline.
            runtime = SimpleNamespace(model=model, provider=provider)
            self._config_threshold_percent = _compression_threshold(runtime, self._compression_settings)[0]
            self._host_threshold_bound = True
        super().update_model(model, context_length, base_url, api_key, provider, api_mode, max_tokens)
        # Bind identity to this resolved route once, not mutable config on each dispatch.
        self._route_is_protected = protected_route(model, provider, base_url, self._route_config)
        self.abort_on_summary_failure = (
            self._guard_active() or self._native_abort_on_summary_failure
        )

    def bind_session_state(self, session_db=None, session_id="", *, persistence=None):
        super().bind_session_state(session_db, session_id, persistence=persistence)
        if self._registry is not None:
            self._registry.bind(self)
        self._publish_status()

    def _publish_status(self):
        if self._registry is not None:
            self._registry.publish(self)

    def _matches_runtime(self, model, provider, base_url):
        return (model, provider, base_url) == (self.model, self.provider, self.base_url)

    def _protected(self) -> bool:
        # An unresolved identity still reaches the dispatch guard, so compaction must keep trying.
        return self._route_is_protected is not False

    def _guard_active(self) -> bool:
        """The route policy governs the main session only; a delegated child keeps native compaction."""
        return self._protected() and not in_delegated_child()

    def _due(self) -> bool:
        return self._guard_active() and is_over_budget(self._wire_replies, self._policy)

    @staticmethod
    def _is_human_row(row) -> bool:
        """A surviving human instruction, priced by the host's own row rules."""

        return bool(ContextCompressor._is_real_user_turn(row))

    def select_context(self, request_messages, **kwargs):
        # The host calls this before each per-request preflight, including tool iterations.
        self._wire_replies = reply_count(request_messages)
        self._publish_status()
        return request_messages

    def should_compress_preflight(self, messages) -> bool:
        self._wire_replies = reply_count(messages)
        return self._due()

    def should_compress_info(self, prompt_tokens=None):
        # Price count pressure at the token trigger so native backoff diagnostics still apply.
        return super().should_compress_info(self.threshold_tokens if self._due() else prompt_tokens)

    def should_defer_preflight_to_real_usage(self, rough_tokens):
        return False if self._due() else super().should_defer_preflight_to_real_usage(rough_tokens)

    def _ground_historical_task_snapshot(self, summary, messages):
        summary = super()._ground_historical_task_snapshot(summary, messages)
        has_user_turn = getattr(self, "_summary_has_user_turn", None)
        if has_user_turn is None:
            has_user_turn = self._transcript_has_real_user_turn(messages)
        return ground_summary(
            summary,
            has_human=has_user_turn,
            policy=self._policy,
            strip_prefix=self._strip_summary_prefix,
        )

    def _find_tail_cut_by_tokens(self, messages, head_end, token_budget=None, *, allow_split_turn=True):
        cut_idx = super()._find_tail_cut_by_tokens(
            messages, head_end, token_budget, allow_split_turn=allow_split_turn,
        )
        if not self._due():
            return cut_idx
        # A token cut can retain more than TRIGGER tiny replies. replay-budget owns the
        # walk through whole tool groups, the anchors it must not cross, and the report
        # that the tail cannot fit at all.
        return advance_cut(
            messages,
            cut_idx,
            policy=self._policy,
            head_end=head_end,
            is_human=self._is_human_row,
            is_summary=self._is_context_summary_message,
        ).index

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False,
                 memory_context="", bypass_cooldown=False):
        self._wire_replies = reply_count(messages)
        if not self._due():
            result = super().compress(messages, current_tokens, focus_topic, force,
                                      memory_context, bypass_cooldown)
            self._wire_replies = reply_count(result)
            self._publish_status()
            return result
        if not force and self._automatic_compression_blocked(ignore_cooldown=bypass_cooldown):
            self._last_compress_aborted = True
            self._last_compression_made_progress = False
            self._publish_status()
            return messages
        # A long list of tiny replies fits the native token tail. Bound that tail for this
        # pass; the native planner still aligns tool groups and preserves the active ask.
        previous = self.tail_token_budget
        snapshot = _snapshot_compressor_attempt_state(self)
        generation = _COMPRESSOR_ATTEMPT_GENERATION.get()
        self.tail_token_budget = min(previous, estimate_messages_tokens_rough(messages[-10:]))
        try:
            result = super().compress(copy.deepcopy(messages), current_tokens, focus_topic, force,
                                      memory_context, bypass_cooldown)
            verdict, reason = after_compaction(
                result, self._policy, summary_error=self._last_summary_error,
            )
            if verdict == "rollback":
                error = reason
                # Keep native failure/cooldown diagnostics when no candidate was produced.
                rollback = {name: snapshot[name] for name in _COMMITTED_SUMMARY_FIELDS
                            } if self._last_compress_aborted else snapshot
                if not self._last_compress_aborted:
                    self._record_structural_no_op("history reply limit", len(messages))
                _restore_compressor_attempt_state(
                    self, rollback, durable_cooldown_authoritative=False,
                    attempt_generation=generation,
                )
                self._last_compress_aborted = True
                self._last_compression_made_progress = False
                self._last_summary_error = error
                result = messages
            self._wire_replies = reply_count(result)
            self._publish_status()
            return result
        finally:
            self.tail_token_budget = previous

    def _feasibility_skip(self, *args, **kwargs):
        # Token savings do not measure replayed replies; count pressure needs a real summary.
        return False if self._due() else super()._feasibility_skip(*args, **kwargs)

    def _record_summary_success(self, summary):
        if not self._due():
            return super()._record_summary_success(summary)
        token = _DEFER_SUMMARY_COOLDOWN_CLEAR.set(self)
        try:
            return super()._record_summary_success(summary)
        finally:
            _DEFER_SUMMARY_COOLDOWN_CLEAR.reset(token)

    def _clear_compression_failure_cooldown(self):
        # A healthy summary can still leave too many replies. Defer this destructive
        # write until the candidate passes our count check; never recreate an old row.
        if _DEFER_SUMMARY_COOLDOWN_CLEAR.get() is not self:
            return super()._clear_compression_failure_cooldown()

    def _finalize_compressed(self, compressed, messages, n_messages, spare_pending_images, pruned_count=0):
        # Price the same orphan-cleaned candidate native finalization would commit.
        # Do this before finalization advances counters or resets prepared/pruning state.
        if self._guard_active():
            compressed = self._sanitize_tool_pairs(compressed)
            if is_over_budget(reply_count(compressed), self._policy):
                return messages
        result = super()._finalize_compressed(compressed, messages, n_messages, spare_pending_images, pruned_count)
        if self._due() and not is_over_budget(reply_count(result), self._policy):
            super()._clear_compression_failure_cooldown()
        return result

    def on_turn_complete(self, messages, usage=None, **kwargs):
        self._wire_replies = reply_count(messages)
        self._publish_status()

    def on_session_reset(self):
        super().on_session_reset()
        self._wire_replies = 0
        self._publish_status()

    def _on_summary_failure(self, e, turns_to_summarize, focus_topic, memory_context):
        if not self._guard_active():
            return super()._on_summary_failure(e, turns_to_summarize, focus_topic, memory_context)
        # Retain native error classification/cooldown, but disable its one-shot main retry.
        previous = getattr(self, "_summary_model_fallen_back", False)
        self._summary_model_fallen_back = True
        try:
            return super()._on_summary_failure(e, turns_to_summarize, focus_topic, memory_context)
        finally:
            self._summary_model_fallen_back = previous

    def get_status(self):
        return {**super().get_status(), "xingchi_history_replies": self._wire_replies,
                "xingchi_trigger": self._policy.trigger, "xingchi_active": self._guard_active()}