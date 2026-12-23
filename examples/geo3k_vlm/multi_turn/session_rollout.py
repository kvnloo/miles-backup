"""Multi-turn geo3k VLM rollout driven through the TITO session server.

Replaces the bespoke ``/generate`` loop in ``rollout.py`` for the token-space path
(``--multimodal-token-space-processing`` + ``--use-session-server``). The session server owns
chat-template rendering, incremental TITO prefix reuse, ``mm_token_expansion_start_len``,
``return_prompt_token_ids``, incremental routing replay (R3), and ``--max-seq-len`` truncation;
this module only bridges the geo3k interaction environment (``env_geo3k``) onto OpenAI
``/v1/chat/completions``.

Contract:
  --custom-generate-function-path examples.geo3k_vlm.multi_turn.session_rollout.generate
  --custom-agent-function-path    examples.geo3k_vlm.multi_turn.session_rollout.run_agent
  --use-session-server v2
  --tito-model qwen35
  --multimodal-token-space-processing
  --sglang-enable-token-space-processor
  (omit --apply-chat-template so Dataset hands raw message dicts to the session server)
"""

from __future__ import annotations

import json
import logging
import time
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import httpx
from examples.geo3k_vlm.multi_turn.base_env import DEFAULT_ENV_MODULE, build_env, load_env_module

from miles.rollout.agentic.agent_function import AGENT_FUNCTION_MODES
from miles.rollout.agentic.session import openai_session_url
from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_hub import agentic_tool_call
from miles.utils.args.schema import A, Arg, BaseConfig

logger = logging.getLogger(__name__)

# Transient metadata keys passed from generate() to run_agent() and stripped from returned samples.
_GEO3K_GROUND_TRUTH_KEY = "_geo3k_ground_truth"
_GEO3K_MAX_TURNS_KEY = "_geo3k_max_turns"
_GEO3K_ENV_PATH_KEY = "_geo3k_env_path"
_TRANSIENT_METADATA_KEYS = (_GEO3K_GROUND_TRUTH_KEY, _GEO3K_MAX_TURNS_KEY, _GEO3K_ENV_PATH_KEY)

# HuggingFace chat-template media part type -> (HF source field, OpenAI part type, OpenAI object field).
_HF_TO_OPENAI_MEDIA_PART = {
    "image": ("image", "image_url", "image_url"),
    "video": ("video", "video_url", "video_url"),
    "audio": ("audio", "audio_url", "audio_url"),
}

_DEFAULT_CHAT_TIMEOUT_S = 300.0


class Geo3kSessionConfig(BaseConfig):
    max_turns: A[int, Arg()]
    rollout_interaction_env_path: A[str, Arg()] = DEFAULT_ENV_MODULE
    custom_agent_function_mode: A[
        str,
        Arg(
            choices=AGENT_FUNCTION_MODES,
            help="Where each agent call runs: subproc, a child process of its own so one episode's "
            "blocking step or crash cannot stall the others; or inline, on the rollout's event loop.",
        ),
    ] = "subproc"


def _normalize_media_part(part: Any) -> Any:
    """Convert HuggingFace-style media parts (``{"type": "image", "image": ...}``) to OpenAI parts.

    ``miles.utils.data._build_messages`` and ``BaseInteractionEnv.format_observation`` emit HF-style
    content parts, whereas SGLang's ``ChatCompletionRequest`` validates OpenAI ``*_url`` parts.
    """
    if not isinstance(part, dict):
        return part
    mapping = _HF_TO_OPENAI_MEDIA_PART.get(part.get("type"))
    if mapping is None:
        return part
    hf_field, openai_type, openai_field = mapping
    source = part.get(hf_field)
    if source is None:
        return part
    url_obj = dict(source) if isinstance(source, dict) and "url" in source else {"url": source}
    out: dict[str, Any] = {"type": openai_type, openai_field: url_obj}
    if part.get("detail") is not None:
        out["detail"] = part["detail"]
    return out


def _to_openai_message(message: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *message* with HF-style media content parts normalized for OpenAI chat."""
    content = message.get("content")
    if not isinstance(content, list):
        return dict(message)
    return {**message, "content": [_normalize_media_part(part) for part in content]}


def _to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_to_openai_message(message) for message in messages]


def _extract_env_response_text(assistant_msg: dict[str, Any]) -> str:
    """Extract response text for ``env.step()``.

    Preserves inline ``<tool_call>...</tool_call>`` content as returned when no tool-call parser
    intercepted it, and falls back to synthesizing ``<tool_call>`` tags if the engine parsed calls
    into structured ``assistant_msg["tool_calls"]``.
    """
    content = assistant_msg.get("content") or ""
    tool_calls = assistant_msg.get("tool_calls") or []
    if not tool_calls or "<tool_call>" in content:
        return content

    synthesized = []
    for call in tool_calls:
        fn = call.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                arguments = json.loads(raw_args)
            except json.JSONDecodeError:
                arguments = raw_args
        else:
            arguments = raw_args
        synthesized.append(f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call>")
    if not synthesized:
        return content
    return f"{content}\n" + "\n".join(synthesized) if content else "\n".join(synthesized)


def _is_max_seq_len_refusal(resp: httpx.Response) -> bool:
    """Whether a 400 reply is the session server refusing a turn that exceeds ``--max-seq-len``."""
    if resp.status_code != 400:
        return False
    body = resp.text.lower()
    return "max_seq_len" in body or "no room for a reply" in body or "exceeds" in body


async def run_agent(
    base_url: str,
    prompt: list[dict[str, Any]],
    request_kwargs: dict[str, Any],
    metadata: dict[str, Any],
    api_key: str | None = None,
    **_: Any,
) -> dict[str, Any]:
    """Multi-turn geo3k interaction loop against a Miles TITO session server."""
    if not isinstance(prompt, list):
        raise ValueError(
            "geo3k session_rollout requires message-list prompts (omit --apply-chat-template so the "
            f"session server renders the chat template); got {type(prompt).__name__}."
        )

    max_turns = metadata.get(_GEO3K_MAX_TURNS_KEY)
    if max_turns is None or max_turns < 1:
        raise ValueError(f"max_turns must be a positive integer (pass --max-turns); got {max_turns!r}.")

    env_module = load_env_module(metadata.get(_GEO3K_ENV_PATH_KEY))
    env = build_env(
        env_module,
        SimpleNamespace(label=metadata.get(_GEO3K_GROUND_TRUTH_KEY)),
        SimpleNamespace(max_turns=max_turns),
    )

    messages = _to_openai_messages(prompt)
    chat_url = f"{openai_session_url(base_url)}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    base_payload = {k: v for k, v in request_kwargs.items() if k not in ("messages", "stream")}
    base_payload.setdefault("model", "default")
    base_payload["stream"] = False

    turns_completed = 0
    tool_calls_executed = 0
    last_tool_score: float | None = None
    last_finish_reason: str | None = None
    total_tool_time = 0.0

    try:
        env.reset()
        async with httpx.AsyncClient(timeout=_DEFAULT_CHAT_TIMEOUT_S) as client:
            for turn_idx in range(max_turns):
                payload = {**base_payload, "messages": messages}
                resp = await client.post(chat_url, json=payload, headers=headers)
                if turns_completed > 0 and _is_max_seq_len_refusal(resp):
                    logger.info(
                        "Turn %d refused by session max_seq_len guard; ending episode with %d completed turn(s)",
                        turn_idx + 1,
                        turns_completed,
                    )
                    last_finish_reason = "length"
                    break
                resp.raise_for_status()

                choice = resp.json()["choices"][0]
                assistant_msg = choice["message"]
                finish_reason = choice.get("finish_reason")
                last_finish_reason = finish_reason
                turns_completed += 1

                # Append verbatim so the session server's TITO prefix check sees the exact assistant turn.
                messages.append(assistant_msg)

                if finish_reason in ("length", "abort"):
                    break

                response_text = _extract_env_response_text(assistant_msg)
                t0 = time.monotonic()
                observation, done, step_info = env.step(response_text)
                total_tool_time += time.monotonic() - t0

                if step_info.get("tool_executed"):
                    tool_calls_executed += 1
                    if "score" in step_info:
                        last_tool_score = step_info["score"]

                # Never append a trailing observation that no model turn will follow.
                if done or turn_idx + 1 >= max_turns:
                    break

                messages.append(_to_openai_message(env.format_observation(observation)))
    finally:
        try:
            env.close()
        except Exception:
            pass

    return {
        "turns_completed": turns_completed,
        "tool_calls_executed": tool_calls_executed,
        "last_tool_score": last_tool_score,
        "last_finish_reason": last_finish_reason,
        "agent_metrics": {"total_tool_time": total_tool_time},
    }


async def generate(input: GenerateFnInput) -> GenerateFnOutput:
    """Wrap ``agentic_tool_call.generate`` with geo3k ground truth and turn configuration."""
    if input.args.apply_chat_template:
        raise ValueError(
            "geo3k session_rollout does not allow --apply-chat-template: the session server applies the "
            "chat template from message dicts."
        )
    if input.args.max_turns is None or input.args.max_turns < 1:
        raise ValueError(f"--max-turns must be a positive integer; got {input.args.max_turns!r}.")

    # Shallow-copy Sample with an owned metadata dict so input.sample is never mutated in place.
    sample = copy(input.sample)
    sample.metadata = {
        **(input.sample.metadata or {}),
        _GEO3K_GROUND_TRUTH_KEY: input.sample.label,
        _GEO3K_MAX_TURNS_KEY: input.args.max_turns,
        _GEO3K_ENV_PATH_KEY: input.args.rollout_interaction_env_path,
    }

    output = await agentic_tool_call.generate(replace(input, sample=sample))

    returned = output.samples if isinstance(output.samples, list) else [output.samples]
    for item in returned:
        for key in _TRANSIENT_METADATA_KEYS:
            item.metadata.pop(key, None)
    return output


generate.config_class = Geo3kSessionConfig
generate.reads_sample_agent_fields = True
