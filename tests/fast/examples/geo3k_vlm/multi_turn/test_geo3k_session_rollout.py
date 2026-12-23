"""Contract tests for the geo3k multi-turn TITO session rollout.

Covers:
  - HF -> OpenAI media part normalization (image/video/audio -> *_url, passthrough, non-mutation)
  - ``generate()`` wrapper contract (config_class, reads_sample_agent_fields, --apply-chat-template
    guard, transient metadata injection and cleanup for both v1 Sample and v2 list[Sample])
  - ``run_agent()`` multi-turn loop against a stub ``/v1/chat/completions`` endpoint (image_url
    payloads, auth header, verbatim assistant replay for TITO, calc_score tool loop, structured
    tool_calls fallback, finish_reason stop, post-turn-1 max_seq_len 400 handling, image-bearing
    observations, and env.close() guarantee).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from examples.geo3k_vlm.multi_turn import session_rollout
from examples.geo3k_vlm.multi_turn.base_env import BaseInteractionEnv

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.utils.types import Sample


def test_normalize_media_parts_converts_hf_parts_without_mutating_input() -> None:
    original = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "/shared/a.png"},
                {"type": "image", "image": {"url": "data:image/png;base64,AAAA"}, "detail": "high"},
                {"type": "video", "video": "/shared/v.mp4"},
                {"type": "audio", "audio": "/shared/s.wav"},
                {"type": "image_url", "image_url": {"url": "/shared/already_openai.png"}},
                {"type": "text", "text": "Solve for x."},
            ],
        },
        {"role": "assistant", "content": "plain string"},
    ]

    normalized = session_rollout._to_openai_messages(original)

    assert normalized == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "/shared/a.png"}},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}, "detail": "high"},
                {"type": "video_url", "video_url": {"url": "/shared/v.mp4"}},
                {"type": "audio_url", "audio_url": {"url": "/shared/s.wav"}},
                {"type": "image_url", "image_url": {"url": "/shared/already_openai.png"}},
                {"type": "text", "text": "Solve for x."},
            ],
        },
        {"role": "assistant", "content": "plain string"},
    ]
    # Original HF-style message remains untouched.
    assert original[0]["content"][0] == {"type": "image", "image": "/shared/a.png"}


def test_extract_env_response_text_supports_inline_and_structured_tool_calls() -> None:
    inline_msg = {
        "role": "assistant",
        "content": 'Let me check. <tool_call>{"name": "calc_score", "arguments": {"answer": "42"}}</tool_call>',
    }
    assert session_rollout._extract_env_response_text(inline_msg) == inline_msg["content"]

    parsed_msg = {
        "role": "assistant",
        "content": "Checking answer.",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "calc_score", "arguments": '{"answer": "42"}'},
            }
        ],
    }
    extracted = session_rollout._extract_env_response_text(parsed_msg)
    assert extracted.startswith("Checking answer.\n<tool_call>")
    payload = json.loads(extracted.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0])
    assert payload == {"name": "calc_score", "arguments": {"answer": "42"}}


def test_generate_declares_typed_config_and_agent_fields_flag() -> None:
    assert session_rollout.generate.config_class is session_rollout.Geo3kSessionConfig
    assert session_rollout.generate.reads_sample_agent_fields is True
    fields = set(session_rollout.Geo3kSessionConfig.model_fields)
    assert {"max_turns", "rollout_interaction_env_path", "custom_agent_function_mode"} <= fields


@pytest.mark.parametrize("v2_list_return", [False, True])
async def test_generate_injects_and_strips_transient_metadata(
    monkeypatch: pytest.MonkeyPatch, v2_list_return: bool
) -> None:
    sample = Sample(
        prompt=[{"role": "user", "content": [{"type": "image", "image": "/shared/q.png"}]}],
        label="42",
        metadata={"source": "geo3k"},
    )
    args = SimpleNamespace(
        apply_chat_template=False,
        max_turns=3,
        rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
    )
    seen: dict[str, object] = {}

    async def fake_agentic_generate(fn_input: GenerateFnInput) -> GenerateFnOutput:
        seen["metadata"] = dict(fn_input.sample.metadata)
        out_sample = Sample(prompt=fn_input.sample.prompt, label="42", metadata=dict(fn_input.sample.metadata))
        return GenerateFnOutput(samples=[out_sample] if v2_list_return else out_sample)

    monkeypatch.setattr(session_rollout.agentic_tool_call, "generate", fake_agentic_generate)

    output = await session_rollout.generate(
        GenerateFnInput(state=SimpleNamespace(args=args), sample=sample, sampling_params={}, evaluation=False)
    )

    assert seen["metadata"][session_rollout._GEO3K_GROUND_TRUTH_KEY] == "42"
    assert seen["metadata"][session_rollout._GEO3K_MAX_TURNS_KEY] == 3
    assert seen["metadata"][session_rollout._GEO3K_ENV_PATH_KEY] == "examples.geo3k_vlm.multi_turn.env_geo3k"
    # Input sample was never mutated.
    assert sample.metadata == {"source": "geo3k"}
    returned = output.samples if isinstance(output.samples, list) else [output.samples]
    for item in returned:
        assert item.metadata == {"source": "geo3k"}


async def test_generate_rejects_apply_chat_template() -> None:
    args = SimpleNamespace(
        apply_chat_template=True,
        max_turns=3,
        rollout_interaction_env_path="examples.geo3k_vlm.multi_turn.env_geo3k",
    )
    with pytest.raises(ValueError, match="--apply-chat-template"):
        await session_rollout.generate(
            GenerateFnInput(
                state=SimpleNamespace(args=args),
                sample=Sample(prompt="rendered"),
                sampling_params={},
                evaluation=False,
            )
        )


def _mock_async_client(responses: list[tuple[int, dict | str]], recorded_calls: list[dict]):
    """Build an httpx.AsyncClient context-manager stub that records outgoing chat requests."""
    iterator = iter(responses)

    class _StubClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, *, json: dict, headers: dict | None = None) -> httpx.Response:
            recorded_calls.append({"url": url, "json": json_copy(json), "headers": headers})
            status_code, body = next(iterator)
            req = httpx.Request("POST", url)
            if isinstance(body, str):
                return httpx.Response(status_code, text=body, request=req)
            return httpx.Response(status_code, json=body, request=req)

    return _StubClient


def json_copy(obj):
    return json.loads(json.dumps(obj))


async def test_run_agent_multi_turn_geo3k_loop_with_tool_feedback(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[dict] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": 'Try 10. <tool_call>{"name": "calc_score", "arguments": {"answer": "10"}}</tool_call>',
                            "reasoning_content": "initial guess",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": 'Check 42. <tool_call>{"name": "calc_score", "arguments": {"answer": "42"}}</tool_call>',
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": r"Final answer: \boxed{42}"},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
    ]
    monkeypatch.setattr(session_rollout.httpx, "AsyncClient", _mock_async_client(responses, recorded))

    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "/shared/geo_001.png"},
                {"type": "text", "text": "Find angle x."},
            ],
        }
    ]
    result = await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/abc",
        prompt=prompt,
        request_kwargs={"temperature": 1.0, "max_tokens": 512},
        metadata={
            session_rollout._GEO3K_GROUND_TRUTH_KEY: "42",
            session_rollout._GEO3K_MAX_TURNS_KEY: 3,
            session_rollout._GEO3K_ENV_PATH_KEY: "examples.geo3k_vlm.multi_turn.env_geo3k",
        },
        api_key="secret-token",
    )

    assert len(recorded) == 3
    assert recorded[0]["url"] == "http://127.0.0.1:30000/sessions/abc/v1/chat/completions"
    assert recorded[0]["headers"] == {"Authorization": "Bearer secret-token"}
    assert recorded[0]["json"]["stream"] is False
    assert recorded[0]["json"]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "/shared/geo_001.png"}},
                {"type": "text", "text": "Find angle x."},
            ],
        }
    ]
    # Assistant message with reasoning_content was preserved verbatim for TITO prefix match.
    assert recorded[1]["json"]["messages"][1]["reasoning_content"] == "initial guess"
    assert "calc_score result: 0.0" in recorded[1]["json"]["messages"][2]["content"][0]["text"]
    assert "calc_score result: 1.0" in recorded[2]["json"]["messages"][4]["content"][0]["text"]

    assert result["turns_completed"] == 3
    assert result["tool_calls_executed"] == 2
    assert result["last_tool_score"] == 1.0
    assert result["last_finish_reason"] == "stop"
    assert result["agent_metrics"]["total_tool_time"] >= 0.0


async def test_run_agent_stops_on_length_and_closes_env(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[dict] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "truncated output"},
                        "finish_reason": "length",
                    }
                ]
            },
        )
    ]
    monkeypatch.setattr(session_rollout.httpx, "AsyncClient", _mock_async_client(responses, recorded))

    env = SimpleNamespace(reset=Mock(), step=Mock(), close=Mock())
    monkeypatch.setattr(
        session_rollout, "load_env_module", Mock(return_value=SimpleNamespace(build_env=lambda **_: env))
    )

    result = await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/abc",
        prompt=[{"role": "user", "content": "hi"}],
        request_kwargs={},
        metadata={session_rollout._GEO3K_MAX_TURNS_KEY: 3},
    )

    assert len(recorded) == 1
    assert result["turns_completed"] == 1
    assert result["last_finish_reason"] == "length"
    env.step.assert_not_called()
    env.close.assert_called_once()


async def test_run_agent_handles_image_observation_and_post_turn1_max_seq_len_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ImageObsEnv(BaseInteractionEnv):
        def __init__(self):
            self.closed = False

        def reset(self):
            return {}, {}

        def step(self, response_text: str):
            return (
                {"obs_str": "Zoomed crop.", "multi_modal_data": {"image": ["/shared/crop.png"]}},
                False,
                {"tool_executed": True},
            )

        def close(self):
            self.closed = True

    env = _ImageObsEnv()
    recorded: list[dict] = []
    responses = [
        (
            200,
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "zoom in"},
                        "finish_reason": "stop",
                    }
                ]
            },
        ),
        (400, "prompt length 9000 exceeds max_seq_len 8192 (no room for a reply)"),
    ]
    monkeypatch.setattr(session_rollout.httpx, "AsyncClient", _mock_async_client(responses, recorded))
    monkeypatch.setattr(
        session_rollout, "load_env_module", Mock(return_value=SimpleNamespace(build_env=lambda **_: env))
    )

    result = await session_rollout.run_agent(
        base_url="http://127.0.0.1:30000/sessions/abc",
        prompt=[{"role": "user", "content": [{"type": "image", "image": "/shared/orig.png"}]}],
        request_kwargs={},
        metadata={session_rollout._GEO3K_MAX_TURNS_KEY: 3},
    )

    assert len(recorded) == 2
    # Turn 2 carried the observation's cropped image as OpenAI image_url.
    obs_msg = recorded[1]["json"]["messages"][2]
    assert obs_msg == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "/shared/crop.png"}},
            {"type": "text", "text": "Zoomed crop."},
        ],
    }
    assert result["turns_completed"] == 1
    assert result["last_finish_reason"] == "length"
    assert env.closed is True


async def test_run_agent_rejects_string_prompt() -> None:
    with pytest.raises(ValueError, match="--apply-chat-template"):
        await session_rollout.run_agent(
            base_url="http://127.0.0.1:30000/sessions/abc",
            prompt="already rendered",  # type: ignore[arg-type]
            request_kwargs={},
            metadata={session_rollout._GEO3K_MAX_TURNS_KEY: 3},
        )
