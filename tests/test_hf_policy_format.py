"""CPU tests for the chat-template helper and forced tag prefix.

These tests do not load torch/transformers or any model weights. They verify:
- HFCausalLMPolicy's prompt helper puts the protocol prompt in a system+user
  chat message and calls tokenizer.apply_chat_template;
- ProtocolRunner passes the expected opening tag (e.g. "<thinking>") to the
  policy;
- when a policy reports exact token counts (as HFCausalLMPolicy does), Usage
  uses them.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.environment import ProtocolRunner  # noqa: E402
from src.hf_policy import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    build_chat_messages,
    classify_finish_reason,
    render_chat_prompt,
)
from src.mock_policy import MockPolicy  # noqa: E402


class FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, str]], bool, bool]] = []

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True
    ):
        self.calls.append((messages, tokenize, add_generation_prompt))
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"


class RecordingPolicy(MockPolicy):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.prefixes: list[str | None] = []

    def generate(self, prompt, max_tokens=None, seed=None, prefix=None):
        self.prefixes.append(prefix)
        return super().generate(
            prompt, max_tokens=max_tokens, seed=seed, prefix=prefix
        )


class TokenReportingPolicy(RecordingPolicy):
    def generate(self, prompt, max_tokens=None, seed=None, prefix=None):
        text = super().generate(prompt, max_tokens=max_tokens, seed=seed, prefix=prefix)
        self.last_input_tokens = 11
        self.last_output_tokens = 3
        return text


class FinishReportingPolicy(TokenReportingPolicy):
    def generate(self, prompt, max_tokens=None, seed=None, prefix=None):
        text = super().generate(prompt, max_tokens=max_tokens, seed=seed, prefix=prefix)
        self.last_finish_reason = "length"
        self.last_hit_max_tokens = True
        self.last_max_new_tokens = max_tokens
        return text


def test_classify_finish_reason():
    assert classify_finish_reason(10, 100, True) == ("stop", False)
    assert classify_finish_reason(100, 100, False) == ("length", True)
    assert classify_finish_reason(50, 100, False) == ("other", False)


def test_runner_logs_finish_reason_and_cap_hit():
    policy = FinishReportingPolicy()
    runner = ProtocolRunner(policy, cfg=load_config())
    result = runner.run_episode("What is 6 * 7?")
    assert result.raw_log
    first = result.raw_log[0]
    assert first["method"] == "generate"
    assert first["finish_reason"] == "length"
    assert first["hit_max_tokens"] is True
    assert first["max_tokens"] == 512
    assert first["input_tokens"] == 11
    assert first["output_tokens"] == 3


def test_build_chat_messages():
    messages = build_chat_messages("hello")
    assert messages[0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": "hello"}


def test_render_chat_prompt_uses_template():
    tokenizer = FakeTokenizer()
    rendered = render_chat_prompt(tokenizer, "hello")
    assert tokenizer.calls
    messages, tokenize, add_generation_prompt = tokenizer.calls[0]
    assert tokenize is False
    assert add_generation_prompt is True
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "hello"}
    assert "user:hello" in rendered
    assert rendered.endswith("assistant:")


def test_runner_passes_expected_prefixes():
    policy = RecordingPolicy()
    cfg = load_config()
    cfg["protocol"]["output_format"] = "tag"
    runner = ProtocolRunner(policy, cfg=cfg)
    result = runner.run_episode("What is 6 * 7?")
    assert result.parsed_ok
    assert policy.prefixes[:5] == [
        "<thinking>",
        "<thinking>",
        "<message>",
        "<message>",
        "<plan>",
    ]
    assert policy.prefixes[-2:] == ["<answer>", "<answer>"]
    assert "<confirm>" in policy.prefixes


def test_runner_can_disable_prefix():
    policy = RecordingPolicy()
    cfg = load_config()
    cfg["protocol"]["output_format"] = "tag"
    cfg["protocol"]["force_tag_prefix"] = False
    runner = ProtocolRunner(policy, cfg=cfg)
    result = runner.run_episode("What is 6 * 7?")
    assert result.parsed_ok
    assert all(prefix is None for prefix in policy.prefixes)


def test_runner_uses_policy_reported_tokens():
    policy = TokenReportingPolicy()
    runner = ProtocolRunner(policy, cfg=load_config())
    result = runner.run_episode("What is 6 * 7?")
    assert result.parsed_ok
    calls = len(policy.prefixes)
    assert result.usage.input_tokens == 11 * calls
    assert result.usage.output_tokens == 3 * calls


TESTS = [
    test_build_chat_messages,
    test_render_chat_prompt_uses_template,
    test_classify_finish_reason,
    test_runner_passes_expected_prefixes,
    test_runner_can_disable_prefix,
    test_runner_uses_policy_reported_tokens,
    test_runner_logs_finish_reason_and_cap_hit,
]


def main() -> None:
    for test in TESTS:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    main()
