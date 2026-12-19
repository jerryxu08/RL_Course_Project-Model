"""Optional Hugging Face causal-LM policy wrapper for the cloud GPU.

Important: ``Qwen2.5-Math-1.5B-Instruct`` is a chat model. A raw protocol
prompt must be wrapped in the tokenizer's chat template; otherwise the model
is in text-continuation mode and tends to write a complete solution instead of
the requested tagged block. The wrapper applies the chat template by default.

``ProtocolRunner`` also passes an expected-tag prefix (e.g. ``<thinking>``)
via the ``prefix`` argument. Appending that prefix after the chat template's
assistant header strongly nudges the model to start the requested block. The
prefix is returned as part of the string, so the parser sees a complete block.

The 7B baseline / 4-bit setup is intentionally left out of this small wrapper;
use vLLM or a BitsAndBytesConfig for that once the 1.5B pilot works.
"""
from __future__ import annotations

DEFAULT_SYSTEM_PROMPT = (
    "You are a careful math assistant. Follow the user's requested output "
    "format exactly. Reply with only the requested content; do not repeat the "
    "prompt, do not use markdown fences unless explicitly asked, and do not "
    "write anything outside the requested format."
)


def build_chat_messages(
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build the system+user messages used by the chat template."""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]


def render_chat_prompt(
    tokenizer,
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Render a protocol prompt through the tokenizer's chat template."""
    messages = build_chat_messages(prompt, system_prompt)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def classify_finish_reason(
    generated_tokens: int,
    max_new_tokens: int,
    ended_with_eos: bool,
) -> tuple[str, bool]:
    """Derive a finish reason and whether generation reached the token cap.

    ``transformers.generate`` does not expose an API-style finish_reason.
    We derive it from the generated token count and the last token:
    ``stop`` = ended on EOS, ``length`` = reached max_new_tokens without EOS,
    ``other`` = stopped early without EOS. Returns (finish_reason, hit_cap).
    """
    if ended_with_eos:
        return "stop", False
    if generated_tokens >= max_new_tokens:
        return "length", True
    return "other", False


class HFCausalLMPolicy:
    def __init__(
        self,
        model_name_or_path: str,
        *,
        dtype: str = "bfloat16",
        lora_path: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        max_new_tokens: int = 256,
        use_chat_template: bool = True,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.use_chat_template = bool(use_chat_template)
        self.system_prompt = system_prompt
        if self.use_chat_template and getattr(self.tokenizer, "chat_template", None) is None:
            raise ValueError(
                "Tokenizer has no chat_template. Use use_chat_template=False only "
                "if you really want raw continuation, or set tokenizer.chat_template."
            )

        torch_dtype = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            device_map="auto",
        )
        if lora_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()

        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        # Populated after each generate() call; ProtocolRunner uses these for
        # exact input/output token accounting when available.
        self.last_input_tokens: int | None = None
        self.last_output_tokens: int | None = None
        self.last_finish_reason: str | None = None
        self.last_hit_max_tokens: bool | None = None
        self.last_max_new_tokens: int | None = None
        self.last_choice_scores: list[float] = []
        self.last_choice_token_counts: list[int] = []
        self.last_choice_token_ids: list[list[int]] = []
        self.last_choice_tokens: list[list[str]] = []

    def _eos_token_ids(self) -> set[int]:
        """Collect EOS ids from the tokenizer and generation config."""
        ids: set[int] = set()
        for source in (self.tokenizer, getattr(self.model, "generation_config", None)):
            value = getattr(source, "eos_token_id", None)
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                ids.update(int(item) for item in value if item is not None)
            else:
                ids.add(int(value))
        return ids

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        seed: int | None = None,
        prefix: str | None = None,
    ) -> str:
        import torch

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        prompt_text = prompt
        if self.use_chat_template:
            prompt_text = render_chat_prompt(self.tokenizer, prompt, self.system_prompt)
        if prefix:
            # Append after "<|im_start|>assistant\n"; the model continues from
            # the expected opening tag.
            prompt_text = prompt_text + prefix

        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=not self.use_chat_template,
        )
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        self.last_input_tokens = int(inputs["input_ids"].shape[1])
        requested_max_tokens = int(max_tokens or self.max_new_tokens)
        self.last_max_new_tokens = requested_max_tokens

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=requested_max_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        generated_count = int(new_tokens.shape[0])
        self.last_output_tokens = generated_count
        ended_with_eos = bool(
            new_tokens.numel()
            and int(new_tokens[-1].item()) in self._eos_token_ids()
        )
        self.last_finish_reason, self.last_hit_max_tokens = classify_finish_reason(
            generated_count,
            requested_max_tokens,
            ended_with_eos,
        )
        generated = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return (prefix or "") + generated

    def choose(
        self,
        prompt: str,
        choices: list[str],
        seed: int | None = None,
    ) -> int:
        """Choose the continuation with the highest mean log-probability.

        The confirmation stage uses this instead of free-form generation: the
        model only has to assign likelihood to ``ACCEPT`` / ``OBJECTION``, so
        there is no exact-format string to parse. Returns the index of the best
        choice in ``choices``.
        """
        import torch

        if not choices:
            raise ValueError("choices must be non-empty")

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        prompt_text = prompt
        if self.use_chat_template:
            prompt_text = render_chat_prompt(self.tokenizer, prompt, self.system_prompt)

        prompt_ids = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=not self.use_chat_template,
        ).input_ids.to(self.model.device)
        prompt_len = int(prompt_ids.shape[1])

        scores: list[float] = []
        lengths: list[int] = []
        token_ids: list[list[int]] = []
        tokens: list[list[str]] = []
        with torch.no_grad():
            for choice in choices:
                choice_ids = self.tokenizer(
                    choice,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).input_ids.to(self.model.device)
                choice_len = int(choice_ids.shape[1])
                ids_for_choice = [int(item) for item in choice_ids[0].tolist()]
                lengths.append(choice_len)
                token_ids.append(ids_for_choice)
                tokens.append(self.tokenizer.convert_ids_to_tokens(ids_for_choice))
                input_ids = torch.cat([prompt_ids, choice_ids], dim=1)
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                ).logits
                choice_logits = logits[
                    0, prompt_len - 1 : prompt_len - 1 + choice_len
                ].float()
                log_probs = torch.log_softmax(choice_logits, dim=-1)
                targets = choice_ids[0]
                positions = torch.arange(choice_len, device=log_probs.device)
                scores.append(float(log_probs[positions, targets].mean().item()))

        best = int(max(range(len(scores)), key=lambda index: scores[index]))
        self.last_input_tokens = prompt_len
        self.last_output_tokens = lengths[best]
        self.last_choice_scores = scores
        self.last_choice_token_counts = lengths
        self.last_choice_token_ids = token_ids
        self.last_choice_tokens = tokens
        return best
