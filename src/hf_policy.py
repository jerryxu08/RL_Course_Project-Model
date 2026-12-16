"""Optional Hugging Face causal-LM policy wrapper for the cloud GPU.

This module is not imported by the mock/CPU tests. It requires torch,
transformers, and (optionally) peft + accelerate. Test it on the cloud GPU
before wiring it into a large run.

Example:
    from src.hf_policy import HFCausalLMPolicy
    policy = HFCausalLMPolicy("Qwen/Qwen2.5-Math-1.5B-Instruct")
    print(policy.generate("Hello", max_tokens=32))

The 7B baseline / 4-bit setup is intentionally left out of this small wrapper;
use vLLM or a BitsAndBytesConfig for that once the 1.5B pilot works.
"""
from __future__ import annotations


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
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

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

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> str:
        import torch

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens or self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
