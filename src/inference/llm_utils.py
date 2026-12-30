from __future__ import annotations

import gc
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_N_CTX = 4096
_STOP_TOKENS = ["</s>", "[/INST]"]


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Best-effort extraction of a JSON object from LLM text output."""
    cleaned = text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost {...} block
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])

    raise ValueError(f"Could not parse JSON object from LLM output:\n{text}")


class LLMBackend(ABC):
    """Abstract interface so models and runtimes (GGUF, HF, API) are swappable."""

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        """Run a chat completion and return the assistant text."""

    @abstractmethod
    def chat_json(
        self,
        messages: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        *,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """Run a chat completion constrained to JSON output."""

    def unload(self) -> None:
        """Release model memory / GPU VRAM."""
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _guess_gpu_layers() -> int:
    """Heuristic: if llama-cpp supports GPU offload (CUDA/Metal/etc.), load all layers."""
    try:
        from llama_cpp import llama_supports_gpu_offload  # type: ignore

        if llama_supports_gpu_offload():
            print("Backend: GPU offload enabled")
            return -1
        return 0
    except Exception:
        try:
            from llama_cpp import llama_cpp_get_backend  # type: ignore

            backend = llama_cpp_get_backend()
            print("Backend:", backend)
            return -1 if backend and "cuda" in backend.lower() else 0
        except Exception:
            return 0


class LlamaCppBackend(LLMBackend):
    """GGUF backend via llama-cpp-python (supports native JSON schema enforcement)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_gpu_layers: int | None = None,
        n_ctx: int = DEFAULT_N_CTX,
        verbose: bool = False,
    ) -> None:
        from llama_cpp import Llama

        path = Path(model_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)

        if n_gpu_layers is None:
            n_gpu_layers = _guess_gpu_layers()

        print(f"Loading GGUF model {path.name} (n_gpu_layers={n_gpu_layers}, n_ctx={n_ctx})")
        self.llm = Llama(
            model_path=str(path),
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=verbose,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            repeat_penalty=1.1,
        )
        return response["choices"][0]["message"]["content"].strip()

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        *,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        response_format: Dict[str, Any] = {"type": "json_object"}
        if schema is not None:
            response_format["schema"] = schema

        response = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
        )
        content = response["choices"][0]["message"]["content"].strip()
        return _extract_json_object(content)

    def unload(self) -> None:
        if hasattr(self, "llm"):
            del self.llm
        super().unload()


class TransformersBackend(LLMBackend):
    """Hugging Face Transformers backend (works directly with safetensors, optional 4-bit)."""

    def __init__(
        self,
        model_id: str,
        *,
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading HF model {model_id} (load_in_4bit={load_in_4bit}, device_map={device_map})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        kwargs: Dict[str, Any] = {"device_map": device_map}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    def _generate(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        do_sample = temperature > 0
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated_ids = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
    ) -> str:
        return self._generate(messages, max_tokens=max_tokens, temperature=temperature)

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        schema: Optional[Dict[str, Any]] = None,
        *,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        # Instruct model to return strictly valid JSON matching the schema
        schema_note = (
            f"\nResponde ÚNICAMENTE con un objeto JSON válido que cumpla este esquema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
            if schema
            else "\nResponde ÚNICAMENTE con un objeto JSON válido."
        )
        patched_messages = [dict(m) for m in messages]
        if patched_messages and patched_messages[0]["role"] == "system":
            patched_messages[0]["content"] += schema_note
        else:
            patched_messages.insert(0, {"role": "system", "content": schema_note.strip()})

        raw = self._generate(patched_messages, max_tokens=max_tokens, temperature=temperature)
        return _extract_json_object(raw)

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        super().unload()


def create_llm_backend(
    backend_type: str,
    model: str | Path,
    **kwargs: Any,
) -> LLMBackend:
    """Factory to instantiate a swappable LLM backend ('llamacpp' or 'transformers')."""
    kind = backend_type.lower()
    if kind in ("llamacpp", "llama_cpp", "gguf"):
        return LlamaCppBackend(model, **kwargs)
    if kind in ("transformers", "hf", "huggingface"):
        return TransformersBackend(str(model), **kwargs)
    raise ValueError(f"Unsupported LLM backend: {backend_type!r}. Use 'llamacpp' or 'transformers'.")


# ---------------------------------------------------------------------------
# Legacy helpers kept for backward compatibility with existing demos/modules
# ---------------------------------------------------------------------------

def load_model(
    path: str | Path,
    n_gpu_layers: int | None = None,
    *,
    n_ctx: int = DEFAULT_N_CTX,
    verbose: bool = False,
):
    """Load a GGUF checkpoint and return the raw *llama-cpp-python* Llama object."""
    backend = LlamaCppBackend(path, n_gpu_layers=n_gpu_layers, n_ctx=n_ctx, verbose=verbose)
    return backend.llm


def generate_response(llm: Any, prompt: str, max_tokens: int = 256) -> str:
    """Generate a response from a raw Llama object with consistent parameters."""
    response = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=0.2,
        top_p=0.7,
        top_k=40,
        repeat_penalty=1.1,
        stop=_STOP_TOKENS,
    )
    return response["choices"][0]["text"].strip()