import json
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from time import perf_counter


@dataclass(frozen=True)
class GenerationConfig:
    model_name: str
    model_revision: str
    prompt_path: Path
    top_k: int
    max_new_tokens: int
    max_input_tokens: int
    do_sample: bool


def load_generation_config(path: Path) -> GenerationConfig:
    path = path.resolve()
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict) or set(values) != set(GenerationConfig.__dataclass_fields__):
        raise ValueError("Invalid RAG configuration keys.")
    for key in ("top_k", "max_new_tokens", "max_input_tokens"):
        if type(values[key]) is not int or values[key] <= 0:
            raise ValueError(f"{key} must be a positive integer.")
    if values["do_sample"] is not False:
        raise ValueError("RAG comparisons use deterministic greedy decoding: do_sample must be false.")
    for key in ("model_name", "model_revision", "prompt_path"):
        if not isinstance(values[key], str) or not values[key].strip():
            raise ValueError(f"{key} must be a non-empty string.")
    values["prompt_path"] = (path.parent / values["prompt_path"]).resolve()
    return GenerationConfig(**values)


def load_prompt(path: Path) -> str:
    template = path.read_text(encoding="utf-8")
    fields = [field for _, field, _, _ in Formatter().parse(template) if field is not None]
    if set(fields) != {"context", "question"}:
        raise ValueError("Prompt must contain only the context and question placeholders.")
    return template


class LocalGenerator:
    def __init__(self, config: GenerationConfig, cache_dir: Path, seed: int, cpu_threads: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.prompt_template = load_prompt(config.prompt_path)
        torch.manual_seed(seed)
        torch.set_num_threads(cpu_threads)
        torch.use_deterministic_algorithms(True)
        start = perf_counter()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.model_name, revision=config.model_revision,
                cache_dir=str(cache_dir), trust_remote_code=False,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name, revision=config.model_revision,
                cache_dir=str(cache_dir), trust_remote_code=False,
                use_safetensors=True, dtype=torch.float32,
            ).to("cpu").eval()
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError("Could not load local generation model. Run prepare_rag_resources.py and check the cache/revision.") from error
        self.load_seconds = perf_counter() - start
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

    def generate(self, question: str, context: str) -> dict:
        import torch

        if not question.strip() or not context.strip():
            raise ValueError("Generation requires a non-empty question and retrieved context.")
        prompt = self.prompt_template.format(question=question, context=context)
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False, truncation=False)
        input_tokens = inputs["input_ids"].shape[1]
        if input_tokens > self.config.max_input_tokens:
            raise ValueError(f"Prompt has {input_tokens} tokens, exceeding max_input_tokens. Reduce the common Top-K or chunk size.")
        if input_tokens + self.config.max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("Input and output exceed the generation model context window.")
        start = perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.config.max_new_tokens,
                do_sample=False, num_beams=1, use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, input_tokens:]
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        seconds = perf_counter() - start
        if not answer:
            raise RuntimeError("Generation returned an empty answer.")
        return {
            "generated_answer": answer, "generation_seconds": seconds,
            "prompt_tokens": input_tokens, "output_tokens": len(generated),
            "output_truncated": len(generated) >= self.config.max_new_tokens,
        }
