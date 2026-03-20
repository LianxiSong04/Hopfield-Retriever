from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hopfield_rag.index import RagIndex


def build_prompt(question: str, context_blocks: list[str]) -> str:
    joined = "\n\n".join(
        f"Context {i + 1}:\n{block}" for i, block in enumerate(context_blocks)
    )
    return (
        "You are a helpful assistant grounded in retrieved context. "
        "Answer using only the context below. "
        "If the context is insufficient, say what is missing.\n\n"
        f"Question: {question}\n\n"
        f"{joined}\n\n"
        "Answer:"
    )


def load_model_and_tokenizer(model_name: str, trust_remote_code: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
        )
        model_type = "seq2seq"
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
        )
        model_type = "causal"

    return model, tokenizer, model_type


def generate_answer(
    model,
    tokenizer,
    model_type: str,
    prompt: str,
    device: torch.device,
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    do_sample = temperature > 0.0
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if do_sample:
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p

    with torch.no_grad():
        output = model.generate(**encoded, **generate_kwargs)

    if model_type == "causal":
        prompt_len = encoded["input_ids"].shape[-1]
        answer_ids = output[0][prompt_len:]
    else:
        answer_ids = output[0]

    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask questions with Hopfield retrieval + local Hugging Face model"
    )
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--index-path", default=".rag/index.pkl", help="Path to index file")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--model",
        default="google/flan-t5-small",
        help="Hugging Face model id (local-cache or downloadable)",
    )
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Execution device. 'auto' prefers CUDA when available.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow loading model-defined custom code from Hugging Face repos",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    index = RagIndex.load(args.index_path)
    retrieved = index.retrieve(args.question, top_k=args.top_k)
    context_blocks = [
        f"[{chunk.doc_id}] score={result.score:.4f}\n{chunk.text}"
        for chunk, result in retrieved
    ]

    prompt = build_prompt(args.question, context_blocks)

    if args.device == "auto":
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        selected_device = args.device

    if selected_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment")

    device = torch.device(selected_device)
    if device.type == "cuda":
        device_label = torch.cuda.get_device_name(0)
    else:
        device_label = "CPU"

    print(f"Using device: {device} ({device_label})")

    model, tokenizer, model_type = load_model_and_tokenizer(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    model.to(device)
    model.eval()

    answer = generate_answer(
        model=model,
        tokenizer=tokenizer,
        model_type=model_type,
        prompt=prompt,
        device=device,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    print("\n=== Answer (Local HF LLM) ===")
    print(answer)

    print("\n=== Retrieved Context ===")
    for i, block in enumerate(context_blocks, start=1):
        print(f"\n[{i}]\n{block}")


if __name__ == "__main__":
    main()
