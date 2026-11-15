from __future__ import annotations

import argparse
from pathlib import Path

from llama_cpp import Llama


MODEL_PATH = Path("D:/Ollama_Models/Qwen3.8Q8.gguf")


def create_model() -> Llama:
    """Load the local Qwen GGUF model."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    return Llama(
        model_path=str(MODEL_PATH),
        n_ctx=4096,
        n_gpu_layers=-1,
        verbose=False,
    )


def generate_response(llm: Llama, prompt: str) -> str:
    """Generate a response for one user prompt."""
    response = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0.7,
    )
    return response["choices"][0]["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the local Qwen GGUF model.")
    parser.add_argument("prompt", nargs="*", help="Prompt to send to the model.")
    args = parser.parse_args()

    prompt = " ".join(args.prompt).strip()
    if not prompt:
        prompt = input("You: ").strip()
    if not prompt:
        parser.error("A prompt is required.")

    print(f"Loading {MODEL_PATH.name}...")
    llm = create_model()
    print(f"Model: {generate_response(llm, prompt)}")


if __name__ == "__main__":
    main()