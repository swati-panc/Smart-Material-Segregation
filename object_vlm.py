from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


MODEL_NAME = "HuggingFaceTB/SmolVLM-500M-Instruct"


def load_model():
    print("=" * 60)
    print("GENERAL OBJECT VISION MODEL")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print("Loading model...")

    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
    )

    model.to(device)
    model.eval()

    print("Model loaded successfully.")

    return processor, model, device


def identify_object(
    image_path: str,
    processor,
    model,
    device: str,
):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": (
                        "Look carefully at this image and identify "
                        "the main physical object or item. "
                        "Give the most specific common name you can. "
                        "Do not guess a waste category yet. "
                        "Answer with only the object name."
                    ),
                },
            ],
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=prompt,
        images=[image],
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        if hasattr(value, "to")
        else value
        for key, value in inputs.items()
    }

    start = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=30,
            do_sample=False,
        )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    generated_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    # Remove prompt text if the processor returns it.
    if prompt in generated_text:
        generated_text = generated_text.replace(
            prompt,
            "",
        )

    object_name = generated_text.strip()

    return {
        "object": object_name,
        "inference_time_ms": round(
            elapsed_ms,
            2,
        ),
        "model": MODEL_NAME,
        "device": device,
    }


def main():
    if len(sys.argv) != 2:
        print(
            "Usage:\n"
            "python object_vlm.py <image_path>"
        )
        sys.exit(1)

    image_path = sys.argv[1]

    processor, model, device = load_model()

    result = identify_object(
        image_path,
        processor,
        model,
        device,
    )

    print()
    print("=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Object: {result['object']}")
    print(
        f"Inference: "
        f"{result['inference_time_ms']} ms"
    )
    print(f"Device: {result['device']}")
    print("=" * 60)


if __name__ == "__main__":
    main()