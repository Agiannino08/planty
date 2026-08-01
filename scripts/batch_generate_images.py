#!/usr/bin/env python3
"""Batch-generate images from a list of prompts using the OpenAI Images API.

Usage:
    export OPENAI_API_KEY=sk-...

    # Prompts from a file (one prompt per line, blank lines and lines
    # starting with # are ignored)
    python scripts/batch_generate_images.py --prompts-file prompts.txt

    # Prompts given directly on the command line
    python scripts/batch_generate_images.py \
        --prompt "a monstera plant in a terracotta pot, studio lighting" \
        --prompt "a hanging pothos plant on a macrame hanger"

    # Extra options
    python scripts/batch_generate_images.py --prompts-file prompts.txt \
        --model gpt-image-1 --size 1024x1024 --n 2 --output-dir out
"""

from __future__ import annotations

import argparse
import base64
import sys
import time
import urllib.request
from pathlib import Path

from openai import OpenAI


def load_prompts(prompts_file: str | None, inline_prompts: list[str]) -> list[str]:
    prompts: list[str] = []

    if prompts_file:
        path = Path(prompts_file)
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)

    prompts.extend(p.strip() for p in inline_prompts if p.strip())

    return prompts


def slugify(text: str, max_len: int = 50) -> str:
    keep = [c if c.isalnum() else "-" for c in text.lower()]
    slug = "".join(keep)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")[:max_len] or "image"


def save_image_data(data, dest: Path) -> None:
    if getattr(data, "b64_json", None):
        dest.write_bytes(base64.b64decode(data.b64_json))
    elif getattr(data, "url", None):
        with urllib.request.urlopen(data.url) as response:
            dest.write_bytes(response.read())
    else:
        raise RuntimeError("API response contained neither b64_json nor url")


def generate_images(
    client: OpenAI,
    prompts: list[str],
    output_dir: Path,
    model: str,
    size: str,
    n: int,
    retries: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, prompt in enumerate(prompts, start=1):
        print(f"[{index}/{len(prompts)}] Generating: {prompt!r}")

        for attempt in range(1, retries + 1):
            try:
                result = client.images.generate(
                    model=model,
                    prompt=prompt,
                    size=size,
                    n=n,
                )
                break
            except Exception as exc:  # noqa: BLE001 - report and retry
                if attempt == retries:
                    print(f"  Failed after {retries} attempts: {exc}", file=sys.stderr)
                    result = None
                    break
                wait = 2 ** attempt
                print(f"  Attempt {attempt} failed ({exc}); retrying in {wait}s")
                time.sleep(wait)

        if result is None:
            continue

        slug = slugify(prompt)
        for image_index, image_data in enumerate(result.data, start=1):
            suffix = f"-{image_index}" if len(result.data) > 1 else ""
            dest = output_dir / f"{index:03d}-{slug}{suffix}.png"
            save_image_data(image_data, dest)
            print(f"  Saved {dest}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts-file", help="Path to a text file with one prompt per line")
    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help="A single prompt; may be passed multiple times",
    )
    parser.add_argument("--output-dir", default="generated_images", help="Directory to save images to")
    parser.add_argument("--model", default="gpt-image-1", help="Image model to use")
    parser.add_argument("--size", default="1024x1024", help="Image size, e.g. 1024x1024")
    parser.add_argument("--n", type=int, default=1, help="Number of images to generate per prompt")
    parser.add_argument("--retries", type=int, default=3, help="Retry attempts per prompt on failure")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    prompts = load_prompts(args.prompts_file, args.prompt)
    if not prompts:
        print("No prompts provided. Use --prompts-file and/or --prompt.", file=sys.stderr)
        return 1

    client = OpenAI()  # reads OPENAI_API_KEY from the environment

    generate_images(
        client=client,
        prompts=prompts,
        output_dir=Path(args.output_dir),
        model=args.model,
        size=args.size,
        n=args.n,
        retries=args.retries,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
