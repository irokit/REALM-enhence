"""Find which DashScope model names the current key can actually call.

The probe script established that the key authenticates against the Chinese
gateway (``compatible/cn`` answered ``404 Model not exist`` -- an
authentication success with a wrong model id).  This script walks a list of
candidate VL model names and reports which ones return a real completion.

Usage
-----
    export DASHSCOPE_API_KEY='sk-xxxx'
    python tools/dashscope_models.py
    python tools/dashscope_models.py --base-url https://dashscope.aliyuncs.com/compatible-mode/v1
"""

import argparse
import base64
import os
import sys

# 1x1 pixel JPEG.
_TINY_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQEAYABgAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0a"
    "HBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIy"
    "MjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAgACADASIA"
    "AhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQA"
    "AAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3"
    "ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWm"
    "p6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEA"
    "AwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSEx"
    "BhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElK"
    "U1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3"
    "uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD3+iii"
    "gD//2Q=="
)

# Ordered by how likely they are to accept a plain chat-completions call.
CANDIDATE_MODELS = [
    "qwen-vl-max",
    "qwen-vl-max-latest",
    "qwen-vl-plus",
    "qwen-vl-plus-latest",
    "qwen-vl-ocr",
    "qwen3-vl-plus",
    "qwen3-vl-flash",
    "qwen3-vl-flash-realtime",
    "qwen2.5-vl-7b-instruct",
    "qwen2.5-vl-32b-instruct",
    "qwen2.5-vl-72b-instruct",
    "glm-4v",
    "glm-4.1v-thinking",
]


def _image_url():
    return f"data:image/jpeg;base64,{base64.b64encode(_TINY_JPEG).decode()}"


def try_model(client, model, workspace=None):
    """Return (ok, message)."""
    kwargs = dict(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_url()}},
                    {"type": "text", "text": "Describe the image in three words."},
                ],
            }
        ],
        max_tokens=32,
    )
    try:
        resp = client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content
        return True, str(text).replace("\n", " ")[:120]
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).replace("\n", " ")
        if "404" in msg or "model_not_found" in msg or "Model not exist" in msg:
            return False, "404 model_not_found"
        if "401" in msg:
            return False, "401 invalid api key"
        if "403" in msg or "AccessDenied" in msg:
            return False, "403 access denied (model not enabled)"
        if "429" in msg or "Throttling" in msg:
            return False, "429 throttled"
        return False, f"{type(exc).__name__}: {msg[:150]}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default=os.getenv(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
    )
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY"))
    parser.add_argument("--workspace", default=os.getenv("DASHSCOPE_WORKSPACE"))
    parser.add_argument("--models", nargs="*", default=None)
    args = parser.parse_args()

    if not args.api_key:
        # Fall back to the key file, the same way ReasonModelAPI does, so
        # the tool works without exporting the variable every time.
        key_file = os.path.expanduser("~/.dashscope/api_key")
        try:
            with open(key_file, "rt", encoding="utf-8") as f:
                args.api_key = f.read().strip() or None
        except OSError:
            args.api_key = None

    if not args.api_key:
        print("DASHSCOPE_API_KEY is not set (and ~/.dashscope/api_key is absent).")
        return 2

    from openai import OpenAI

    client = OpenAI(api_key=args.api_key.strip(), base_url=args.base_url)

    key = args.api_key.strip()
    print(f"base_url : {args.base_url}")
    print(f"key      : sk-{key[2:8]}...{key[-4:]} (len={len(key)})")
    print(f"workspace: {args.workspace or '(none)'}\n")

    models = args.models or CANDIDATE_MODELS
    working = []

    for model in models:
        ok, msg = try_model(client, model, args.workspace)
        print(f"  [{' OK ' if ok else 'FAIL'}] {model:28s} {msg}")
        if ok:
            working.append(model)

    print("\n" + "=" * 60)
    if working:
        print("Usable models:")
        for m in working:
            print(f"  - {m}")
        print("\nSet it for the pipeline:")
        print(f"  export DASHSCOPE_MODEL={working[0]}")
        return 0

    print("None of the candidates worked.")
    print("Check the model's availability in the 百炼 console, and note that")
    print("a workspace-scoped key may need DASHSCOPE_WORKSPACE set.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
