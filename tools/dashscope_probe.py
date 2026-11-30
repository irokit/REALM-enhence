"""Probe which DashScope endpoint / protocol the local API key works with.

The upstream ``ReasonModelAPI`` hard-codes the OpenAI-compatible
``dashscope-intl`` base URL, but a key issued on the Chinese site only works
against ``dashscope.aliyuncs.com`` and vice versa.  This script tries every
combination and reports which ones authenticate.

Usage
-----
    export DASHSCOPE_API_KEY='sk-xxxx'
    python tools/dashscope_probe.py
    python tools/dashscope_probe.py --model qwen-vl-max
"""

import argparse
import base64
import io
import os
import sys

# 1x1 pixel JPEG, enough to exercise the image path of the VL models.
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

NATIVE_HOSTS = {
    "cn": "https://dashscope.aliyuncs.com/api/v1",
    "intl": "https://dashscope-intl.aliyuncs.com/api/v1",
}

COMPATIBLE_HOSTS = {
    "cn": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "intl": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
}


def _native_call(api_key, model):
    """Legacy ``dashscope.MultiModalConversation`` path (native protocol)."""
    import dashscope

    resp = dashscope.MultiModalConversation.call(
        model=model,
        api_key=api_key,
        messages=[
            {
                "role": "user",
                "content": [
                    {"image": f"data:image/jpeg;base64,{base64.b64encode(_TINY_JPEG).decode()}"},
                    {"text": "What is in this image? Answer with one short word."},
                ],
            }
        ],
    )
    status = getattr(resp, "status_code", None)
    if status is not None and int(status) != 200:
        raise RuntimeError(
            f"HTTP {status} {getattr(resp, 'code', '')} {getattr(resp, 'message', '')}"
        )
    output = getattr(resp, "output", None)
    if output is None:
        raise RuntimeError(
            f"no output in response (status={status}, code={getattr(resp, 'code', None)}, "
            f"message={getattr(resp, 'message', None)})"
        )
    return output.choices[0].message.content[0]["text"]


def _compatible_call(api_key, model, base_url):
    """OpenAI-compatible chat-completions path."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64.b64encode(_TINY_JPEG).decode()}"
                        },
                    },
                    {"type": "text", "text": "What is in this image? Answer with one short word."},
                ],
            }
        ],
        max_tokens=64,
    )
    return resp.choices[0].message.content


def _report(label, fn, *args):
    try:
        text = fn(*args)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc).replace("\n", " ")
        print(f"  [FAIL] {label}: {type(exc).__name__}: {msg[:220]}")
        return None
    snippet = str(text).replace("\n", " ")[:160]
    print(f"  [ OK ] {label}: {snippet}")
    return snippet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen-vl-max")
    parser.add_argument(
        "--api-key",
        default=os.getenv("DASHSCOPE_API_KEY"),
        help="defaults to $DASHSCOPE_API_KEY",
    )
    parser.add_argument(
        "--save-key",
        action="store_true",
        help="store the key in ~/.dashscope/api_key so it persists across shells",
    )
    args = parser.parse_args()

    if not args.api_key:
        key_file = os.path.expanduser("~/.dashscope/api_key")
        if os.path.exists(key_file):
            with open(key_file, "rt", encoding="utf-8") as f:
                args.api_key = f.read().strip()
            print(f"Using key from {key_file}")
    if not args.api_key:
        print("DASHSCOPE_API_KEY is not set.  export it first:")
        print("    export DASHSCOPE_API_KEY='sk-xxxx'")
        print("or run this script with --api-key sk-xxxx --save-key")
        return 2

    key = args.api_key.strip()
    print(f"key: sk-{key[2:8]}...{key[-4:]}  (len={len(key)})")
    print(f"model: {args.model}\n")

    winners = []

    print("[1] OpenAI-compatible protocol (/compatible-mode/v1)")
    for region, base_url in COMPATIBLE_HOSTS.items():
        out = _report(
            f"compatible/{region}",
            _compatible_call,
            key,
            args.model,
            base_url,
        )
        if out is not None:
            winners.append(("compatible", region, base_url))

    print("\n[2] Native dashscope protocol (/api/v1)")
    for region, base_url in NATIVE_HOSTS.items():
        # The native SDK picks its host from its own module-level URLs, so
        # force the region for this probe.
        os.environ["DASHSCOPE_HTTP_BASE_URL"] = base_url
        try:
            out = _report(f"native/{region}", _native_call, key, args.model)
        finally:
            os.environ.pop("DASHSCOPE_HTTP_BASE_URL", None)
        if out is not None:
            winners.append(("native", region, base_url))

    print("\n" + "=" * 60)
    if not winners:
        print("No endpoint accepted the key.")
        print("Check that the key is a DashScope (百炼) key and that the model")
        print(f"'{args.model}' is enabled for the account.  Try --model qwen-vl-plus.")
        return 1

    print("Working combinations:")
    for proto, region, base_url in winners:
        print(f"  - protocol={proto}  region={region}  base_url={base_url}")
    proto, region, base_url = winners[0]
    print("\nRecommended for ReasonModelAPI:")
    print(f"  DASHSCOPE_BASE_URL={base_url}")
    print(f"  DASHSCOPE_MODEL={args.model}")

    if args.save_key:
        from dashscope import save_api_key

        save_api_key(key)
        print(f"\nKey saved to {os.path.expanduser('~/.dashscope/api_key')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
