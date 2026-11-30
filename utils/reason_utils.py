import json
import random
import io
import ast
import threading
from PIL import Image, ImageDraw, ImageFont
from PIL import ImageColor
import xml.etree.ElementTree as ET
import torch
import os

# The local Qwen2.5-VL weights are only needed by the offline ``ReasonModel``
# backend.  Importing them eagerly breaks environments whose torch is older
# than 2.1 (which the Qwen2.5-VL modelling code requires), so the import is
# deferred and the API-based backends keep working.
try:
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
except Exception as _qwen_import_error:  # pragma: no cover - env dependent
    Qwen2_5_VLForConditionalGeneration = None
    AutoProcessor = None
    _QWEN_IMPORT_ERROR = _qwen_import_error
else:
    _QWEN_IMPORT_ERROR = None

from openai import OpenAI
import os
import base64
import pdb
from PIL import Image
import clip
import numpy as np
import dashscope
additional_colors = [colorname for (colorname, colorcode) in ImageColor.colormap.items()]
def decode_xml_points(text):
    try:
        root = ET.fromstring(text)
        num_points = (len(root.attrib) - 1) // 2
        points = []
        for i in range(num_points):
            x = root.attrib.get(f'x{i+1}')
            y = root.attrib.get(f'y{i+1}')
            points.append([x, y])
        alt = root.attrib.get('alt')
        phrase = root.text.strip() if root.text else None
        return {
            "points": points,
            "alt": alt,
            "phrase": phrase
        }
    except Exception as e:
        print(e)
        return None

def plot_bounding_boxes(im, bounding_boxes, input_width, input_height):
    """
    Plots bounding boxes on an image with markers for each a name, using PIL, normalized coordinates, and different colors.

    Args:
        img_path: The path to the image file.
        bounding_boxes: A list of bounding boxes containing the name of the object
         and their positions in normalized [y1 x1 y2 x2] format.
    """

    # Load the image
    img = im
    width, height = img.size
    print(img.size)
    # Create a drawing object
    draw = ImageDraw.Draw(img)

    # Define a list of colors
    colors = [
    'red',
    'green',
    'blue',
    'yellow',
    'orange',
    'pink',
    'purple',
    'brown',
    'gray',
    'beige',
    'turquoise',
    'cyan',
    'magenta',
    'lime',
    'navy',
    'maroon',
    'teal',
    'olive',
    'coral',
    'lavender',
    'violet',
    'gold',
    'silver',
    ] + additional_colors

    # Parsing out the markdown fencing
    bounding_boxes = parse_json(bounding_boxes)
    
    font = ImageFont.load_default()  # Uses PIL's basic font

    try:
      json_output = ast.literal_eval(bounding_boxes)
    except Exception as e:
      end_idx = bounding_boxes.rfind('"}') + len('"}')
      truncated_text = bounding_boxes[:end_idx] + "]"
      json_output = ast.literal_eval(truncated_text)

    # Iterate over the bounding boxes
    for i, bounding_box in enumerate(json_output):
      # Select a color from the list
      color = colors[i % len(colors)]
      
      # Convert normalized coordinates to absolute coordinates
      abs_y1 = int(bounding_box["bbox_2d"][1]/input_height * height)
      abs_x1 = int(bounding_box["bbox_2d"][0]/input_width * width)
      abs_y2 = int(bounding_box["bbox_2d"][3]/input_height * height)
      abs_x2 = int(bounding_box["bbox_2d"][2]/input_width * width)

      if abs_x1 > abs_x2:
        abs_x1, abs_x2 = abs_x2, abs_x1

      if abs_y1 > abs_y2:
        abs_y1, abs_y2 = abs_y2, abs_y1

      # Draw the bounding box
      draw.rectangle(
          ((abs_x1, abs_y1), (abs_x2, abs_y2)), outline=color, width=4
      )

      # Draw the text
      if "label" in bounding_box:
        draw.text((abs_x1 + 8, abs_y1 + 6), bounding_box["label"], fill=color, font=font)

    # Display the image
    img.show()
    return img


def plot_points(im, text, input_width, input_height):
  img = im
  width, height = img.size
  draw = ImageDraw.Draw(img)
  colors = [
    'red', 'green', 'blue', 'yellow', 'orange', 'pink', 'purple', 'brown', 'gray',
    'beige', 'turquoise', 'cyan', 'magenta', 'lime', 'navy', 'maroon', 'teal',
    'olive', 'coral', 'lavender', 'violet', 'gold', 'silver',
  ] + additional_colors
  xml_text = text.replace('```xml', '')
  xml_text = xml_text.replace('```', '')
  data = decode_xml_points(xml_text)
  if data is None:
    img.show()
    return
  points = data['points']
  description = data['phrase']

  font = ImageFont.load_default()  # Uses PIL's basic font

  for i, point in enumerate(points):
    color = colors[i % len(colors)]
    abs_x1 = int(point[0])/input_width * width
    abs_y1 = int(point[1])/input_height * height
    radius = 2
    draw.ellipse([(abs_x1 - radius, abs_y1 - radius), (abs_x1 + radius, abs_y1 + radius)], fill=color)
    draw.text((abs_x1 + 8, abs_y1 + 6), description, fill=color, font=font)
  
  img.show()
  

# @title Parsing JSON output
def parse_json(json_output):
    # Parsing out the markdown fencing
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line == "```json":
            json_output = "\n".join(lines[i+1:])  # Remove everything before "```json"
            json_output = json_output.split("```")[0]  # Remove everything after the closing "```"
            break  # Exit the loop once "```json" is found
    return json_output



#  base 64 编码格式
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")



def extract_bounding_box_regions(im, bounding_boxes, input_width, input_height):
    """
    Extracts regions inside bounding boxes from an image.

    Args:
        im (PIL.Image): The input image.
        bounding_boxes (list): A list of bounding boxes in normalized [y1, x1, y2, x2] format.
        input_width (int): Original width of the image before resizing.
        input_height (int): Original height of the image before resizing.

    Returns:
        list: A list of cropped image regions.
    """
    width, height = im.size
    cropped_images = []
    
    # Ensure bounding_boxes are properly parsed
    bounding_boxes = parse_json(bounding_boxes)

    try:
        json_output = ast.literal_eval(bounding_boxes)
    except Exception as e:
        end_idx = bounding_boxes.rfind('"}') + len('"}')
        truncated_text = bounding_boxes[:end_idx] + "]"
        json_output = ast.literal_eval(truncated_text)

    for i, bounding_box in enumerate(json_output):
        # Convert normalized coordinates to absolute coordinates
        abs_y1 = int(bounding_box["bbox_2d"][1] / input_height * height)
        abs_x1 = int(bounding_box["bbox_2d"][0] / input_width * width)
        abs_y2 = int(bounding_box["bbox_2d"][3] / input_height * height)
        abs_x2 = int(bounding_box["bbox_2d"][2] / input_width * width)

        # Ensure coordinates are correctly ordered
        if abs_x1 > abs_x2:
            abs_x1, abs_x2 = abs_x2, abs_x1
        if abs_y1 > abs_y2:
            abs_y1, abs_y2 = abs_y2, abs_y1

        # Crop the bounding box area
        cropped_region = im.crop((abs_x1, abs_y1, abs_x2, abs_y2))
        cropped_images.append(cropped_region)

    return cropped_images


class ReasonModelAPI:
    """DashScope (百炼) MLLM backend.

    The upstream implementation called the legacy native
    ``dashscope.MultiModalConversation`` endpoint while *also* hard-coding an
    OpenAI-compatible ``base_url`` that was never used.  The native SDK picks
    its host from its own region configuration, so a key issued on the
    international site failed with ``401`` even though the URL looked right.

    This version talks to the OpenAI-compatible endpoint (``/compatible-mode/v1``)
    so that the host is fully under our control, and falls back between the
    Chinese and international gateways automatically.

    Environment variables
    ---------------------
    ``DASHSCOPE_API_KEY``
        Required.  The 百炼 API key.
    ``DASHSCOPE_BASE_URL``
        Optional.  Explicit endpoint, e.g.
        ``https://dashscope.aliyuncs.com/compatible-mode/v1``.  When unset,
        both gateways are probed and the one that authenticates is used.
    ``DASHSCOPE_MODEL``
        Optional.  Defaults to ``qwen-vl-plus`` (the model the upstream
        pipeline used).
    """

    #: Candidate gateways, tried in order.
    DEFAULT_BASE_URLS = (
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    )

    #: Model candidates for the MLLM, tried in order.
    #:
    #: The upstream code hard-coded ``qwen-vl-plus``.  That name was
    #: retired: on the current DashScope gateway it answers
    #: ``404 Model not exist`` even with a perfectly valid key, which
    #: surfaces as a confusing "Invalid API-key" error because the
    #: gateway reports the *model* failure the same way as an
    #: authentication failure on the international endpoint.
    #:
    #: The newer names are tried first, and the list is resolved against
    #: the live ``/models`` listing so a key that only has one of them
    #: still works.  ``DASHSCOPE_MODEL`` overrides the whole list.
    DEFAULT_MODELS = (
        "qwen3-vl-plus",
        "qwen3-omni-flash",
        "qwen3.5-omni-plus",
        "qwen3.8-omni-flash",
        "qwen-vl-plus",   # the original upstream name, kept as a fallback
    )

    #: Models that can look at an image.  Used to pick a working default
    #: out of the ``/models`` listing.
    _VISION_HINTS = ("vl", "omni", "vision", "ocr")

    #: Fallback key file, same location the dashscope SDK reads.
    API_KEY_FILE = os.path.expanduser("~/.dashscope/api_key")

    @classmethod
    def _api_key_from_file(cls):
        try:
            with open(cls.API_KEY_FILE, "rt", encoding="utf-8") as f:
                return f.read().strip() or None
        except OSError:
            return None

    # ------------------------------------------------------------------ #
    # model resolution
    # ------------------------------------------------------------------ #
    def _list_models(self):
        """Ask the gateway which models this key can use (may fail)."""
        try:
            resp = self.client.models.list()
            return sorted(m.id for m in resp.data)
        except Exception:
            return []

    def _resolve_model(self):
        """Pick a vision model that this key can actually call.

        ``DASHSCOPE_MODEL`` wins outright.  Otherwise the candidates are
        intersected with the live model listing, so a key that only has
        one of them still works.  If the listing is unavailable we fall
        back to the candidate list and let the first successful call
        decide.
        """
        override = os.getenv("DASHSCOPE_MODEL")
        if override:
            return override

        candidates = list(self.DEFAULT_MODELS)
        available = self._list_models()
        if available:
            usable = [m for m in candidates if m in available]
            if not usable:
                # None of the known names: fall back to any vision model
                # the key does have, preferring "vl" over "omni".
                visions = [m for m in available
                           if any(h in m.lower() for h in self._VISION_HINTS)]
                if not visions:
                    raise RuntimeError(
                        "This DashScope key cannot see images: none of the "
                        f"known VL models are available. Available models "
                        f"include {available[:12]}. Set DASHSCOPE_MODEL to "
                        "one of them."
                    )
                visions.sort(key=lambda m: (0 if "vl" in m.lower() else 1, m))
                usable = visions[:1]
            return usable[0]

        # No listing available -- trust the candidates and let the call
        # itself decide which one answers.
        return candidates[0]

    def __init__(self, system_prompt=None, model_id=None):
        self.system_prompt = system_prompt or (
            "You are a helpful assistant. I will provide an implicit description of the task. "
            "Your task is to identify and outline the most appropriate region where the object to be replaced is located, "
            "and generate a label for the existing object. Then, generate a clear and explicit description of the new object that will replace it. "
            'Output must strictly follow JSON format: [{"bbox_2d": [x1, y1, x2, y2], "label": "...", "new_object_description": "...", "reasoning_process": "..."}]'
        )
        # ``reason_seg.py`` overrides ``sys_prompt`` when the agent starts.
        self.sys_prompt = self.system_prompt

        self.api_key = (
            os.getenv('DASHSCOPE_API_KEY')
            or self._api_key_from_file()
        )
        if not self.api_key:
            raise ValueError(
                'DASHSCOPE_API_KEY is not set. Export it before running the '
                'MLLM-agent pipeline (reason_seg.py), or store it once with '
                '`python tools/dashscope_probe.py --save-key`.'
            )

        self.base_url = os.getenv("DASHSCOPE_BASE_URL") or self.DEFAULT_BASE_URLS[0]
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        # Resolve the model *after* the client exists, so the listing can
        # be queried.  An explicit model_id always wins.
        self.model_id = model_id or self._resolve_model()
        # Filled in on the first successful call.
        self._resolved = False
        # Guards the mutable gateway state when several requests run in
        # parallel (``reason_batch``).
        self._lock = threading.Lock()
        # Per-request timeout.  The DashScope gateway occasionally holds a
        # request for 20 s+ while it queues; a bounded timeout keeps the
        # parallel batch from stalling on a single unlucky view.
        self.request_timeout = float(os.getenv("DASHSCOPE_TIMEOUT", "60"))

    # ------------------------------------------------------------------ #
    def _build_messages(self, image, prompt):
        base64_image = encode_image(image)
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.sys_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            },
        ]

    def _call(self, base_url, messages, max_tokens, timeout=None, model=None):
        client = OpenAI(
            api_key=self.api_key, base_url=base_url,
            timeout=timeout if timeout is not None else self.request_timeout,
            max_retries=0,
        )
        response = client.chat.completions.create(
            model=model or self.model_id,
            messages=messages,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    @staticmethod
    def _is_model_missing(exc):
        """True when the gateway says "this model does not exist".

        The gateway reports a missing model as a 404, which is easy to
        confuse with an authentication problem.  We distinguish them so
        that a retired model name triggers a fallback to another model
        instead of blaming the API key.
        """
        text = str(exc).lower()
        return ("model not exist" in text
                or "does not exist or you do not have access" in text
                or "model_not_found" in text)

    def _model_candidates(self):
        """The models to try, best first."""
        override = os.getenv("DASHSCOPE_MODEL")
        if override:
            return [override]
        if self.model_id in self.DEFAULT_MODELS:
            rest = [m for m in self.DEFAULT_MODELS if m != self.model_id]
            return [self.model_id] + rest
        return [self.model_id]

    def _failure_message(self, last_error):
        """Build an error message that says what actually went wrong.

        The gateway answers "this model does not exist" with a 404 on the
        Chinese endpoint and with a 401 "Invalid API-key" on the
        international one.  Reporting the 401 verbatim sends the user off
        to rotate a perfectly good key, so the two cases are separated.
        """
        text = str(last_error or "")
        low = text.lower()
        if self._is_model_missing(last_error):
            return (
                "None of the candidate DashScope models could be called: "
                f"{self._model_candidates()}.  The key itself authenticated "
                "successfully, so this is a model-availability problem, not "
                "an API-key problem.  List the models this key can use with "
                "`python tools/dashscope_models.py`, then set DASHSCOPE_MODEL "
                f"to one of them.  Last error: {text}"
            )
        if "401" in text or "invalid api-key" in low or "incorrect api key" in low:
            return (
                "DashScope rejected the API key (401).  Check that "
                "DASHSCOPE_API_KEY is a key issued for the *Chinese* "
                "gateway (dashscope.aliyuncs.com); a key from the "
                "international site is not accepted there, and vice versa.  "
                f"Last error: {text}"
            )
        return (
            "All DashScope endpoints failed.  Check DASHSCOPE_API_KEY and that "
            f"model '{self.model_id}' is enabled for the account.  "
            f"Last error: {text}"
        )

    def reason(self, image, prompt, min_pixels=512*28*28, max_pixels=2048*28*28):
        """Query the MLLM about one rendered view and return its raw answer."""
        return self.reason_batch([(image, prompt)])[0]

    def reason_batch(self, items, max_workers: int = 8):
        """Query the MLLM about several views **in parallel**.

        ``items`` is a list of ``(image_path, prompt)`` pairs; the result is a
        list with one raw answer per item (in the same order).

        The MLLM call is dominated by network latency (~7 s per view for
        ``qwen-vl-plus``), not by local compute, so issuing the requests
        concurrently turns a linear cost into (roughly) the cost of the
        slowest single request.  The GLSpaG pipeline issues 8 global + up to
        8 local requests, so this is the difference between ~2 minutes and
        ~15 seconds.

        Each request keeps the per-request gateway fallback of ``reason()``;
        the gateway that answered is remembered for the next call.
        """
        from concurrent.futures import ThreadPoolExecutor

        if not items:
            return []

        def _one(item):
            image, prompt = item
            messages = self._build_messages(image, prompt)
            candidates = [self.base_url] + [
                u for u in self.DEFAULT_BASE_URLS if u != self.base_url
            ]
            last_error = None
            for base_url in candidates:
                for model in self._model_candidates():
                    try:
                        text = self._call(base_url, messages, max_tokens=1024,
                                          model=model)
                    except Exception as exc:  # noqa: BLE001
                        last_error = exc
                        # A missing model is not an auth problem: move on
                        # to the next model instead of blaming the gateway.
                        if self._is_model_missing(exc):
                            print(f"[Warning] model '{model}' is not available "
                                  f"on {base_url}; trying the next candidate")
                            continue
                        print(f"[Warning] DashScope call failed on {base_url}: {exc}")
                        break
                    with self._lock:
                        self.base_url = base_url
                        self.client = OpenAI(api_key=self.api_key, base_url=base_url)
                        self.model_id = model
                        self._resolved = True
                    return text
            raise RuntimeError(
                self._failure_message(last_error)
            )

        # A single request needs no thread overhead.
        if len(items) == 1:
            return [_one(items[0])]

        workers = max(1, min(max_workers, len(items)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_one, it) for it in items]
            results = []
            for fut in futures:
                results.append(fut.result())
        return results

    def translate(self, text: str, target: str = "English") -> str:
        """Translate ``text`` into ``target`` and return the plain result.

        This is used by the interactive viewer for two things:

        * turning a Chinese query into English before handing it to
          GroundingDINO, whose BERT tokenizer has no Chinese vocabulary, and
        * turning a Chinese ``label`` produced by the MLLM into English before
          scoring it with CLIP ViT-B/32 (an English-only model).

        Only the text model is used, so the call is cheap and fast.
        """
        prompt = (
            f"Translate the following text into {target}. "
            "Reply with the translation only -- no explanation, no quotes, "
            "no punctuation that was not in the original.\n\n"
            f"{text}"
        )
        messages = [
            {
                "role": "system",
                "content": "You are a precise translation engine.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        candidates = [self.base_url] + [
            u for u in self.DEFAULT_BASE_URLS if u != self.base_url
        ]
        last_error = None
        for base_url in candidates:
            for model in self._model_candidates():
                try:
                    out = self._call(base_url, messages, max_tokens=256, model=model)
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if self._is_model_missing(exc):
                        print(f"[Warning] model '{model}' is not available for "
                              f"translation; trying the next candidate")
                        continue
                    print(f"[Warning] DashScope translate failed on {base_url}: {exc}")
                    break
                self.base_url = base_url
                self.client = OpenAI(api_key=self.api_key, base_url=base_url)
                self.model_id = model
                return (out or "").strip()

        raise RuntimeError(
            "All DashScope endpoints failed during translation. "
            f"Last error: {last_error}"
        )

    def reason_baseline(self, image_paths, prompt, min_pixels=512*28*28, max_pixels=2048*28*28):
        """
        Args:
            image_paths (List[str]): list of image file paths
            prompt (str): natural language prompt
        Returns:
            parsed JSON object: [{'selected_index': ..., 'bbox_2d': [...], 'label': '...', 'explanation': '...'}]
        """
        import base64
        import json

        def encode_image(image_path):
            with open(image_path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8")

        # 编码所有图片
        image_contents = [{"image": f"data:image/jpeg;base64,{encode_image(p)}"} for p in image_paths]

        # 构造消息内容
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.sys_prompt}]
            },
            {
                "role": "user",
                "content": image_contents + [{"text": prompt}]
            }
        ]

        # 调用 API
        response = dashscope.MultiModalConversation.call(
            api_key=self.api_key,
            model=self.model_id,
            messages=messages,
            vl_high_resolution_images=True
        )

        # 获取回复内容（JSON格式字符串）
        response_text = response.output.choices[0].message.content[0]["text"]
        print("[Raw Response Text]:", response_text)
        return response.output.choices[0].message.content[0]["text"]

    def reason_text(self, prompt, min_pixels=512*28*28, max_pixels=2048*28*28):
        # base64_image = encode_image(image)

        # image = base64.b64encode(image.read()).decode("utf-8")
        

        messages=[
            {
                "role": "system",
                "content": [{"type":"text","text": self.sys_prompt}]
            },
            {
                "role": "user",
                "content": [
                # {"image":  f"data:image/jpeg;base64,{base64_image}"},
                {"text": prompt}]
            }
        ]

        response = dashscope.MultiModalConversation.call(
            # 用与其它调用路径相同的密钥来源（环境变量优先，其次是
            # ~/.dashscope/api_key），切勿把真实 key 硬编码并提交到仓库。
            api_key=self.api_key,
            model=self.model_id,
            messages=messages,
            vl_high_resolution_images=True
        )

        print(response.output.choices[0].message.content[0]["text"])
        return response.output.choices[0].message.content[0]["text"]

class KIMIAPI:
    """Moonshot (Kimi) API client used as an alternative MLLM reasoner.

    Mirrors the interface of :class:`ReasonModelAPI` so the two can be swapped
    in ``reason_seg.py``.  The API key is read from the ``MOONSHOT_API_KEY``
    environment variable.
    """

    def __init__(self, system_prompt=None, model_id="moonshot-vl-8b-preview"):
        self.system_prompt = system_prompt or (
            "You are a helpful assistant. I will provide an implicit description of the task. "
            "Your task is to identify and outline the most appropriate region where the object to be replaced is located, "
            "and generate a label for the existing object. Then, generate a clear and explicit description of the new object that will replace it. "
            'Output must strictly follow JSON format: [{"bbox_2d": [x1, y1, x2, y2], "label": "...", "new_object_description": "...", "reasoning_process": "..."}]'
        )
        self.model_id = model_id

        self.client = OpenAI(
            api_key=os.getenv("MOONSHOT_API_KEY"),
            base_url="https://api.moonshot.cn/v1",
        )

    def reason(self, image, prompt, min_pixels=512 * 28 * 28, max_pixels=2048 * 28 * 28):
        """Send an image plus a prompt to the Kimi VL model and return the text."""
        base64_image = encode_image(image)

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=messages,
            max_tokens=1024,
        )
        text = response.choices[0].message.content
        print(text)
        return text

    def translate(self, text: str, target: str = "English") -> str:
        """Translate ``text`` into ``target`` and return the plain result."""
        prompt = (
            f"Translate the following text into {target}. "
            "Reply with the translation only -- no explanation, no quotes.\n\n"
            f"{text}"
        )
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a precise translation engine."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=256,
        )
        return (response.choices[0].message.content or "").strip()


class ReasonModel:
    def __init__(self, system_prompt = 'I am conducting an image editing task. You are a helpful assistant. I will give you a implicit decription. You should outline the position of the most relevant target object that should be edited and output the coordinates, object to be edited, and the specific object label after edit. The object label after edit should be a specific name of certain object, e.g. a bottle of water. The output should be in JSON format: [{"bbox_2d": [], "label": "", "target": ""}].'):
        self.system_prompt = system_prompt
        self.setup_model()

    def setup_model(self):
        if Qwen2_5_VLForConditionalGeneration is None:
            raise ImportError(
                "The local Qwen2.5-VL backend is unavailable because the "
                "transformers Qwen2.5-VL module could not be imported "
                f"({_QWEN_IMPORT_ERROR}). Use ReasonModelAPI or KIMIAPI "
                "instead, or upgrade torch to >= 2.1."
            )
        os.environ["HF_HUB_OFFLINE"] = "1"
        model_path = os.environ.get(
            "QWEN2_5_VL_MODEL_PATH", "/root/autodl-fs/Qwen2.5-VL-3B-Instruct"
        )
        if not os.path.exists(model_path):
            raise ValueError(f"本地模型路径不存在: {model_path}")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path,).cuda()
        self.processor = AutoProcessor.from_pretrained(model_path)

    def reason(self, image, prompt):
        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": [
                    {
                    "type": "text",
                    "text": prompt
                    },
                    {
                    "image": None
                    }
                   ]
            }
        ]
        image = tensor_to_pil(image)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        print("input:\n",text)
        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt").to('cuda')
        output_ids = self.model.generate(**inputs, max_new_tokens=1024)
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
        output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        print("output:\n",output_text[0])

        input_height = inputs['image_grid_thw'][0][1]*14
        input_width = inputs['image_grid_thw'][0][2]*14

        return output_text[0], input_height, input_width


    # def reason(self, image, prompt):
    #     messages = [
    #         {
    #             "role": "system",
    #             "content": self.system_prompt
    #         },
    #         {
    #             "role": "user",
    #             "content": [
    #                 {
    #                 "type": "text",
    #                 "text": prompt
    #                 },
    #                 {
    #                 "image": None
    #                 }
    #                ]
    #         }
    #     ]
    #     image = tensor_to_pil(image)
    #     text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    #     print("input:\n",text)
    #     inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt").to('cuda')
    #     output_ids = self.model.generate(**inputs, max_new_tokens=1024)
    #     generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    #     output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    #     print("output:\n",output_text[0])

    #     input_height = inputs['image_grid_thw'][0][1]*14
    #     input_width = inputs['image_grid_thw'][0][2]*14

    #     return output_text[0], input_height, input_width


# def tensor_to_pil(image_tensor):
#     # 1. 确保张量是浮点类型且形状为CxHxW
#     if image_tensor.dtype != torch.float32:
#         image_tensor = image_tensor.float()
    
#     # 2. 分离计算图并转到CPU
#     image_np = image_tensor.cpu().detach()
    
#     # 3. 归一化处理（自动适应不同数值范围）
#     min_val = image_np.min()
#     max_val = image_np.max()
#     image_np = (image_np - min_val) / (max_val - min_val)  # 归一化到0-1
    
#     # 4. 转换到numpy并调整通道顺序
#     image_np = image_np.numpy()
#     image_np = np.transpose(image_np, (1, 2, 0))  # CHW→HWC
    
#     # 5. 转换为0-255的uint8
#     image_np = (image_np * 255).astype(np.uint8)
    
#     # 6. 创建PIL图像
#     return Image.fromarray(image_np)
def tensor_to_pil(image_tensor):
    if image_tensor.dtype != torch.float32:
        image_tensor = image_tensor.float()
    
    image_np = image_tensor.cpu().detach().numpy()
    image_np = np.transpose(image_np, (1, 2, 0))  # CHW→HWC

    # 假设图像在 [0, 1]，直接乘 255
    image_np = np.clip(image_np * 255.0, 0, 255).astype(np.uint8)

    return Image.fromarray(image_np)