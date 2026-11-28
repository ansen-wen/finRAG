"""Probe: how often does the AMD endpoint insert CJK characters into English answers?

Sends the same English prompt several times per setting and counts answers with CJK text.
"""

import json
import os
import re
import sys
import time
from urllib.request import Request, urlopen

import anthropic
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["AMD_API_KEY"]
BASE = "https://developer.amd.com.cn/radeon/api"
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
PROMPT = (
    "Write a markdown table of a fictional company's revenue for fiscal years 2018 to 2023 "
    "in USD millions (four-digit values with thousands separators), then two sentences "
    "comparing FY2021 with FY2022, citing 'FY2022 10-K, page 84'."
)
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def anthropic_call(model, temperature):
    client = anthropic.Anthropic(base_url=BASE, api_key=KEY, timeout=120, max_retries=4)
    body = {} if temperature is None else {"temperature": temperature}
    reply = client.messages.create(
        model=model, max_tokens=600, messages=[{"role": "user", "content": PROMPT}], extra_body=body
    )
    return "".join(getattr(b, "text", "") for b in reply.content if b.type == "text")


def openai_call(model, temperature):
    payload = {"model": model, "max_tokens": 600, "messages": [{"role": "user", "content": PROMPT}]}
    if temperature is not None:
        payload["temperature"] = temperature
    req = Request(  # noqa: S310 (fixed https URL)
        BASE + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    with urlopen(req, timeout=120) as r:  # noqa: S310
        return json.load(r)["choices"][0]["message"]["content"] or ""


SETTINGS = [
    ("anthropic", "DeepSeek-V4.1-Flash", None),
    ("anthropic", "DeepSeek-V4.1-Flash", 0.2),
    ("anthropic", "DeepSeek-V4.1-Flash", 0.0),
    ("openai", "DeepSeek-V4.1-Flash", 0.2),
    ("anthropic", "DeepSeek-V4-Flash", 0.2),
    ("anthropic", "GLM-5.3-Flash", 0.2),
]
for api, model, temp in SETTINGS:
    bad, samples = 0, []
    for _ in range(RUNS):
        try:
            text = (anthropic_call if api == "anthropic" else openai_call)(model, temp)
        except Exception as exc:
            print(f"  {api} {model} t={temp}: {type(exc).__name__}: {str(exc)[:120]}")
            continue
        found = CJK.findall(text)
        if found:
            bad += 1
            samples.append("".join(found)[:20])
        time.sleep(3)
    print(
        f"{api:9} {model:20} temperature={temp}: {bad}/{RUNS} answers with CJK {samples}",
        flush=True,
    )
