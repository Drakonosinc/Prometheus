#!/usr/bin/env python3
"""
Prometheus — Model-Agnostic Quality Evaluation Harness (36 Deterministic Items)
Evaluates ANY local GGUF model (Qwen3.8, Ternary-Bonsai-2, Llama-3, Gemma, Mistral,
DeepSeek, Phi, etc.) without hardcoding model-specific prompt templates.

36 automatically graded items across 3 domains (12 each):
  - code_python:               HumanEval-style functions verified in an isolated Python subprocess
  - math_reasoning:            GSM8K-style multi-step numeric problems with exact verification
  - structured_json_bilingual: Strict JSON schema & Spanish/English constraint checks

Execution backends (model-agnostic by default):
  1. --server-url http://127.0.0.1:8080  (Recommended)
     Calls OpenAI-compatible POST /v1/chat/completions on any llama-server instance.
     The server loads the model ONCE in RAM and automatically applies the exact native
     `tokenizer.chat_template` embedded in the GGUF file.
  2. --binary <llama-cli|llama-completion> --model <any.gguf> [--chat-template auto|chatml|llama3|gemma|mistral|raw]
     Default `--chat-template auto` delegates chat formatting directly to `llama-cli`'s
     native GGUF template (`--system-prompt` + `-p` + `--single-turn`). Explicit presets
     are also provided for raw `llama-completion` runs.

Usage:
  # Self-test all 36 graders & template formatters offline (zero VM / zero model needed):
  python tools/a4b_quality_eval.py --dry-run

  # Evaluate ANY model via llama-server (model-agnostic native GGUF template, loads once):
  python tools/a4b_quality_eval.py --server-url http://127.0.0.1:8080 --out quality_run.json

  # Evaluate ANY model via llama-cli using its native GGUF chat template:
  python tools/a4b_quality_eval.py --binary ./build/bin/llama-cli --model /path/to/model.gguf \\
      --threads 6 --out quality_run.json

  # Compare two evaluation JSON reports (paired McNemar-style agreement):
  python tools/a4b_quality_eval.py --compare a.json b.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class EvalItem:
    id: str
    category: str
    system: str
    prompt: str
    max_tokens: int
    reference_output: str
    spec: Dict[str, Any]


# ---------------------------------------------------------------------------
# 36 Deterministic Evaluation Items (12 Python + 12 Math + 12 JSON/Bilingual)
# ---------------------------------------------------------------------------

CODE_SYSTEM = (
    "You are a concise Python coding assistant. Reply ONLY with a single valid Python "
    "code block defining the requested function, with no extra explanation."
)

MATH_SYSTEM = (
    "You are a precise mathematical problem solver. Solve step by step concisely and "
    "end your answer with '#### <number>' where <number> is only the final numeric value."
)

JSON_SYSTEM = (
    "You are a strict structured-data assistant. Reply ONLY with a single valid JSON object "
    "matching the exact schema requested. Do not include markdown fences or commentary."
)

ITEMS: List[EvalItem] = [
    # ---- 1. code_python (12 items) ----
    EvalItem(
        id="code_01_brackets",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write a Python function `is_balanced(s: str) -> bool` that returns True iff "
            "all (), [], and {} brackets in `s` are properly balanced and nested (ignore other chars)."
        ),
        max_tokens=192,
        reference_output=(
            "```python\n"
            "def is_balanced(s: str) -> bool:\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    st = []\n"
            "    for ch in s:\n"
            "        if ch in '([{': st.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not st or st.pop() != pairs[ch]: return False\n"
            "    return not st\n"
            "```"
        ),
        spec={
            "fn": "is_balanced",
            "tests": [
                "assert is_balanced('([{}])') is True",
                "assert is_balanced('a+(b*[c-d])') is True",
                "assert is_balanced('([)]') is False",
                "assert is_balanced('(((') is False",
                "assert is_balanced('') is True",
            ],
        },
    ),
    EvalItem(
        id="code_02_rle",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `rle_encode(s: str) -> str` implementing run-length encoding: "
            "each maximal run of identical characters becomes `<char><count>` (e.g. 'aaabbc' -> 'a3b2c1', '' -> '')."
        ),
        max_tokens=192,
        reference_output=(
            "```python\n"
            "def rle_encode(s: str) -> str:\n"
            "    if not s: return ''\n"
            "    out, cur, cnt = [], s[0], 1\n"
            "    for ch in s[1:]:\n"
            "        if ch == cur: cnt += 1\n"
            "        else: out.append(f'{cur}{cnt}'); cur, cnt = ch, 1\n"
            "    out.append(f'{cur}{cnt}')\n"
            "    return ''.join(out)\n"
            "```"
        ),
        spec={
            "fn": "rle_encode",
            "tests": [
                "assert rle_encode('aaabbc') == 'a3b2c1'",
                "assert rle_encode('') == ''",
                "assert rle_encode('x') == 'x1'",
                "assert rle_encode('wwwwaaadexxxxxx') == 'w4a3d1e1x6'",
            ],
        },
    ),
    EvalItem(
        id="code_03_merge_intervals",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all "
            "overlapping or touching closed intervals [start, end] and returns them sorted by start."
        ),
        max_tokens=192,
        reference_output=(
            "```python\n"
            "def merge_intervals(intervals):\n"
            "    if not intervals: return []\n"
            "    res = []\n"
            "    for s, e in sorted(intervals):\n"
            "        if not res or s > res[-1][1]: res.append([s, e])\n"
            "        else: res[-1][1] = max(res[-1][1], e)\n"
            "    return res\n"
            "```"
        ),
        spec={
            "fn": "merge_intervals",
            "tests": [
                "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
                "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
                "assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]",
                "assert merge_intervals([]) == []",
            ],
        },
    ),
    EvalItem(
        id="code_04_longest_unique",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `longest_unique_len(s: str) -> int` returning the length of the longest "
            "contiguous substring of `s` without repeating characters."
        ),
        max_tokens=192,
        reference_output=(
            "```python\n"
            "def longest_unique_len(s: str) -> int:\n"
            "    seen, left, best = {}, 0, 0\n"
            "    for i, ch in enumerate(s):\n"
            "        if ch in seen and seen[ch] >= left: left = seen[ch] + 1\n"
            "        seen[ch] = i\n"
            "        best = max(best, i - left + 1)\n"
            "    return best\n"
            "```"
        ),
        spec={
            "fn": "longest_unique_len",
            "tests": [
                "assert longest_unique_len('abcabcbb') == 3",
                "assert longest_unique_len('bbbbb') == 1",
                "assert longest_unique_len('pwwkew') == 3",
                "assert longest_unique_len('') == 0",
                "assert longest_unique_len('dvdf') == 3",
            ],
        },
    ),
    EvalItem(
        id="code_05_transpose",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `transpose(mat: list[list[int]]) -> list[list[int]]` returning the matrix transpose. "
            "Return [] if `mat` is empty."
        ),
        max_tokens=160,
        reference_output=(
            "```python\n"
            "def transpose(mat):\n"
            "    return [list(row) for row in zip(*mat)] if mat else []\n"
            "```"
        ),
        spec={
            "fn": "transpose",
            "tests": [
                "assert transpose([[1,2,3],[4,5,6]]) == [[1,4],[2,5],[3,6]]",
                "assert transpose([[7]]) == [[7]]",
                "assert transpose([]) == []",
            ],
        },
    ),
    EvalItem(
        id="code_06_top_k",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the `k` most frequent "
            "integers sorted by descending frequency, breaking ties by smaller integer value first."
        ),
        max_tokens=192,
        reference_output=(
            "```python\n"
            "from collections import Counter\n"
            "def top_k_frequent(nums, k):\n"
            "    c = Counter(nums)\n"
            "    return [x for x, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]\n"
            "```"
        ),
        spec={
            "fn": "top_k_frequent",
            "tests": [
                "assert top_k_frequent([1,1,1,2,2,3], 2) == [1,2]",
                "assert top_k_frequent([4,4,2,2,3,3], 2) == [2,3]",
                "assert top_k_frequent([9], 1) == [9]",
            ],
        },
    ),
    EvalItem(
        id="code_07_roman",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `roman_to_int(s: str) -> int` converting a valid uppercase Roman numeral "
            "(I, V, X, L, C, D, M with standard subtractive pairs) into an integer."
        ),
        max_tokens=192,
        reference_output=(
            "```python\n"
            "def roman_to_int(s: str) -> int:\n"
            "    vals = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n"
            "    tot = 0\n"
            "    for i, ch in enumerate(s):\n"
            "        v = vals[ch]\n"
            "        tot += -v if i + 1 < len(s) and v < vals[s[i+1]] else v\n"
            "    return tot\n"
            "```"
        ),
        spec={
            "fn": "roman_to_int",
            "tests": [
                "assert roman_to_int('III') == 3",
                "assert roman_to_int('LVIII') == 58",
                "assert roman_to_int('MCMXCIV') == 1994",
                "assert roman_to_int('XLII') == 42",
            ],
        },
    ),
    EvalItem(
        id="code_08_flatten",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `flatten(nested: list) -> list` that recursively flattens arbitrarily nested Python lists "
            "into a single flat list preserving left-to-right order."
        ),
        max_tokens=160,
        reference_output=(
            "```python\n"
            "def flatten(nested):\n"
            "    out = []\n"
            "    for x in nested:\n"
            "        if isinstance(x, list): out.extend(flatten(x))\n"
            "        else: out.append(x)\n"
            "    return out\n"
            "```"
        ),
        spec={
            "fn": "flatten",
            "tests": [
                "assert flatten([1, [2, [3, 4], 5], [], 6]) == [1, 2, 3, 4, 5, 6]",
                "assert flatten([[[]]]) == []",
                "assert flatten(['a', ['b', ['c']]]) == ['a', 'b', 'c']",
            ],
        },
    ),
    EvalItem(
        id="code_09_bsearch_left",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `lower_bound(arr: list[int], target: int) -> int` returning the smallest index `i` "
            "such that `arr[i] >= target`, or `len(arr)` if all elements are smaller. Assume `arr` is sorted."
        ),
        max_tokens=160,
        reference_output=(
            "```python\n"
            "def lower_bound(arr, target):\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] < target: lo = mid + 1\n"
            "        else: hi = mid\n"
            "    return lo\n"
            "```"
        ),
        spec={
            "fn": "lower_bound",
            "tests": [
                "assert lower_bound([1, 2, 2, 2, 5], 2) == 1",
                "assert lower_bound([1, 3, 5], 4) == 2",
                "assert lower_bound([1, 3, 5], 9) == 3",
                "assert lower_bound([], 1) == 0",
            ],
        },
    ),
    EvalItem(
        id="code_10_gcd_list",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `gcd_list(nums: list[int]) -> int` returning the greatest common divisor of a non-empty "
            "list of positive integers."
        ),
        max_tokens=160,
        reference_output=(
            "```python\n"
            "import math\n"
            "def gcd_list(nums):\n"
            "    g = nums[0]\n"
            "    for x in nums[1:]: g = math.gcd(g, x)\n"
            "    return g\n"
            "```"
        ),
        spec={
            "fn": "gcd_list",
            "tests": [
                "assert gcd_list([24, 36, 60]) == 12",
                "assert gcd_list([7, 13, 19]) == 1",
                "assert gcd_list([42]) == 42",
                "assert gcd_list([48, 180, 72]) == 12",
            ],
        },
    ),
    EvalItem(
        id="code_11_eval_rpn",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with "
            "operators '+', '-', '*', '/' where integer division truncates toward zero (like int(a/b))."
        ),
        max_tokens=220,
        reference_output=(
            "```python\n"
            "def eval_rpn(tokens):\n"
            "    st = []\n"
            "    for tok in tokens:\n"
            "        if tok in {'+','-','*','/'}:\n"
            "            b, a = st.pop(), st.pop()\n"
            "            if tok == '+': st.append(a + b)\n"
            "            elif tok == '-': st.append(a - b)\n"
            "            elif tok == '*': st.append(a * b)\n"
            "            else: st.append(int(a / b))\n"
            "        else: st.append(int(tok))\n"
            "    return st[-1]\n"
            "```"
        ),
        spec={
            "fn": "eval_rpn",
            "tests": [
                "assert eval_rpn(['2','1','+','3','*']) == 9",
                "assert eval_rpn(['4','13','5','/','+']) == 6",
                "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
            ],
        },
    ),
    EvalItem(
        id="code_12_anagram_groups",
        category="code_python",
        system=CODE_SYSTEM,
        prompt=(
            "Write `group_anagrams(words: list[str]) -> list[list[str]]` that groups anagrams together, "
            "sorts each group alphabetically, and sorts the list of groups by each group's first word."
        ),
        max_tokens=192,
        reference_output=(
            "```python\n"
            "from collections import defaultdict\n"
            "def group_anagrams(words):\n"
            "    g = defaultdict(list)\n"
            "    for w in words: g[''.join(sorted(w))].append(w)\n"
            "    return sorted([sorted(v) for v in g.values()], key=lambda x: x[0])\n"
            "```"
        ),
        spec={
            "fn": "group_anagrams",
            "tests": [
                "assert group_anagrams(['eat','tea','tan','ate','nat','bat']) == [['ate','eat','tea'],['bat'],['nat','tan']]",
                "assert group_anagrams(['a']) == [['a']]",
                "assert group_anagrams([]) == []",
            ],
        },
    ),

    # ---- 2. math_reasoning (12 items) ----
    EvalItem(
        id="math_01_dram_bw",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "A 27B ternary model occupies 5.66 GB in RAM. If a 6-core CPU sustains 20.0 GB/s of DRAM "
            "bandwidth and spends an additional 59 ms per token on non-weight overhead, what is the "
            "total latency per token in milliseconds? (Give the exact value.)"
        ),
        max_tokens=192,
        reference_output="5.66 / 20.0 = 0.283 s = 283 ms. Adding 59 ms gives 342 ms.\n#### 342",
        spec={"answer": 342.0, "tol": 1e-3},
    ),
    EvalItem(
        id="math_02_gdn_state",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "A hybrid model has 64 layers, where every 4th layer is full attention and the remaining "
            "layers are recurrent GDN layers. Each GDN layer holds a 128 x 128 x 48 float32 (4-byte) "
            "state matrix. How many MiB (1 MiB = 1048576 bytes) do all GDN state matrices take in total?"
        ),
        max_tokens=192,
        reference_output="48 GDN layers * 128 * 128 * 48 * 4 bytes = 48 * 3 MiB = 144 MiB.\n#### 144",
        spec={"answer": 144.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_03_spec_speedup",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "Baseline autoregressive decoding takes 450 ms per token. Speculative decoding drafts "
            "4 tokens in 40 ms total and verifies all 5 positions in 700 ms, accepting an average of "
            "3.7 tokens per round. What is the effective latency per accepted token in milliseconds, "
            "rounded to the nearest integer?"
        ),
        max_tokens=192,
        reference_output="Total round time = 40 + 700 = 740 ms. 740 / 3.7 = 200 ms.\n#### 200",
        spec={"answer": 200.0, "tol": 1e-3},
    ),
    EvalItem(
        id="math_04_bakery",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "A bakery bakes 14 trays of croissants in the morning, with 18 croissants per tray. "
            "They sell 3/4 of them before noon and give away 15 to staff. How many croissants remain?"
        ),
        max_tokens=192,
        reference_output="14 * 18 = 252. Sold = 189, remaining = 63 - 15 = 48.\n#### 48",
        spec={"answer": 48.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_05_trains",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "Two trains leave stations 495 km apart at the same time heading toward each other. "
            "Train A travels at 85 km/h and Train B travels at 80 km/h. How many minutes after "
            "departure do they meet?"
        ),
        max_tokens=192,
        reference_output="Combined speed = 165 km/h. Time = 495 / 165 = 3 hours = 180 minutes.\n#### 180",
        spec={"answer": 180.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_06_compound_discount",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "A laptop originally costs $1200. It receives a 25% seasonal discount, and then a "
            "10% loyalty coupon is applied to the discounted price. Finally, 8% sales tax is added. "
            "What is the final price in dollars?"
        ),
        max_tokens=192,
        reference_output="1200 * 0.75 = 900; 900 * 0.90 = 810; 810 * 1.08 = 874.8.\n#### 874.8",
        spec={"answer": 874.8, "tol": 1e-3},
    ),
    EvalItem(
        id="math_07_combinatorics",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "From a team of 8 engineers and 4 designers, how many different 4-person committees can "
            "be formed that contain exactly 3 engineers and 1 designer?"
        ),
        max_tokens=192,
        reference_output="C(8,3) * C(4,1) = 56 * 4 = 224.\n#### 224",
        spec={"answer": 224.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_08_algebra",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "The sum of three consecutive odd integers is 147. What is the largest of the three integers?"
        ),
        max_tokens=160,
        reference_output="Middle integer = 147/3 = 49, so integers are 47, 49, 51.\n#### 51",
        spec={"answer": 51.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_09_work_rate",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "Pump A can fill a tank in 6 hours and Pump B can fill the same tank in 12 hours. "
            "Working together from empty, how many hours do they take to fill the tank?"
        ),
        max_tokens=160,
        reference_output="Rate = 1/6 + 1/12 = 1/4 tank/hr -> 4 hours.\n#### 4",
        spec={"answer": 4.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_10_geometry",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "A rectangular garden has perimeter 96 meters and its length is 3 times its width. "
            "What is the area of the garden in square meters?"
        ),
        max_tokens=160,
        reference_output="2*(w + 3w) = 8w = 96 -> w = 12, l = 36, area = 432.\n#### 432",
        spec={"answer": 432.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_11_spanish_budget",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "Una tienda vende 24 cajas de cuadernos a 15 dólares cada caja y 18 paquetes de bolígrafos "
            "a 7 dólares cada paquete. Si el costo total de reposición fue de 310 dólares, ¿cuál es "
            "la ganancia neta en dólares?"
        ),
        max_tokens=192,
        reference_output="Ingresos = 24*15 + 18*7 = 360 + 126 = 486. Ganancia = 486 - 310 = 176.\n#### 176",
        spec={"answer": 176.0, "tol": 1e-6},
    ),
    EvalItem(
        id="math_12_modulo",
        category="math_reasoning",
        system=MATH_SYSTEM,
        prompt=(
            "What is the remainder when 2^10 + 3^5 is divided by 17?"
        ),
        max_tokens=192,
        reference_output="1024 + 243 = 1267. 1267 = 17 * 74 + 9.\n#### 9",
        spec={"answer": 9.0, "tol": 1e-6},
    ),

    # ---- 3. structured_json_bilingual (12 items) ----
    EvalItem(
        id="json_01_extract_server",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Extract into JSON with exact keys `host` (string), `port` (int), `tls` (bool): "
            "'Connect to api.prometheus.local on port 8443 using HTTPS.'"
        ),
        max_tokens=128,
        reference_output='{"host": "api.prometheus.local", "port": 8443, "tls": true}',
        spec={"exact": {"host": "api.prometheus.local", "port": 8443, "tls": True}},
    ),
    EvalItem(
        id="json_02_spanish_invoice",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Extrae en JSON con las claves exactas `cliente` (string), `items` (int), `total_usd` (number): "
            "'Factura para Elena Morales por 5 unidades con un importe total de 125.50 USD.'"
        ),
        max_tokens=128,
        reference_output='{"cliente": "Elena Morales", "items": 5, "total_usd": 125.5}',
        spec={"exact": {"cliente": "Elena Morales", "items": 5, "total_usd": 125.5}},
    ),
    EvalItem(
        id="json_03_sort_dedup",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Return JSON with exact keys `unique_sorted` (list of ascending unique ints) and `count` (int) "
            "for the input list [9, 2, 5, 2, 9, 1, 5]."
        ),
        max_tokens=128,
        reference_output='{"unique_sorted": [1, 2, 5, 9], "count": 4}',
        spec={"exact": {"unique_sorted": [1, 2, 5, 9], "count": 4}},
    ),
    EvalItem(
        id="json_04_sentiment",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Classify the review sentiment as one of 'positive', 'negative', or 'neutral' and return JSON "
            "with exact keys `label` (string) and `has_bug_report` (bool): "
            "'The compiler crashed with a segfault every time I enabled AVX2 flags.'"
        ),
        max_tokens=128,
        reference_output='{"label": "negative", "has_bug_report": true}',
        spec={"exact": {"label": "negative", "has_bug_report": True}},
    ),
    EvalItem(
        id="json_05_unit_convert",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Convert 2048 MiB to GiB (1 GiB = 1024 MiB) and to bytes, returning JSON with exact keys "
            "`gib` (int) and `bytes` (int)."
        ),
        max_tokens=128,
        reference_output='{"gib": 2, "bytes": 2147483648}',
        spec={"exact": {"gib": 2, "bytes": 2147483648}},
    ),
    EvalItem(
        id="json_06_spanish_dates",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Convierte la fecha '22 de noviembre de 2026' a formato ISO y devuelve JSON con claves exactas "
            "`iso` (YYYY-MM-DD), `year` (int), `month` (int), `day` (int)."
        ),
        max_tokens=128,
        reference_output='{"iso": "2026-11-22", "year": 2026, "month": 11, "day": 22}',
        spec={"exact": {"iso": "2026-11-22", "year": 2026, "month": 11, "day": 22}},
    ),
    EvalItem(
        id="json_07_hw_regime",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Given T_io = 120 ms and T_cpu = 400 ms, compute ratio = T_io / T_cpu and classify regime as "
            "'compute_bound' if ratio < 1 else 'io_bound'. Return JSON with exact keys `ratio` (number) and `regime` (string)."
        ),
        max_tokens=128,
        reference_output='{"ratio": 0.3, "regime": "compute_bound"}',
        spec={"exact": {"ratio": 0.3, "regime": "compute_bound"}},
    ),
    EvalItem(
        id="json_08_filter_table",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "From tasks [(A, 12ms), (B, 45ms), (C, 8ms), (D, 30ms)], select names with latency >= 20ms "
            "sorted alphabetically and their sum. Return JSON with exact keys `slow` (list of strings) and `sum_ms` (int)."
        ),
        max_tokens=128,
        reference_output='{"slow": ["B", "D"], "sum_ms": 75}',
        spec={"exact": {"slow": ["B", "D"], "sum_ms": 75}},
    ),
    EvalItem(
        id="json_09_sql_intent",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Parse the request 'Count active users in Chile from table accounts' into JSON with exact keys "
            "`operation` ('count'|'list'|'delete'), `table` (string), `filters` (object with `status` and `country`)."
        ),
        max_tokens=128,
        reference_output='{"operation": "count", "table": "accounts", "filters": {"status": "active", "country": "Chile"}}',
        spec={"exact": {"operation": "count", "table": "accounts", "filters": {"status": "active", "country": "Chile"}}},
    ),
    EvalItem(
        id="json_10_bitpacking",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "A PTQ1_0 block stores 128 ternary weights in 28 bytes (24 qs + 2 qh + 2 scale). "
            "Compute bits per weight (28 * 8 / 128) and return JSON with exact keys `block_bytes` (int), "
            "`weights` (int), `bpw` (number)."
        ),
        max_tokens=128,
        reference_output='{"block_bytes": 28, "weights": 128, "bpw": 1.75}',
        spec={"exact": {"block_bytes": 28, "weights": 128, "bpw": 1.75}},
    ),
    EvalItem(
        id="json_11_spanish_classify",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Clasifica los lenguajes ['Python', 'Rust', 'SQL', 'C++'] en compilados vs interpretados/consulta. "
            "Devuelve JSON con claves exactas `compiled` (lista ordenada alfabéticamente) y `other` (lista ordenada alfabéticamente)."
        ),
        max_tokens=128,
        reference_output='{"compiled": ["C++", "Rust"], "other": ["Python", "SQL"]}',
        spec={"exact": {"compiled": ["C++", "Rust"], "other": ["Python", "SQL"]}},
    ),
    EvalItem(
        id="json_12_config_merge",
        category="structured_json_bilingual",
        system=JSON_SYSTEM,
        prompt=(
            "Merge defaults {'threads': 4, 'ctx': 2048, 'mmap': true} with overrides {'threads': 6, 'mmap': false}. "
            "Return ONLY the merged JSON object with exact keys `threads`, `ctx`, `mmap`."
        ),
        max_tokens=128,
        reference_output='{"threads": 6, "ctx": 2048, "mmap": false}',
        spec={"exact": {"threads": 6, "ctx": 2048, "mmap": False}},
    ),
]


# ---------------------------------------------------------------------------
# Model-Agnostic Chat Formatters & Stop Tokens
# ---------------------------------------------------------------------------

TEMPLATE_CHOICES = ("auto", "chatml", "llama3", "gemma", "mistral", "raw")

TEMPLATE_STOP_TOKENS: Dict[str, Optional[str]] = {
    "auto": None,
    "chatml": "<|im_end|>",
    "llama3": "<|eot_id|>",
    "gemma": "<end_of_turn>",
    "mistral": "</s>",
    "raw": None,
}

KNOWN_EOT_TOKENS = ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>", "<|endoftext|>")


def format_prompt_for_template(
    item: EvalItem,
    template: str = "raw",
    prefill_no_think: bool = False,
) -> str:
    if template == "chatml":
        s = (
            f"<|im_start|>system\n{item.system}<|im_end|>\n"
            f"<|im_start|>user\n{item.prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    elif template == "llama3":
        s = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{item.system}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{item.prompt}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    elif template == "gemma":
        s = (
            f"<start_of_turn>user\n{item.system}\n\n{item.prompt}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    elif template == "mistral":
        s = f"[INST] {item.system}\n\n{item.prompt} [/INST] "
    else:  # raw / generic fallback
        s = f"System: {item.system}\n\nUser: {item.prompt}\n\nAssistant:\n"
    if prefill_no_think:
        s += "<think>\n</think>\n"
    return s


# ---------------------------------------------------------------------------
# Automated Graders
# ---------------------------------------------------------------------------

def strip_thinking_blocks(text: str) -> str:
    # Strip optional chain-of-thought tags (Qwen, DeepSeek-R1, etc.) and common EOT markers
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for tok in KNOWN_EOT_TOKENS:
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip()


def extract_python_code(text: str) -> str:
    text = strip_thinking_blocks(text)
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: start from first def / import / from
    m2 = re.search(r"^(?:from\s+\w+|import\s+\w+|def\s+\w+)", text, flags=re.MULTILINE)
    if m2:
        return text[m2.start():].strip()
    return text.strip()


def grade_code_python(raw: str, spec: Dict[str, Any]) -> Tuple[bool, str]:
    code = extract_python_code(raw)
    if not code:
        return False, "empty_code"
    test_script = code + "\n\n" + "\n".join(spec["tests"]) + "\nprint('__ALL_TESTS_PASSED__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(test_script)
        tmp_path = tf.name
    try:
        res = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if res.returncode == 0 and "__ALL_TESTS_PASSED__" in res.stdout:
            return True, "ok"
        err = (res.stderr or res.stdout).strip().splitlines()
        return False, f"rc={res.returncode}: {err[-1] if err else 'no_output'}"
    except subprocess.TimeoutExpired:
        return False, "timeout_3s"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def grade_math_reasoning(raw: str, spec: Dict[str, Any]) -> Tuple[bool, str]:
    text = strip_thinking_blocks(raw)
    target = float(spec["answer"])
    tol = float(spec.get("tol", 1e-3))

    # Prefer explicit `#### <num>` tag
    m = re.search(r"####\s*\$?\s*([-+]?\d+(?:,\d{3})*(?:\.\d+)?)", text)
    if m:
        val = float(m.group(1).replace(",", ""))
        ok = math.isclose(val, target, rel_tol=0.0, abs_tol=tol)
        return ok, f"extracted={val} expected={target}"

    # Fallback: last number in response
    nums = re.findall(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not nums:
        return False, "no_number_found"
    val = float(nums[-1].replace(",", ""))
    ok = math.isclose(val, target, rel_tol=0.0, abs_tol=tol)
    return ok, f"fallback_last={val} expected={target}"


def extract_json_object(text: str) -> Optional[Any]:
    text = strip_thinking_blocks(text)
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(b, bool):
        return isinstance(a, bool) and a == b
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            return False
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(b, dict):
        if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
            return False
        return all(_json_equal(a[k], b[k]) for k in b)
    if isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b):
            return False
        return all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def grade_json_bilingual(raw: str, spec: Dict[str, Any]) -> Tuple[bool, str]:
    obj = extract_json_object(raw)
    if obj is None:
        return False, "invalid_json"
    expected = spec["exact"]
    if _json_equal(obj, expected):
        return True, "ok"
    return False, f"mismatch got={obj!r} expected={expected!r}"


GRADERS: Dict[str, Callable[[str, Dict[str, Any]], Tuple[bool, str]]] = {
    "code_python": grade_code_python,
    "math_reasoning": grade_math_reasoning,
    "structured_json_bilingual": grade_json_bilingual,
}


# ---------------------------------------------------------------------------
# Model-Agnostic Inference Runners (OpenAI-compatible llama-server OR CLI)
# ---------------------------------------------------------------------------

def run_server_item(
    server_url: str,
    item: EvalItem,
    model_name: str,
    disable_thinking: bool,
) -> Tuple[str, float, int]:
    """Call OpenAI-compatible /v1/chat/completions (uses GGUF's native chat template automatically)."""
    url = server_url.rstrip("/") + "/v1/chat/completions"
    payload: Dict[str, Any] = {
        "messages": [
            {"role": "system", "content": item.system},
            {"role": "user", "content": item.prompt},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": item.max_tokens,
    }
    if model_name:
        payload["model"] = model_name
    if disable_thinking:
        # Supported by llama-server Jinja chat templates (no-op for models without thinking)
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"server request failed ({url}): {exc}") from exc
    elapsed_s = time.perf_counter() - t0
    content = body["choices"][0]["message"].get("content", "")
    return content, elapsed_s, 0


def run_llama_cli_item(
    binary: str,
    model: str,
    item: EvalItem,
    threads: int,
    ctx_size: int,
    chat_template: str,
    prefill_no_think: bool,
    extra_args: List[str],
) -> Tuple[str, float, int]:
    if chat_template == "auto":
        # Model-agnostic native GGUF template via llama-cli (--system-prompt + -p + --single-turn)
        cmd = [
            binary,
            "-m", model,
            "-t", str(threads),
            "-c", str(ctx_size),
            "--temp", "0",
            "--seed", "42",
            "-n", str(item.max_tokens),
            "--no-display-prompt",
            "--single-turn",
            "-sys", item.system,
            "-p", item.prompt,
        ] + extra_args
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        elapsed_s = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"llama binary rc={res.returncode}: {res.stderr[-500:]}")
        return res.stdout, elapsed_s, res.returncode

    # Explicit template preset for raw completion binaries (llama-completion / llama-cli -no-cnv)
    prompt_text = format_prompt_for_template(item, template=chat_template, prefill_no_think=prefill_no_think)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as pf:
        pf.write(prompt_text)
        prompt_path = pf.name
    try:
        cmd = [
            binary,
            "-m", model,
            "-t", str(threads),
            "-c", str(ctx_size),
            "--temp", "0",
            "--seed", "42",
            "-n", str(item.max_tokens),
            "--no-display-prompt",
            "-f", prompt_path,
        ]
        stop_tok = TEMPLATE_STOP_TOKENS.get(chat_template)
        if stop_tok:
            cmd.extend(["-r", stop_tok])
        cmd.extend(extra_args)
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        elapsed_s = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"llama binary rc={res.returncode}: {res.stderr[-500:]}")
        return res.stdout, elapsed_s, res.returncode
    finally:
        try:
            os.unlink(prompt_path)
        except OSError:
            pass


def compare_reports(path_a: str, path_b: str) -> int:
    a = json.loads(Path(path_a).read_text(encoding="utf-8"))
    b = json.loads(Path(path_b).read_text(encoding="utf-8"))
    ra = {r["id"]: r for r in a["results"]}
    rb = {r["id"]: r for r in b["results"]}
    common = sorted(set(ra) & set(rb))
    both_pass = both_fail = a_only = b_only = 0
    for iid in common:
        pa, pb = ra[iid]["passed"], rb[iid]["passed"]
        if pa and pb: both_pass += 1
        elif not pa and not pb: both_fail += 1
        elif pa and not pb: a_only += 1
        else: b_only += 1
    print(f"=== Paired Comparison ({len(common)} items) ===")
    print(f"A: {path_a} -> {a['summary']['passed']}/{a['summary']['total']} ({a['summary']['accuracy_pct']:.2f}%)")
    print(f"B: {path_b} -> {b['summary']['passed']}/{b['summary']['total']} ({b['summary']['accuracy_pct']:.2f}%)")
    print(f"Agreement: both_pass={both_pass}, both_fail={both_fail}, A_only={a_only}, B_only={b_only}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Prometheus Model-Agnostic 36-Item Quality Harness")
    ap.add_argument("--dry-run", action="store_true", help="Self-test all 36 graders & all templates offline")
    ap.add_argument("--server-url", type=str, default="", help="OpenAI-compatible llama-server base URL (model-agnostic, recommended)")
    ap.add_argument("--binary", type=str, default="", help="Path to llama-cli or llama-completion binary")
    ap.add_argument("--model", type=str, default="", help="Path to GGUF model (or model name for --server-url)")
    ap.add_argument("--chat-template", choices=TEMPLATE_CHOICES, default="auto",
                    help="Prompt template for CLI mode: 'auto' uses GGUF native template (default)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--ctx-size", type=int, default=2048)
    ap.add_argument("--disable-thinking", action="store_true",
                    help="Optional: pass enable_thinking=false (server) or prefill empty <think></think> (explicit CLI template)")
    ap.add_argument("--categories", type=str, default="all", help="Comma-separated categories or 'all'")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of items (0 = all 36)")
    ap.add_argument("--out", type=str, default="", help="Write JSON report to this path")
    ap.add_argument("--compare", nargs=2, metavar=("REPORT_A", "REPORT_B"), help="Compare two JSON reports")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra flag forwarded to llama binary")
    ap.add_argument(
        "--allow-exec",
        action="store_true",
        help="Explicitly allow executing untrusted model-generated Python code (run inside an isolated VM/container)",
    )
    args = ap.parse_args()

    if args.compare:
        return compare_reports(args.compare[0], args.compare[1])

    cats = None if args.categories == "all" else set(c.strip() for c in args.categories.split(","))
    selected = [it for it in ITEMS if cats is None or it.category in cats]
    if args.limit > 0:
        selected = selected[: args.limit]

    if not args.dry_run and not args.server_url and (not args.binary or not args.model):
        ap.error("Provide --dry-run, OR --server-url <url>, OR both --binary and --model")

    needs_code_exec = any(it.category == "code_python" for it in selected)
    if not args.dry_run and needs_code_exec and not args.allow_exec:
        print(
            "ERROR: Evaluating 'code_python' executes model-generated Python without a filesystem/network sandbox.\n"
            "Run inside an isolated VM/container and pass --allow-exec, or exclude code_python via --categories math_reasoning,structured_json_bilingual.",
            file=sys.stderr,
        )
        return 2

    results = []
    by_cat: Dict[str, List[bool]] = {}
    t_all0 = time.perf_counter()

    for idx, it in enumerate(selected, 1):
        if args.dry_run:
            # Verify all template presets format cleanly without error
            for tmpl in ("chatml", "llama3", "gemma", "mistral", "raw"):
                _ = format_prompt_for_template(it, template=tmpl, prefill_no_think=args.disable_thinking)
            raw_out = it.reference_output
            elapsed_s = 0.0
        elif args.server_url:
            raw_out, elapsed_s, _ = run_server_item(
                args.server_url,
                it,
                model_name=args.model,
                disable_thinking=args.disable_thinking,
            )
        else:
            raw_out, elapsed_s, _ = run_llama_cli_item(
                args.binary,
                args.model,
                it,
                threads=args.threads,
                ctx_size=args.ctx_size,
                chat_template=args.chat_template,
                prefill_no_think=args.disable_thinking,
                extra_args=args.extra_arg,
            )
        passed, detail = GRADERS[it.category](raw_out, it.spec)
        by_cat.setdefault(it.category, []).append(passed)
        results.append(
            {
                "id": it.id,
                "category": it.category,
                "passed": passed,
                "detail": detail,
                "elapsed_s": round(elapsed_s, 3),
                "raw_output": raw_out,
            }
        )
        status = "PASS" if passed else "FAIL"
        print(f"[{idx:02d}/{len(selected):02d}] {status} {it.id:<28s} ({it.category}) {elapsed_s:6.2f}s  {detail}")

    total = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    cat_summary = {
        cat: {
            "passed": sum(vals),
            "total": len(vals),
            "accuracy_pct": round(100.0 * sum(vals) / len(vals), 2),
        }
        for cat, vals in sorted(by_cat.items())
    }
    mode = "dry_run_self_test" if args.dry_run else ("server_openai_chat" if args.server_url else f"cli_{args.chat_template}")
    report = {
        "harness": "prometheus_model_agnostic_quality_v1",
        "mode": mode,
        "server_url": args.server_url,
        "binary": args.binary,
        "model": args.model,
        "chat_template": "gguf_native_server" if args.server_url else args.chat_template,
        "threads": args.threads,
        "disable_thinking": args.disable_thinking,
        "elapsed_total_s": round(time.perf_counter() - t_all0, 3),
        "summary": {
            "passed": n_pass,
            "total": total,
            "accuracy_pct": round(100.0 * n_pass / max(1, total), 2),
            "by_category": cat_summary,
        },
        "results": results,
    }
    print(f"\nSUMMARY: {n_pass}/{total} ({report['summary']['accuracy_pct']:.2f}%) in {report['elapsed_total_s']:.2f}s")
    for cat, st in cat_summary.items():
        print(f"  - {cat:<26s}: {st['passed']:2d}/{st['total']:2d} ({st['accuracy_pct']:6.2f}%)")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {out_p}")

    return 0 if (not args.dry_run or n_pass == total) else 1


if __name__ == "__main__":
    sys.exit(main())
