from __future__ import annotations
from dataclasses import dataclass
from typing import List, Protocol
import math

class LLMClient(Protocol):
    def generate(self, prompt: str) -> str: ...

@dataclass
class Options:
    length: str        # concise / moderate / detailed
    tone: str          # conversational / neutral / formal
    complexity: str    # simplified / balanced / sophisticated
    fmt: str           # bullet / paragraph / keyword
    extras: List[str]  # questions / entities / debates

def chunk_text(text: str, max_chars: int = 4000) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i:i+max_chars])
        i += max_chars
    return chunks

def build_map_prompt(chunk: str, opt: Options) -> str:
    extras_txt = ", ".join(opt.extras) if opt.extras else "none"
    return f"""你是一個課堂筆記助手。請根據偏好，為以下逐字稿片段生成筆記。

偏好：
- 長度：{opt.length}
- 語氣：{opt.tone}
- 複雜度：{opt.complexity}
- 格式：{opt.fmt}
- 額外抽取：{extras_txt}

規則：
1) 只根據內容整理，不要編造。
2) 用清楚結構輸出。
3) 若 extras 包含 questions：列出 3-5 個「可能考點/容易混淆」問題。

逐字稿片段：
\"\"\"{chunk}\"\"\"
"""

def build_reduce_prompt(part_summaries: List[str], opt: Options) -> str:
    extras_txt = ", ".join(opt.extras) if opt.extras else "none"
    joined = "\n\n".join(f"[PART {i+1}]\n{s}" for i, s in enumerate(part_summaries))
    return f"""你將收到多段「課堂筆記片段摘要」。請合併成一份完整課堂筆記。

偏好（保持一致）：
- 長度：{opt.length}
- 語氣：{opt.tone}
- 複雜度：{opt.complexity}
- 格式：{opt.fmt}
- 額外抽取：{extras_txt}

要求：
- 去重、合併同義內容、順序合理
- 不要加入不存在的新資訊
- 若片段間矛盾，請列出「可能矛盾點」

片段摘要：
{joined}
"""

def summarize(text: str, opt: Options, llm: LLMClient, max_chars: int = 4000):
    chunks = chunk_text(text, max_chars=max_chars)

    part_summaries = []
    for c in chunks:
        part = llm.generate(build_map_prompt(c, opt))
        part_summaries.append(part)

    final_note = llm.generate(build_reduce_prompt(part_summaries, opt))
    return chunks, part_summaries, final_note

# ===== 兩個 LLM 範例：先用 Dummy，確定整個流程能跑 =====
class DummyLLM:
    def generate(self, prompt: str) -> str:
        # 用來先把 UI / 流程跑通
        return "（DummyLLM：這裡會是模型輸出。你已成功串好流程！）"
