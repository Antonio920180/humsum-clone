from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol, Optional
import re

# ========= LLM interface =========
class LLMClient(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass
class Options:
    length: str        # concise / moderate / detailed
    tone: str          # conversational / neutral / formal
    complexity: str    # simplified / balanced / sophisticated
    fmt: str           # bullet / paragraph / keyword
    extras: List[str]  # questions / entities / debates


# ========= Gemini LLM =========
class GeminiLLM:
    """
    Gemini LLM wrapper using google-genai SDK.
    - api_key can be passed explicitly (recommended for Streamlit: from st.secrets or sidebar input)
    - or read from environment variables: GEMINI_API_KEY / GOOGLE_API_KEY
    """
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        # Lazy import so the app doesn't crash before requirements are installed
        from google import genai  # type: ignore

        key = api_key or _get_env("GEMINI_API_KEY") or _get_env("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "Gemini API key not found. Set GEMINI_API_KEY (Streamlit Secrets/env) or input it in sidebar."
            )

        self.client = genai.Client(api_key=key)
        self.model = model or _get_env("GEMINI_MODEL") or "gemini-1.5-flash"

    def generate(self, prompt: str) -> str:
        # Minimal robust call
        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        text = getattr(resp, "text", None)
        return (text or "").strip()


def _get_env(name: str) -> Optional[str]:
    import os
    v = os.getenv(name)
    return v if v and v.strip() else None


# ========= Chunking + Prompts =========
def chunk_text(text: str, max_chars: int = 4000) -> List[str]:
    """
    Simple chunking by character count (works fine for MVP).
    """
    text = (text or "").strip()
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    i = 0
    while i < len(text):
        chunks.append(text[i : i + max_chars])
        i += max_chars
    return chunks


def build_map_prompt(chunk: str, opt: Options) -> str:
    extras_txt = ", ".join(opt.extras) if opt.extras else "none"

    # 讓輸出更「像筆記」且可控
    return f"""你是一個課堂筆記助手。請根據偏好，為以下逐字稿片段生成摘要筆記。

偏好：
- 長度：{opt.length}（concise=很短，moderate=適中，detailed=更完整）
- 語氣：{opt.tone}（conversational/neutral/formal）
- 複雜度：{opt.complexity}（simplified/balanced/sophisticated）
- 格式：{opt.fmt}（bullet/paragraph/keyword）
- 額外功能：{extras_txt}

要求：
1) 只能根據文本整理，不要編造。
2) 若有重點名詞/定義/公式，請保留。
3) 若 extras 包含 questions：列出 3–5 個「可能考點/容易混淆」問題。
4) 若 extras 包含 entities：列出 8–15 個關鍵名詞/術語（用逗號分隔）。
5) 若 extras 包含 debates：列出可能的爭點/不同觀點（若文本沒有就寫無）。

逐字稿片段：
\"\"\"{chunk}\"\"\"
"""


def build_reduce_prompt(part_summaries: List[str], opt: Options) -> str:
    extras_txt = ", ".join(opt.extras) if opt.extras else "none"
    joined = "\n\n".join(f"[PART {i+1}]\n{s}" for i, s in enumerate(part_summaries))

    return f"""你將收到多段「課堂筆記片段摘要」。請合併成一份完整課堂筆記（去重、合併同義內容、順序合理）。

偏好（保持一致）：
- 長度：{opt.length}
- 語氣：{opt.tone}
- 複雜度：{opt.complexity}
- 格式：{opt.fmt}
- 額外功能：{extras_txt}

要求：
- 不要加入不存在的新資訊
- 重要概念請保留條理（可分小節）
- 若片段間有矛盾或不一致，請列出「可能矛盾點」

片段摘要：
{joined}
"""


# ========= Summarize (Map -> Reduce) =========
def summarize(text: str, opt: Options, llm: LLMClient, max_chars: int = 4000):
    """
    Returns:
      chunks: original chunks
      part_summaries: map stage outputs
      final_note: reduce stage output
    """
    chunks = chunk_text(text, max_chars=max_chars)
    if not chunks:
        return [], [], ""

    part_summaries: List[str] = []
    for c in chunks:
        part = llm.generate(build_map_prompt(c, opt))
        part_summaries.append(part)

    final_note = llm.generate(build_reduce_prompt(part_summaries, opt))
    return chunks, part_summaries, final_note


# ========= Optional: Dummy fallback =========
class DummyLLM:
    def generate(self, prompt: str) -> str:
        return "（DummyLLM：這裡會是模型輸出。請設定 Gemini API key 後即可生成真正摘要。）"
