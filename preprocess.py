import re

_TS = re.compile(r"\[\d{1,2}:\d{2}(?::\d{2})?\]")       # [00:08:47] or [8:47]
_BRACKET = re.compile(r"\[(?:laughter|crosstalk|music|applause|noise).*?\]", re.I)

def preprocess_transcript(text: str) -> str:
    """
    Remove common timestamp / stage cues. Keep it simple & robust for MVP.
    """
    text = text.replace("\r\n", "\n")
    text = _TS.sub("", text)
    text = _BRACKET.sub("", text)
    # collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()
