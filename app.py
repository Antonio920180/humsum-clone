import streamlit as st
from io import BytesIO

from preprocess import preprocess_transcript
from summarizer import Options, summarize, GeminiLLM, DummyLLM


st.set_page_config(page_title="HumSum-style 筆記生成器", layout="wide")
st.title("HumSum-style 課堂逐字稿筆記生成器（檔案上傳版）")

# ---- Sidebar options ----
with st.sidebar:
    st.header("摘要選項")

    length = st.selectbox("長度", ["concise", "moderate", "detailed"], index=1)
    tone = st.selectbox("語氣", ["conversational", "neutral", "formal"], index=1)
    complexity = st.selectbox("複雜度", ["simplified", "balanced", "sophisticated"], index=1)
    fmt = st.selectbox("格式", ["bullet", "paragraph", "keyword"], index=0)
    extras = st.multiselect("加分功能", ["questions", "entities", "debates"])
    max_chars = st.slider("切片大小（字元）", 1500, 8000, 4000, step=500)

    st.divider()
    st.subheader("Gemini 設定（可選）")
    user_key = st.text_input("Gemini API Key（不會顯示）", type="password")
    model = st.text_input("Model（可留空）", value="gemini-1.5-flash")


def get_secret(key_name: str):
    try:
        return st.secrets.get(key_name)  # type: ignore
    except Exception:
        return None


def load_text_from_upload(uploaded_file) -> str:
    """
    Support: .txt / .docx / .pdf
    Note: scanned PDFs (image-only) won't extract text with pypdf.
    """
    if uploaded_file is None:
        return ""

    name = uploaded_file.name.lower()
    data = uploaded_file.read()

    if name.endswith(".txt"):
        # try utf-8 first, fallback to cp950/big5
        for enc in ("utf-8", "utf-8-sig", "cp950", "big5"):
            try:
                return data.decode(enc)
            except Exception:
                pass
        return data.decode("utf-8", errors="ignore")

    if name.endswith(".docx"):
        import docx
        doc = docx.Document(BytesIO(data))
        return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(BytesIO(data))
        pages = []
        for p in reader.pages:
            t = p.extract_text() or ""
            if t.strip():
                pages.append(t)
        return "\n".join(pages)

    return ""


# ---- UI: upload or paste ----
st.subheader("輸入逐字稿")
uploaded = st.file_uploader("上傳逐字稿檔案（txt / docx / pdf）", type=["txt", "docx", "pdf"])

tab1, tab2 = st.tabs(["用檔案上傳", "直接貼文字"])
with tab1:
    if uploaded:
        text = load_text_from_upload(uploaded)
        if not text.strip():
            st.warning("讀不到文字（若是掃描型 PDF，pypdf 取不到文字是正常的）。")
        else:
            st.success(f"已讀取：{uploaded.name}（{len(text)} 字）")
            st.text_area("預覽（可編輯）", value=text, height=220, key="text_from_file")
    else:
        st.info("請先上傳檔案。")

with tab2:
    st.text_area("貼上課堂逐字稿", height=280, key="text_from_paste")

colA, colB = st.columns([1, 1])
with colA:
    do_pre = st.checkbox("先做前處理（去時間戳/括號動作）", value=True)
with colB:
    show_parts = st.checkbox("顯示每段 map 結果", value=True)

# Decide which text to use
text_input = ""
if uploaded and st.session_state.get("text_from_file"):
    text_input = st.session_state["text_from_file"]
elif st.session_state.get("text_from_paste"):
    text_input = st.session_state["text_from_paste"]

# ---- Run ----
if st.button("產生筆記", type="primary"):
    if not text_input.strip():
        st.warning("請先上傳檔案或貼上逐字稿")
        st.stop()

    cleaned = preprocess_transcript(text_input) if do_pre else text_input

    opt = Options(
        length=length,
        tone=tone,
        complexity=complexity,
        fmt=fmt,
        extras=extras,
    )

    secret_key = get_secret("GEMINI_API_KEY")
    secret_model = get_secret("GEMINI_MODEL")

    api_key = user_key or secret_key
    use_model = (model.strip() if model.strip() else None) or secret_model or "gemini-1.5-flash"

    try:
        llm = GeminiLLM(api_key=api_key, model=use_model)
    except Exception as e:
        st.error(f"Gemini 尚未可用：{e}")
        llm = DummyLLM()

    with st.spinner("生成中…"):
        chunks, parts, final_note = summarize(cleaned, opt, llm, max_chars=max_chars)

    st.success(f"完成！共切成 {len(chunks)} 段。")

    st.subheader("最終筆記（reduce）")
    st.write(final_note if final_note else "（沒有輸出，請檢查 key/模型或逐字稿內容）")

    if show_parts:
        st.subheader("每段摘要（map outputs）")
        for i, p in enumerate(parts, 1):
            st.markdown(f"### Part {i}")
            st.write(p)

    with st.expander("查看清理後逐字稿"):
        st.text(cleaned)

