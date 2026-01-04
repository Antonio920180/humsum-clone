import streamlit as st

from preprocess import preprocess_transcript
from summarizer import Options, summarize, GeminiLLM, DummyLLM


st.set_page_config(page_title="HumSum-style 筆記生成器", layout="wide")
st.title("HumSum-style 課堂逐字稿筆記生成器（先做出來版）")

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

    # 1) If user inputs key here, it overrides everything else
    user_key = st.text_input("Gemini API Key（不會顯示）", type="password")

    # Model selection (optional)
    model = st.text_input("Model（可留空）", value="gemini-1.5-flash")

    st.caption("建議：正式部署用 Secrets/環境變數；Demo 可用此欄位直接貼 key。")


# ---- Main input ----
text = st.text_area("貼上課堂逐字稿", height=280, placeholder="把逐字稿貼在這裡…")

colA, colB = st.columns([1, 1])
with colA:
    do_pre = st.checkbox("先做前處理（去時間戳/括號動作）", value=True)
with colB:
    show_parts = st.checkbox("顯示每段 map 結果", value=True)

# ---- Helper: get key from secrets (if exists) ----
def get_secret(key_name: str):
    try:
        return st.secrets.get(key_name)  # type: ignore
    except Exception:
        return None

secret_key = get_secret("GEMINI_API_KEY")
secret_model = get_secret("GEMINI_MODEL")


# ---- Run ----
if st.button("產生筆記", type="primary"):
    if not text.strip():
        st.warning("請先貼上逐字稿")
        st.stop()

    cleaned = preprocess_transcript(text) if do_pre else text

    opt = Options(
        length=length,
        tone=tone,
        complexity=complexity,
        fmt=fmt,
        extras=extras,
    )

    # Pick API key priority:
    # 1) sidebar input
    # 2) Streamlit secrets
    # 3) environment variables (GeminiLLM will try GEMINI_API_KEY)
    api_key = user_key or secret_key
    use_model = (model.strip() if model.strip() else None) or secret_model or "gemini-1.5-flash"

    try:
        llm = GeminiLLM(api_key=api_key, model=use_model)
    except Exception as e:
        # Fallback to dummy so UI still works
        st.error(f"Gemini 尚未可用：{e}")
        st.info("你可以：\n- 在 sidebar 貼上 Gemini API key（password 欄位）\n- 或在 Streamlit Secrets 設定 GEMINI_API_KEY\n")
        llm = DummyLLM()

    with st.spinner("生成中…"):
        chunks, parts, final_note = summarize(cleaned, opt, llm, max_chars=max_chars)

    if not chunks:
        st.warning("沒有可處理的內容（可能是空白或前處理後剩太少）。")
        st.stop()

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
