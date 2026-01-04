import streamlit as st
from preprocess import preprocess_transcript
from summarizer import Options, summarize, DummyLLM

st.set_page_config(page_title="HumSum-style 課堂筆記", layout="wide")
st.title("HumSum-style 課堂逐字稿筆記生成器（先做出來版）")

with st.sidebar:
    st.header("摘要選項")
    length = st.selectbox("長度", ["concise", "moderate", "detailed"], index=1)
    tone = st.selectbox("語氣", ["conversational", "neutral", "formal"], index=1)
    complexity = st.selectbox("複雜度", ["simplified", "balanced", "sophisticated"], index=1)
    fmt = st.selectbox("格式", ["bullet", "paragraph", "keyword"], index=0)
    extras = st.multiselect("加分功能", ["questions", "entities", "debates"])
    max_chars = st.slider("切片大小（字元）", 1500, 8000, 4000, step=500)

text = st.text_area("貼上課堂逐字稿", height=280, placeholder="把逐字稿貼在這裡…")

colA, colB = st.columns([1,1])
with colA:
    do_pre = st.checkbox("先做前處理（去時間戳/括號動作）", value=True)
with colB:
    show_parts = st.checkbox("顯示每段 map 結果", value=True)

if st.button("產生筆記", type="primary") and text.strip():
    cleaned = preprocess_transcript(text) if do_pre else text
    opt = Options(length=length, tone=tone, complexity=complexity, fmt=fmt, extras=extras)

    llm = DummyLLM()  # 先用 Dummy；下一步你再換成真的 LLM
    chunks, parts, final_note = summarize(cleaned, opt, llm, max_chars=max_chars)

    st.success(f"完成！共切成 {len(chunks)} 段。")

    st.subheader("最終筆記（reduce）")
    st.write(final_note)

    if show_parts:
        st.subheader("每段摘要（map outputs）")
        for i, p in enumerate(parts, 1):
            st.markdown(f"### Part {i}")
            st.write(p)

    with st.expander("查看清理後逐字稿"):
        st.text(cleaned)
