import re
from pathlib import Path
import streamlit as st
import fitz  # pip install pymupdf


def highlight_html(text, query):
    """在片段里把问题关键词标黄"""
    words = [w for w in re.split(r"[，。、；：\s（）()《》“”\"'·]+", query) if len(w) >= 2]
    words = sorted(set(words), key=len, reverse=True)   # 长词先替换，避免嵌套出错
    for w in words:
        text = text.replace(w, f"<mark>{w}</mark>")
    return text.replace("\n", "<br>")


def pick_keywords(query, chunk_text, max_items=4):
    """挑几个短词去 PDF 里搜，太长搜不到"""
    cands = []
    for w in re.split(r"[，。、；：\s（）()]+", query):
        if 2 <= len(w) <= 15 and w in chunk_text:
            cands.append(w)
    for s in re.split(r"[。；\n]", chunk_text):
        s = s.strip()
        if 8 <= len(s) <= 15:
            cands.append(s)
            break
    cands.append(chunk_text.strip()[:12])
    return [c for c in cands if c][:max_items]


def render_page_with_highlight(pdf_path, page_no, keywords, dpi=120):
    """把 PDF 某页渲染成图，并在命中文字上画黄框"""
    if not Path(pdf_path).exists():
        return None, 0
    doc = fitz.open(pdf_path)
    if page_no < 0 or page_no >= doc.page_count:
        return None, 0
    page = doc[page_no]
    hits = 0
    for kw in keywords:
        for r in page.search_for(kw):
            page.draw_rect(r, color=(1, 0.75, 0), fill=(1, 0.95, 0.4),
                           fill_opacity=0.45, width=0)
            hits += 1
    pix = page.get_pixmap(dpi=dpi)
    return pix.tobytes("png"), hits


def render_results(question, results, pdf_dir="./data/swufe_pdf"):
    """results 来自 db.similarity_search_with_score(question, k=4)"""
    if not results:
        st.warning("知识库里没有检索到相关内容")
        return

    for i, (doc, score) in enumerate(results, 1):
        name = Path(doc.metadata.get("source", "")).name
        page = int(doc.metadata.get("page", 0))

        st.markdown(
            f"**{i}. {name} · 第 {page + 1} 页**　"
            f"<span style='color:#888;font-size:14px'>距离 {score:.3f}（越小越相近）</span>",
            unsafe_allow_html=True,
        )
        st.markdown(highlight_html(doc.page_content, question), unsafe_allow_html=True)

        key = f"show_pdf_{i}_{abs(hash(doc.page_content)) % 99999}"
        if st.button("查看原文对应位置", key=f"btn_{key}"):
            st.session_state[key] = True
        if st.session_state.get(key):
            png, hits = render_page_with_highlight(
                Path(pdf_dir) / name, page, pick_keywords(question, doc.page_content)
            )
            if png is None:
                st.error(f"没找到文件：{name}，确认它还在 {pdf_dir} 里")
            else:
                tip = "黄框为命中位置" if hits else "这页没定位到关键词，可能是扫描版 PDF"
                st.image(png, caption=f"第 {page + 1} 页原文（{tip}）")
        st.divider()
