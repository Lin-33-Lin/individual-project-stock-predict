"""校园 FAQ 智能问答小助手 · Streamlit 主程序

运行：streamlit run app.py
五个页签：问答（3.1/3.4）、培养方案分析（数据分析与可视化）、评估看板（第4章）、知识库（F1/第5章）、说明。

本版改动：
1. 回答依据支持「片段内关键词高亮」+「查看原文对应位置」（PDF 页渲染 + 黄框定位）；
2. 侧边栏接口设置上移到 get_generator() 之前，填了 API Key 立即生效；
3. 新增「培养方案分析」页签：PDF 表格提取 → 清洗 → 统计 → 可视化；
4. 培养方案 PDF 单独放 data/plans，不进问答索引（避免云端 1GB 内存被撑爆）；
5. pymupdf 新旧两代 import 都兼容；
6. 页签顺序：问答 / 培养方案分析 / 评估看板 / 知识库 / 说明；
7. 评估页的判定口径文字改为读取 src/evaluation.py 的真实阈值，阈值和是否校验来源文档都由代码决定，不再写死。
需要额外安装：pip install pymupdf plotly
"""


from __future__ import annotations

import html as _html
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

try:
    import pymupdf as fitz  # 新版 PyMuPDF（2.x）推荐写法
except ImportError:
    try:
        import fitz  # 旧版 PyMuPDF（1.x）
    except ImportError:  # 没装也不影响主流程，只是没有原文页定位和表格分析
        fitz = None

from src import charts
from src.config import EVAL_DIR, KNOW_DIR, Settings, ensure_dirs, load_settings
from src.evaluation import (
    CHECK_DOC_HIT,
    KEYWORD_HIT_MIN,
    SIM_THRESHOLD,
    TARGETS,
    radar_data,
    run_eval,
    summarize,
)
from src.kb import KnowledgeBase, files_signature
from src.llm import ollama_available, resolve_generator
from src.logstore import LOG_PATH, analyze_logs, append_log, load_logs, update_feedback
from src.rag import answer_question

st.set_page_config(
    page_title="校园 FAQ 智能问答小助手",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_dirs()

# 培养方案单独目录：data/plans，不进问答知识库、不参与向量索引
PLAN_DIR = KNOW_DIR.parent / "plans"
PLAN_DIR.mkdir(parents=True, exist_ok=True)

EXAMPLES = [
    "考试不及格可以补考几次？",
    "申请转专业需要满足什么条件？",
    "国家助学金的申请条件是什么？",
    "本科生每学期最多修多少学分？",
]

GEN_LABELS = {
    "自动（有 Key 用 API，本地有 Ollama 用 Ollama）": "auto",
    "检索直出（不调用大模型，零成本零幻觉）": "extractive",
    "本地 Ollama": "ollama",
    "云端 API（OpenAI 兼容）": "api",
}
GEN_REVERSE = {v: k for k, v in GEN_LABELS.items()}


# ---------------------------------------------------------------- 原文定位工具
_SPLIT_RE = re.compile(r"[，。、；：？！\s（）()《》“”\"'·,.;:?!\[\]/]+")


def _terms(question: str, section: str = "") -> list[str]:
    """从问题和引用小节标题里挑关键词（短词更容易在 PDF 里搜到）"""
    out: list[str] = []
    if section and 2 <= len(section) <= 15:
        out.append(section)
    for w in _SPLIT_RE.split(f"{question} {section}"):
        w = w.strip()
        if 2 <= len(w) <= 15:
            out.append(w)
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq[:8]


def _mark_html(text: str, terms: list[str]) -> str:
    """第 2 级：片段内关键词标黄"""
    safe = _html.escape(text)
    for t in sorted(terms, key=len, reverse=True):
        et = _html.escape(t)
        if et and et in safe:
            safe = safe.replace(et, f"<mark>{et}</mark>")
    return safe.replace("\n", "<br>")


def _pdf_path(doc_name: str) -> Path | None:
    """知识库和培养方案两个目录都找一遍"""
    for base in (KNOW_DIR, PLAN_DIR):
        p = base / doc_name
        if p.exists():
            return p
    return None


def _highlight_pdf(pdf_path: Path, terms: list[str], dpi: int = 110):
    """第 3 级：找到命中页，渲染成图并画黄框"""
    doc = fitz.open(pdf_path)
    page_no = None
    for pno in range(doc.page_count):
        page = doc[pno]
        for t in terms:
            variants = [t]
            if len(t) > 6:
                variants.append(t[:6])
            if len(t) > 4:
                variants.append(t[:4])
            if any(len(v) >= 2 and page.search_for(v) for v in variants):
                page_no = pno
                break
        if page_no is not None:
            break

    if page_no is None:
        doc.close()
        return None, None, 0

    page = doc[page_no]
    hits = 0
    for t in terms:
        variants = {t}
        if len(t) > 6:
            variants.add(t[:6])
        if len(t) > 4:
            variants.add(t[:4])
        for v in variants:
            if len(v) < 2:
                continue
            for rect in page.search_for(v):
                page.draw_rect(
                    rect,
                    color=(1, 0.75, 0),
                    fill=(1, 0.95, 0.4),
                    fill_opacity=0.45,
                    width=0,
                )
                hits += 1
    png = page.get_pixmap(dpi=dpi).tobytes("png")
    doc.close()
    return png, page_no, hits


# ---------------------------------------------------------------- 培养方案：表格提取与清洗
def list_pdfs(root: Path) -> list[Path]:
    """递归列出目录下的 PDF（支持学院子文件夹）"""
    if not root.exists():
        return []
    return sorted(root.rglob("*.pdf"))


def extract_pdf_tables(pdf_path: Path) -> list[tuple[int, pd.DataFrame]]:
    """从 PDF 提取所有表格，返回 [(页码, DataFrame)]"""
    if fitz is None:
        return []
    out: list[tuple[int, pd.DataFrame]] = []
    doc = fitz.open(pdf_path)
    try:
        for pno in range(doc.page_count):
            try:
                tabs = doc[pno].find_tables()
            except Exception:
                continue
            for t in getattr(tabs, "tables", []):
                try:
                    df = t.to_pandas()
                except Exception:
                    continue
                if df is not None and not df.empty:
                    out.append((pno + 1, df))
    finally:
        doc.close()
    return out


def clean_table(df: pd.DataFrame) -> pd.DataFrame:
    """基础清洗：去空行空列、压空白、规范缺失值"""
    df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    df = df.apply(
        lambda s: s.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df = df.replace({"nan": "", "None": "", "—": "", "－": ""})
    return df.reset_index(drop=True)


def find_col(df: pd.DataFrame, keywords: tuple[str, ...]) -> str | None:
    """按关键词模糊找列名"""
    for c in df.columns:
        name = str(c)
        if any(k in name for k in keywords):
            return c
    return None


@st.cache_data(show_spinner=False)
def build_plan_summary(pdf_path_str: str) -> dict:
    """提取一份培养方案的表格，并算出可用于对比的汇总指标（带缓存）"""
    pdf_path = Path(pdf_path_str)
    tables = extract_pdf_tables(pdf_path)
    rows, n_tables = [], len(tables)

    for page_no, df in tables:
        df = clean_table(df)
        credit_col = find_col(df, ("学分", "學分", "Credit"))
        kind_col = find_col(df, ("课程性质", "课程类别", "课程模块", "类型", "性质"))
        name_col = find_col(df, ("课程名称", "课程名", "Name"))

        df["_学分"] = pd.to_numeric(df[credit_col], errors="coerce") if credit_col else pd.NA
        df["_课程"] = df[name_col] if name_col else df.iloc[:, 0].astype(str)
        df["_类别"] = df[kind_col] if kind_col else "未分类"
        df["_页"] = page_no
        df["_文件"] = pdf_path.name
        rows.append(df[["_文件", "_页", "_类别", "_课程", "_学分"]])

    if not rows:
        return {
            "file": pdf_path.name, "tables": n_tables, "courses": 0,
            "credits": 0.0, "detail": pd.DataFrame(), "categories": pd.DataFrame(),
        }

    detail = pd.concat(rows, ignore_index=True)
    detail["_学分"] = pd.to_numeric(detail["_学分"], errors="coerce")
    total_credit = float(detail["_学分"].sum(skipna=True) or 0.0)
    cat = (
        detail.dropna(subset=["_学分"])
        .groupby("_类别", as_index=False)["_学分"].sum()
        .rename(columns={"_类别": "课程类别", "_学分": "学分合计"})
    )
    return {
        "file": pdf_path.name,
        "tables": n_tables,
        "courses": int(len(detail)),
        "credits": total_credit,
        "detail": detail,
        "categories": cat,
    }


# ---------------------------------------------------------------- 会话状态
if "settings" not in st.session_state:
    st.session_state.settings = load_settings()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "kb_version" not in st.session_state:
    st.session_state.kb_version = 0
if "eval_df" not in st.session_state:
    st.session_state.eval_df = None
if "eval_sum" not in st.session_state:
    st.session_state.eval_sum = None

S: Settings = st.session_state.settings


# ---------------------------------------------------------------- 资源加载
@st.cache_resource(show_spinner=False)
def _load_kb_cached(
    key_sig: str,
    embed_backend: str,
    chunk_size: int,
    chunk_overlap: int,
    hf_model: str,
    ollama_url: str,
    ollama_model: str,
) -> KnowledgeBase:
    settings = Settings(
        embed_backend=embed_backend,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        hf_model=hf_model,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
    )
    kb = KnowledgeBase(settings)
    kb.load_or_build()
    return kb


def get_kb() -> KnowledgeBase:
    key_sig = f"{files_signature()}|{S.index_signature()}|{st.session_state.kb_version}"
    return _load_kb_cached(
        key_sig,
        S.embed_backend,
        S.chunk_size,
        S.chunk_overlap,
        S.hf_model,
        S.ollama_url,
        S.ollama_model,
    )


@st.cache_resource(show_spinner=False)
def _load_generator_cached(gen_backend: str, api_key: str, api_base: str, api_model: str,
                           ollama_url: str, ollama_model: str, temperature: float):
    settings = Settings(
        gen_backend=gen_backend,
        api_key=api_key,
        api_base=api_base,
        api_model=api_model,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
        temperature=temperature,
    )
    return resolve_generator(settings)


def get_generator():
    return _load_generator_cached(
        S.gen_backend, S.api_key, S.api_base, S.api_model,
        S.ollama_url, S.ollama_model, S.temperature,
    )


def refresh_index(note: str = "") -> None:
    st.session_state.kb_version += 1
    _load_kb_cached.clear()
    if note:
        st.toast(note)


# ---------------------------------------------------------------- 侧边栏
with st.sidebar:
    st.title("🎓 校园 FAQ 助手")
    st.caption("基于 RAG · 回答带出处 · 未知即拒答")

    # ---- 1. 检索参数
    with st.expander("⚙️ 检索与生成参数", expanded=True):
        S.gen_backend = GEN_LABELS[
            st.selectbox(
                "生成后端", list(GEN_LABELS.keys()),
                index=list(GEN_LABELS.values()).index(S.gen_backend) if S.gen_backend in GEN_REVERSE else 0,
            )
        ]
        S.top_k = st.slider("召回片段数 top-k", 2, 10, int(S.top_k))
        S.score_threshold = st.slider(
            "相关度阈值（低于则拒答）", 0.05, 0.80, float(S.score_threshold), 0.01,
            help="分数 = 语义余弦×权重 + 问题关键词命中率×(1-权重)；调高更保守、拒答更多。",
        )
        S.cosine_weight = st.slider("语义权重（余弦占比）", 0.20, 0.95, float(S.cosine_weight), 0.05)

    # ---- 2. 接口设置（必须放在 get_generator() 之前，否则填了 Key 不生效）
    with st.expander("🔌 云端 API / Ollama 设置", expanded=True):
        st.caption("用云端模型就填前两项和 Key；只在本地跑 Ollama 就填后两项。")
        S.api_base = st.text_input(
            "API Base",
            S.api_base,
            placeholder="例：https://api.deepseek.com/v1",
            help="填到 /v1 结尾，不要带 /chat/completions。",
        )
        S.api_model = st.text_input(
            "模型名",
            S.api_model,
            placeholder="例：deepseek-chat / qwen-plus / gpt-4o-mini",
        )
        S.api_key = st.text_input(
            "API Key",
            S.api_key,
            type="password",
            placeholder="sk-...",
            help="只保存在当前会话内存里，刷新页面需要重新填。",
        )
        if S.api_key and S.api_base and S.api_model:
            st.success("云端 API 已填写")
        elif S.api_key:
            st.warning("填了 Key，但 API Base 或模型名还空着")
        else:
            st.info("未填 API Key：走检索直出或本地 Ollama")

        st.markdown("---")
        S.ollama_url = st.text_input("Ollama 地址", S.ollama_url)
        S.ollama_model = st.text_input("Ollama 模型", S.ollama_model)
        if st.button("测试 Ollama 连接", width="stretch"):
            ok = ollama_available(S.ollama_url)
            st.write("✅ 可连接" if ok else "❌ 连接失败（本地未启动 Ollama 时属正常）")

    # ---- 3. 生成器状态（位置必须在接口设置之后）
    gen = get_generator()
    if gen.name == "extractive":
        st.info("当前为**检索直出**模式：不调用大模型，答案直接摘自知识库原文。")
    elif gen.name == "ollama":
        st.success(f"本地 Ollama 已连接 · {getattr(gen, 'model', S.ollama_model)}")
    else:
        st.success(f"云端 API 模式 · {S.api_model}")
    st.caption("「自动」= 有 API Key 用 API，否则检索直出；本地大模型请在下方显式选择。")

    # ---- 4. 知识库状态
    kb = get_kb()
    stats = kb.stats()
    st.divider()
    st.markdown("**知识库状态**")
    c1, c2 = st.columns(2)
    c1.metric("文档", stats["docs"])
    c2.metric("片段", stats["chunks"])
    st.caption(
        f"向量后端 {stats['embed_backend']} · 索引 {stats['index_backend']}  \n"
        f"更新于 {stats['updated_at'] or '—'}"
    )
    if st.button("♻️ 重建索引", width="stretch"):
        refresh_index("索引已重建")
        st.rerun()

    st.caption("⚠️ 知识库文件来自西财官网公开发布，仅课程项目演示。")


# ---------------------------------------------------------------- 问答交互
def _feedback(msg: dict, value: int) -> None:
    try:
        update_feedback(msg["log_id"], value)
        msg["feedback"] = value
    except Exception as exc:
        st.toast(f"反馈写入失败：{exc}")


def _render_pdf_lookup(msg: dict, cite: dict, idx: int) -> None:
    """第 3 级：点按钮 → 渲染原文页，命中文字画黄框"""
    doc_name = str(cite.get("doc", ""))
    if not doc_name.lower().endswith(".pdf"):
        return
    pdf_path = _pdf_path(doc_name)
    if pdf_path is None:
        st.caption(f"原文文件不在 `data/knowledge/`：{doc_name}")
        return
    if fitz is None:
        st.caption("未安装 pymupdf，无法渲染原文页（pip install pymupdf）")
        return

    log_id = msg.get("log_id", "none")
    btn_key = f"pdfbtn_{log_id}_{idx}"
    state_key = f"pdfview_{log_id}_{idx}"

    if st.button("🔍 查看原文对应位置", key=btn_key):
        st.session_state[state_key] = True

    if st.session_state.get(state_key):
        terms = _terms(msg.get("question", ""), str(cite.get("section", "")))
        with st.spinner("在原文里定位…"):
            png, page_no, hits = _highlight_pdf(pdf_path, terms)
        if png:
            tip = f"，黄框 {hits} 处命中" if hits else ""
            st.image(png, caption=f"{doc_name} · 第 {page_no + 1} 页{tip}")
        else:
            st.info("这页没定位到关键词，可能是扫描版 PDF（没有文字层），只能用上面的片段对照。")


def render_assistant(msg: dict) -> None:
    st.markdown(msg["answer"])
    if msg.get("warning"):
        st.warning(msg["warning"])

    cites = msg.get("citations") or []
    if cites:
        with st.expander(f"📎 来源引用（{len(cites)} 条）", expanded=False):
            for i, c in enumerate(cites, 1):
                st.markdown(f"**[{i}] 《{c['doc']}》 · {c.get('section', '')}**")
                _score = float(c.get("score", 0.0) or 0.0)
                _cos = float(c.get("cosine", 0.0) or 0.0)
                _ovl = float(c.get("overlap", 0.0) or 0.0)
                st.progress(
                    max(0.0, min(_score, 1.0)),
                    text=f"相关度 {_score:.2f}（余弦 {_cos:.2f} / 词面 {_ovl:.2f}）",
                )
                # 第 2 级：片段内高亮关键词
                terms = _terms(msg.get("question", ""), str(c.get("section", "")))
                text = c["text"]
                if len(text) > 600:
                    text = text[:600] + "…"
                st.markdown(
                    f"<div style='font-size:14px;line-height:1.8'>"
                    f"{_mark_html(text, terms)}</div>",
                    unsafe_allow_html=True,
                )
                # 第 3 级：原文页定位
                _render_pdf_lookup(msg, c, i)
                st.divider()

    st.caption(
        f"模式 {msg['mode']} · 耗时 {msg['latency']:.2f}s · "
        f"最高相关度 {msg['best_score']:.2f}"
        + (" · 已拒答" if msg["refused"] else "")
    )

    fb = msg.get("feedback", 0)
    if msg.get("log_id") == "none":
        return
    if fb == 0:
        col1, col2, _ = st.columns([1, 1, 5])
        if col1.button("👍 有帮助", key=f"up_{msg['log_id']}"):
            _feedback(msg, 1)
            st.rerun()
        if col2.button("👎 没帮助", key=f"down_{msg['log_id']}"):
            _feedback(msg, -1)
            st.rerun()
    else:
        st.caption("已记录反馈：" + ("👍 有帮助" if fb == 1 else "👎 没帮助"))


def ask(question: str) -> None:
    question = (question or "").strip()
    if not question:
        return
    st.session_state.messages.append({"role": "user", "content": question})

    if not kb.chunks:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "question": question,           # 供片段高亮和原文定位使用
                "answer": "知识库还是空的：请先到「📚 知识库管理」上传校园文档，再回来提问。",
                "citations": [], "mode": "empty", "latency": 0.0,
                "best_score": 0.0, "refused": True, "warning": "", "log_id": "none",
                "feedback": 0,
            }
        )
        return

    with st.spinner("检索知识库并生成回答…"):
        ans = answer_question(question, kb, S, generator=get_generator())

    top = ans.citations[0] if ans.citations else {}
    log_id = append_log(
        question=question,
        answer=ans.text,
        mode=ans.mode,
        refused=ans.refused,
        latency=ans.latency,
        best_score=ans.best_score,
        top_doc=top.get("doc", ""),
        top_section=top.get("section", ""),
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "question": question,           # 供片段高亮和原文定位使用
            "answer": ans.text,
            "citations": ans.citations,
            "mode": ans.mode,
            "latency": ans.latency,
            "best_score": ans.best_score,
            "refused": ans.refused,
            "warning": ans.warning,
            "log_id": log_id,
            "feedback": 0,
        }
    )


# ---------------------------------------------------------------- 主界面
# 页签顺序：① 问答 ② 培养方案分析 ③ 评估看板 ④ 知识库 ⑤ 说明
tab_chat, tab_plan, tab_eval, tab_kb, tab_about = st.tabs(
    ["💬 智能问答", "📖 培养方案分析", "📊 评估看板", "📚 知识库管理", "ℹ️ 项目说明"]
)

# ---- 页签 1：问答
with tab_chat:
    st.subheader("有问题，直接问")
    st.caption("回答只依据本校公开文档；知识库没覆盖的问题会明确拒答，而不是编一个答案。")

    if not st.session_state.messages:
        st.markdown("**可以试试这些问题：**")
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 2].button(example, key=f"ex_{i}", width="stretch"):
                ask(example)
                st.rerun()
        st.divider()

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.markdown(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🎓"):
                render_assistant(msg)

    typed = st.chat_input("请输入你的校园事务问题…")
    if typed:
        ask(typed)
        st.rerun()

# ---- 页签 2：培养方案分析（数据来源：data/plans）
with tab_plan:
    st.subheader("培养方案分析")
    st.caption(
        "从 `data/plans/` 里的培养方案 PDF 提取课程表格，完成数据清洗、统计与可视化。"
        "这些 PDF 不进问答索引，避免占用云端内存。"
    )

    st.code(f"当前读取目录：{PLAN_DIR}", language="text")

    if fitz is None:
        st.error("未安装 pymupdf，无法提取表格。先执行：pip install pymupdf")
    else:
        pdfs = list_pdfs(PLAN_DIR)

        if not pdfs:
            st.warning(
                f"`{PLAN_DIR}` 下还没找到 PDF。\n\n"
                "把教务处下载的培养方案（解压后的 PDF）放进去，"
                "文件名建议带专业和年级，例如「2025级-会计学专业培养方案.pdf」。"
            )
        else:
            st.caption(f"共发现 {len(pdfs)} 份 PDF")
            labels = {str(p.relative_to(PLAN_DIR)): p for p in pdfs}
            picked = st.multiselect(
                "选择要分析的专业培养方案（可多选做对比）",
                list(labels.keys()),
                default=list(labels.keys())[: min(3, len(labels))],
            )

            if st.button("▶️ 提取表格并分析", type="primary", disabled=not picked):
                summaries = []
                progress = st.progress(0.0, text="提取中…")
                for i, name in enumerate(picked, 1):
                    progress.progress(i / len(picked), text=f"[{i}/{len(picked)}] {Path(name).name}")
                    with st.spinner(f"解析 {Path(name).name} …"):
                        summaries.append(build_plan_summary(str(labels[name])))
                progress.progress(1.0, text="提取完成")
                st.session_state["plan_summaries"] = summaries

            summaries = st.session_state.get("plan_summaries") or []
            if summaries:
                no_table = [s["file"] for s in summaries if s["tables"] == 0]
                if no_table:
                    st.warning(
                        "以下文件没识别到表格（可能是扫描版或纯文本排版）："
                        + "、".join(no_table)
                        + "\n\n这类文件仍可被问答检索，但没有结构化数据可分析。"
                    )

                st.divider()
                st.markdown("**① 提取结果概览**")
                overview = pd.DataFrame(
                    [
                        {
                            "文件": s["file"],
                            "表格数": s["tables"],
                            "课程行数": s["courses"],
                            "学分合计": round(s["credits"], 1),
                        }
                        for s in summaries
                    ]
                )
                st.dataframe(overview, width="stretch", hide_index=True)

                st.markdown("**② 多专业学分对比**")
                fig_bar = px.bar(
                    overview,
                    x="文件",
                    y="学分合计",
                    text="学分合计",
                    title="各专业培养方案学分合计（从 PDF 表格自动汇总）",
                )
                fig_bar.update_layout(xaxis_tickangle=-20)
                st.plotly_chart(fig_bar, width="stretch")

                st.markdown("**③ 学分构成（按课程类别）**")
                cat_list = [s["categories"] for s in summaries if not s["categories"].empty]
                if cat_list:
                    cat_all = pd.concat(cat_list, ignore_index=True)
                    fig_pie = px.pie(
                        cat_all,
                        values="学分合计",
                        names="课程类别",
                        title="课程类别学分占比（多专业合并）",
                        hole=0.35,
                    )
                    st.plotly_chart(fig_pie, width="stretch")
                else:
                    st.info("表格里没有识别到「学分」或「课程类别/性质」列，无法画构成图。可在下方明细里确认列名。")

                st.markdown("**④ 学分分布**")
                detail_list = [s["detail"] for s in summaries if not s["detail"].empty]
                if detail_list:
                    detail_all = pd.concat(detail_list, ignore_index=True)
                    detail_all = detail_all.dropna(subset=["_学分"])
                    if detail_all.empty:
                        st.info("没有可用的学分数值。")
                    else:
                        fig_hist = px.histogram(
                            detail_all,
                            x="_学分",
                            nbins=12,
                            title="单门课程学分的分布",
                            labels={"_学分": "学分"},
                        )
                        st.plotly_chart(fig_hist, width="stretch")

                        st.markdown("**⑤ 清洗后的表格明细**")
                        st.dataframe(
                            detail_all.rename(
                                columns={"_文件": "文件", "_页": "页码", "_类别": "课程类别",
                                         "_课程": "课程", "_学分": "学分"}
                            ),
                            width="stretch",
                            hide_index=True,
                        )
                        st.download_button(
                            "⬇️ 下载清洗后的表格 CSV",
                            data=detail_all.to_csv(index=False).encode("utf-8-sig"),
                            file_name="plan_courses.csv",
                            mime="text/csv",
                        )

                st.caption(
                    "口径说明：学分合计为 PDF 表格中「学分」列求和，重复出现的合计行可能被重复计入，"
                    "因此该值用于专业之间横向比较，不等同于官方毕业学分要求。"
                )

    st.divider()
    st.markdown("**也可以在问答页提问**")
    st.markdown(
        "- 本科生每学期最多修多少学分？\n"
        "- 转专业后已修学分怎么认定？\n"
        "- 学业警示是多少学分？"
    )

# ---- 页签 3：评估看板
with tab_eval:
    st.subheader("评估看板")
    st.caption(
        "用测试集批量跑问答，计算开题报告 4.2 节的指标。"
        "准确性为字符级自动近似判定，最终结论仍需按方案人工标注。"
    )

    eval_path = EVAL_DIR / "testset.csv"
    logs = load_logs()
    la = analyze_logs(logs)
    default_df = pd.DataFrame()
    if eval_path.exists():
        try:
            default_df = pd.read_csv(eval_path)
        except Exception:
            default_df = pd.DataFrame()

    up = st.file_uploader("上传测试集（列：question, category, is_in_scope, reference, source_doc）",
                          type=["csv"], key="eval_up")
    testset = default_df
    if up is not None:
        try:
            testset = pd.read_csv(up)
        except Exception as exc:
            st.error(f"测试集读取失败：{exc}")

    if not testset.empty:
        st.dataframe(testset.head(10), width="stretch", hide_index=True)
        st.caption(f"共 {len(testset)} 条 · 知识库内 {(testset.get('is_in_scope', pd.Series()) == 'yes').sum()} 条")
    else:
        st.warning("没有可用测试集，请上传 CSV。")

    run_btn = st.button("▶️ 运行评估", type="primary", disabled=testset.empty or not kb.chunks)
    if run_btn:
        prog = st.progress(0.0, text="准备中…")
        generator = get_generator()

        def _cb(i, total, q):
            prog.progress(i / total, text=f"[{i}/{total}] {q[:28]}")

        result = run_eval(kb, S, testset, generator=generator, progress=_cb)
        prog.progress(1.0, text="评估完成")
        st.session_state.eval_df = result
        st.session_state.eval_sum = summarize(result)
        (EVAL_DIR / "last_eval.csv").write_text(
            result.to_csv(index=False), encoding="utf-8"
        )

    if st.session_state.eval_df is not None:
        df_eval = st.session_state.eval_df
        sm = st.session_state.eval_sum
        st.divider()

        m = st.columns(5)
        # 目标线一律从 evaluation.TARGETS 取，页面不再出现写死的数字
        acc_target = TARGETS["问答准确率"]
        ref_target = TARGETS["拒答准确率"]
        lat_target = TARGETS["回答耗时P50"]
        hal_target = TARGETS["幻觉率"]
        m[0].metric("问答准确率", f"{sm['accuracy']:.1%}", f"目标 ≥{acc_target:.0%}",
                    delta_color="normal" if sm["accuracy"] >= acc_target else "inverse")
        m[1].metric("拒答准确率", f"{sm['refusal_accuracy']:.1%}", f"目标 ≥{ref_target:.0%}",
                    delta_color="normal" if sm["refusal_accuracy"] >= ref_target else "inverse")
        m[2].metric("P50 耗时", f"{sm['p50']:.2f}s", f"目标 ≤{lat_target:.0f}s",
                    delta_color="normal" if sm["p50"] <= lat_target else "inverse")
        m[3].metric("疑似幻觉率", f"{sm['hallucination']:.1%}", f"目标 ≤{hal_target:.0%}",
                    delta_color="normal" if sm["hallucination"] <= hal_target else "inverse")
        m[4].metric("误拒率（知识库内）", f"{sm['false_refusal']:.1%}", "越低越好",
                    delta_color="inverse")

        radar_df = radar_data(sm, satisfaction=la["satisfaction"] if la["rated"] else None)
        st.caption(
            "雷达图为「达标度」：实测值/目标值（耗时与幻觉为越小越好，取目标/实测），满格即达标。"
            + ("满意度由 👍=5 分、👎=1 分折算。" if la["rated"] else "尚无用户反馈，满意度轴暂不显示。")
        )
        r1, r2 = st.columns([1, 1])
        with r1:
            st.plotly_chart(charts.target_radar(radar_df), width="stretch")
        with r2:
            st.plotly_chart(charts.outcome_donut(df_eval), width="stretch")

        st.markdown("**分问题类别准确率**")
        st.plotly_chart(charts.category_accuracy(sm["by_category"]), width="stretch")

        h1, h2 = st.columns(2)
        with h1:
            st.markdown("**耗时分布**")
            st.plotly_chart(charts.latency_hist(df_eval), width="stretch")
        with h2:
            st.markdown("**各类别耗时**")
            st.plotly_chart(charts.latency_box(df_eval), width="stretch")

        with st.expander("查看逐条结果"):
            st.dataframe(df_eval, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ 下载评估明细 CSV",
            data=df_eval.to_csv(index=False).encode("utf-8-sig"),
            file_name="eval_result.csv",
            mime="text/csv",
        )
        if CHECK_DOC_HIT:
            cap_text = (
                f"判定口径：回答命中要点关键词 {KEYWORD_HIT_MIN:.0%} 以上且来源文档命中，"
                f"才算答对（共 {sm['n_in_scope']} 条库内问题 / {sm['n_out_scope']} 条库外问题）。"
            )
        else:
            cap_text = (
                f"判定口径：回答命中要点关键词 {KEYWORD_HIT_MIN:.0%} 以上即算答对"
                f"（本批次不校验来源文档命中；共 {sm['n_in_scope']} 条库内 / {sm['n_out_scope']} 条库外）。"
            )
        st.caption(cap_text)



    st.divider()
    st.markdown("**在线问答日志**")
    logs = load_logs()
    if logs.empty:
        st.info("还没有问答记录。到「💬 智能问答」提几个问题后再回来。")
    else:
        la = analyze_logs(logs)
        k = st.columns(4)
        k[0].metric("问答次数", la["total"])
        k[1].metric("拒答率", f"{la['refusal_rate']:.1%}")
        k[2].metric("耗时 P50 / P90", f"{la['p50']:.2f}s / {la['p90']:.2f}s")
        k[3].metric("有效反馈", f"{la['up']} 👍 / {la['down']} 👎")
        if la["rated"]:
            st.plotly_chart(charts.feedback_pie(la["up"], la["down"]), width="stretch")
        st.dataframe(
            logs.sort_values("ts", ascending=False).head(50),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "⬇️ 下载问答日志 CSV",
            data=LOG_PATH.read_bytes(),
            file_name="qa_log.csv",
            mime="text/csv",
        )

# ---- 页签 4：知识库
with tab_kb:
    st.subheader("知识库管理")
    st.caption("把学校的公开文件放进来，系统会自动完成解析、切片与向量化。")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("文档数", stats["docs"])
    c2.metric("片段数", stats["chunks"])
    c3.metric("总字数", f"{stats['chars']:,}")
    c4.metric("索引类型", stats["index_backend"])

    st.divider()
    left, right = st.columns([1.1, 1])

    with left:
        st.markdown("**① 上传文档**")
        files = st.file_uploader(
            "支持 TXT / Markdown / PDF / Word / CSV（FAQ 表格需含「问题」「答案」两列）",
            type=["txt", "md", "markdown", "pdf", "docx", "csv"],
            accept_multiple_files=True,
        )
        if files and st.button("⬆️ 导入并重建索引", type="primary", width="stretch"):
            for f in files:
                (KNOW_DIR / Path(f.name).name).write_bytes(f.getbuffer())
            refresh_index(f"已导入 {len(files)} 个文档")
            st.rerun()

    with right:
        st.markdown("**② 直接粘贴一段文本**")
        doc_title = st.text_input("文档标题", placeholder="例：图书馆借阅规则")
        doc_text = st.text_area("正文（建议用「## 问题」作小节标题）", height=150,
                                placeholder="## 借书期限\n本科生借阅期限为 30 天，可续借 1 次。")
        if st.button("保存为新文档", width="stretch"):
            if doc_title.strip() and doc_text.strip():
                kb.add_text(doc_title.strip(), doc_text.strip())
                refresh_index("已新增文档")
                st.rerun()
            else:
                st.warning("标题和正文都不能为空。")

    st.divider()
    st.markdown("**③ 现有文档**")
    chunk_counts = pd.Series([c["doc"] for c in kb.chunks]).value_counts() if kb.chunks else pd.Series(dtype=int)
    if not kb.docs:
        st.info("知识库为空，先上传或粘贴一份文档吧。")
    for doc in kb.docs:
        row = st.columns([4, 1, 1])
        row[0].write(f"📄 {doc['name']}")
        row[1].caption(f"{int(chunk_counts.get(doc['name'], 0))} 个片段 · {doc['chars']} 字")
        if row[2].button("删除", key=f"del_{doc['name']}"):
            kb.delete_doc(doc["name"])
            refresh_index(f"已删除 {doc['name']}")
            st.rerun()

    st.divider()
    st.caption(
        "索引缓存位于 `data/index/`，源文档位于 `data/knowledge/`。"
        "云端实例的磁盘是临时的，重新部署会重置——请把知识库文件随仓库一起提交。"
    )

# ---- 页签 5：说明
with tab_about:
    st.subheader("这个系统是怎么跑起来的")
    st.markdown(
        """
**四层架构（对应开题报告图 3-1）**

| 层 | 本仓库实现 | 说明 |
| --- | --- | --- |
| 展示层 | `app.py`（Streamlit） | 问答、培养方案分析、评估看板、知识库四个页签 |
| 应用层 | `src/rag.py` | 检索 → 相似度闸门 → 生成 → 引用整理，即 3.4 节的问答链 |
| 模型与检索层 | `src/embedder.py` / `src/llm.py` / `src/vectorstore.py` | 向量化、FAISS 检索、大模型推理，均可替换 |
| 数据层 | `data/knowledge/` + `data/plans/` + `data/index/` | 制度文档、培养方案原始 PDF、向量索引缓存 |
"""
    )

    st.markdown("**数据处理链路（对应数据分析与可视化课程）**")
    st.markdown(
        """
| 环节 | 实现方式 | 产出 |
| --- | --- | --- |
| 数据获取 | pymupdf 解析 `data/plans/` 里的培养方案 PDF，用 `find_tables` 提取课程表格 | 原始表格 DataFrame |
| 数据清洗 | 去空行空列、压缩空白、统一缺失值、学分列转数值 | 结构化明细表 |
| 统计分析 | 按文件汇总学分、按课程类别分组求和、单门学分分布 | 汇总指标 |
| 可视化 | plotly 柱状图（多专业对比）、饼图（学分构成）、直方图（学分分布） | 交互图表 |
| 应用 | 明细 CSV 可下载；制度文档同时进入向量库供问答检索 | 数据 + 问答双通道 |
"""
    )

    st.markdown("**功能需求落点（F1–F5）**")
    st.markdown(
        """
- **F1 知识库管理**：`📚 知识库管理` 页签，上传即解析切片入库，实时显示文档数/片段数/更新时间。
- **F2 自然语言问答**：`💬 智能问答` 页签，自然语言直接问。
- **F3 引用溯源**：每条回答下方可展开「来源引用」，给出文档名、小节标题、原文片段与相关度分数；片段内关键词自动高亮，PDF 来源可一键查看原文对应页并标出命中位置。
- **F4 拒答机制**：相关度低于阈值即拒答，并给出知识库中相近的主题；不调用模型，从机制上杜绝编造。
- **F5 反馈与日志**：👍/👎 回填 `data/logs/qa_log.csv`，评估看板汇总拒答率、耗时与反馈。
"""
    )

    st.markdown("**三种生成后端：为什么这样设计**")
    st.markdown(
        """
| 后端 | 适用场景 | 成本 | 云端可用 |
| --- | --- | --- | --- |
| 检索直出 `extractive` | 只求"有据可依"，不生成新句子 | 零 | ✅ |
| 本地 Ollama `ollama` | 完全离线、数据不出校 | 零 | ❌ 免费云实例跑不了 |
| 云端 API `api` | 云端演示、回答更自然 | 按量计费 | ✅ |

Streamlit Community Cloud 是一个免费的 1 vCPU / 1GB 容器，装不动 Ollama，也装不下 torch。
因此默认使用字符级 TF-IDF 向量 + 检索直出，**开箱即用、零密钥**；
在本机要做完整语义 RAG 时，把 `EMBED_BACKEND` 改成 `hf`、`GEN_BACKEND` 改成 `ollama` 即可，
`src/embedder.py`、`src/llm.py` 已经按接口留好了位置。
"""
    )

    if gen.name == "extractive":
        st.info("当前运行的就是「检索直出」：答案逐句摘自知识库原文，不会出现幻觉。")

    st.markdown("**关于知识库文档**")
    st.info(
        "`data/knowledge/` 下的文档均来自西南财经大学教务处、学生工作部、资助管理中心"
        "公开发布的文件，仅用于课程项目演示与流程验证；如原文有更新，以学校官网最新版本为准。"
    )

    st.markdown("**已知局限（写在报告里比藏起来更安全）**")
    st.markdown(
        """
1. 字符级 TF-IDF 只捕捉"用词重合"，同义改写的问法可能召回失败——这是选择零成本方案付出的代价。
2. 准确率是自动近似判定，不是人工标注，真实幻觉率需按 4.1 节方案由两名评估者裁定。
3. 云端磁盘临时化：日志与上传文档在重新部署后丢失，需要持久化时应接对象存储或数据库。
4. 系统只做信息查询，不办理业务，不查询个人数据（对应 6.3 节不做清单）。
5. 原文页定位依赖 PDF 的文字层，扫描版 PDF（图片）无法定位，只能对照片段。
6. 培养方案表格是从 PDF 版面自动识别的，复杂排版可能识别不全；汇总学分用于横向对比，不等同官方毕业学分要求。
"""
    )

st.divider()
st.caption("数据分析与可视化 · 个人项目 ｜ 林雨格 42512063 ｜ 知识库文件来自学校官网公开发布")
