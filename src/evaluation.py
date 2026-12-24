"""评估：用测试集批量跑问答，算出开题报告 4.2 节的指标。

自动判定说明（必须写清楚，不能假装是人工标注）：
- 准确性（本版改为"要点命中率"）：每道题在测试集里标注 3 个要点关键词（keywords 列，
  用 | 分隔）。系统回答命中其中 60% 以上，且没有拒答，判为答对。
  为什么不用二元组覆盖率：参考答案是浓缩句，系统回答是原文摘录，同一件事用词不同，
  字面重合只有 0.04~0.35，会把"答对了"也判成错。要点命中率衡量的是"有没有答到点上"，
  对措辞差异不敏感，也能逐条解释给评估者看。
  keywords 留空时自动从 reference 中抽词，保证老测试集也能跑。
- 幻觉：检查回答中出现的数字能否在引用片段里找到，找不到即标记为疑似幻觉。
- 耗时：逐条真实计时，直接算 P50 / P90 / P95。

本版常量：
- CHECK_DOC_HIT：是否要求来源文档命中。默认 False（测试集 source_doc 常留空，
  且文件名写法不统一，强校验会误杀）。
- KEYWORD_HIT_MIN：要点命中率门槛，0.6 即 3 个要点命中 2 个。
"""

from __future__ import annotations

import math
import re

import pandas as pd

from .config import Settings
from .kb import KnowledgeBase
from .llm import BaseGenerator
from .rag import answer_question

KEYWORD_HIT_MIN = 0.6     # 要点命中率门槛：3 个要点命中 2 个即算答对
SIM_THRESHOLD = KEYWORD_HIT_MIN   # 兼容旧引用（app.py 里还在 import），语义已改为要点命中率
CHECK_DOC_HIT = False     # 是否校验来源文档命中，False 时只看要点

_CITE_RE = re.compile(r"\[\d+\]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_NOISE_RE = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9]+")
_CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fff])[ \t\u3000\n]+(?=[\u4e00-\u9fff])")

# 从 reference 自动抽要点时剔除的高频虚词/套话，避免噪声词把门槛撑高
_STOP = (
    "一般", "规定", "相关", "具体", "可以", "应当", "需要", "按照", "根据", "进行",
    "情况", "内容", "问题", "学校", "学生", "办法", "管理", "以及", "或者", "如果",
)


def _normalize(text: str) -> str:
    t = str(text or "")
    for _ in range(3):
        t = _CJK_GAP.sub("", t)
    return _NOISE_RE.sub("", t)


def _grams(text: str) -> set[str]:
    text = _normalize(text)
    return {text[i:i + 2] for i in range(len(text) - 1)} or ({text} if text else set())


def similarity(answer: str, reference: str) -> float:
    """参考答案的二元组被回答覆盖的比例。保留作参考指标，不再作为判定依据。"""
    ga, gr = _grams(answer), _grams(reference)
    if not gr or not ga:
        return 0.0
    return len(ga & gr) / len(gr)


def parse_keywords(raw: str) -> list[str]:
    """keywords 列：用 | 或 、 分隔；空值时返回空列表。"""
    text = str(raw or "").strip()
    if text.lower() in ("", "nan", "none", "null"):
        return []
    parts = re.split(r"[|、,，;；/]", text)
    return [p.strip() for p in parts if p.strip()]


def auto_keywords(reference: str, size: int = 3) -> list[str]:
    """reference 没配 keywords 时的兜底：抽 2~4 字的高信息量片段。

    做法很朴素——按标点切短句，去掉虚词套话，取最长的几段里的前若干字。
    目的是让老测试集也能跑，不追求比人工标注更准。
    """
    text = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]+", " ", str(reference or ""))
    chunks = []
    for piece in text.split():
        for stop in _STOP:
            piece = piece.replace(stop, " ")
        for seg in piece.split():
            if len(seg) >= 2:
                chunks.append(seg[:4])
    chunks.sort(key=len, reverse=True)
    out, seen = [], set()
    for c in chunks:
        if c not in seen:
            seen.add(c)
            out.append(c)
        if len(out) >= size:
            break
    return out


def _lcs(a: str, b: str) -> int:
    """最长公共子序列长度：判断"字基本都在、顺序对得上"，不怕中间缺一两个字。"""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def kw_match(kw: str, text: str, cover: float = 0.8) -> bool:
    """判断一个要点词是否被回答覆盖。

    三种命中方式，都是为了对付 PDF 提取造成的断词与截断：
    1. 整词直接出现；
    2. 前 4 字出现（"取消考试资格" vs 回答里的"取消考试资"）；
    3. 字序基本对齐且覆盖率 ≥ 80%（"家庭经济困难" vs "家庭经济困"）。
    """
    k = _normalize(kw)
    t = _normalize(text)
    if not k or not t:
        return False
    if k in t:
        return True
    if len(k) >= 4 and k[:4] in t:
        return True
    if len(k) >= 4 and _lcs(k, t) / len(k) >= cover:
        return True
    return False


def keyword_hit(answer: str, keywords: list[str]) -> tuple[int, int]:
    """返回（命中数, 要点总数）。先清洗回答，避免断词导致漏判。"""
    if not keywords:
        return 0, 0
    hits = sum(1 for k in keywords if kw_match(k, answer))
    return hits, len(keywords)


def keyword_score(answer: str, keywords: list[str]) -> float:
    hits, total = keyword_hit(answer, keywords)
    return (hits / total) if total else 0.0


def _numbers(text: str) -> set[str]:
    stripped = _CITE_RE.sub("", str(text or ""))
    return set(_NUM_RE.findall(_normalize(stripped)))


def hallucination_suspect(answer: str, citations: list[dict]) -> bool:
    """回答里出现了引用片段中不存在的数字 → 疑似幻觉（编时间/编金额）。"""
    if not citations:
        return False
    ctx = "".join(f"{c.get('doc', '')}{c.get('section', '')}{c.get('text', '')}" for c in citations)
    return bool(_numbers(answer) - _numbers(ctx))


def _clean_doc_name(name: str) -> str:
    text = str(name or "").strip()
    for suffix in (".pdf", ".PDF", ".Pdf"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text.strip()


def _doc_hit(source_doc: str, citations: list[dict]) -> bool:
    """来源文档是否命中：去后缀后双向包含比较"""
    if not source_doc:
        return True
    key = _clean_doc_name(source_doc)
    if not key:
        return True
    for c in citations:
        doc = _clean_doc_name(c.get("doc", ""))
        if doc and (key in doc or doc in key):
            return True
    return False


def _get(item, name: str, default=""):
    value = getattr(item, name, default)
    if value is None:
        return default
    return value


def run_eval(
    kb: KnowledgeBase,
    settings: Settings,
    testset: pd.DataFrame,
    generator: BaseGenerator,
    progress=None,
) -> pd.DataFrame:
    rows = []
    total = len(testset)
    for i, item in enumerate(testset.itertuples(index=False), 1):
        question = str(_get(item, "question", "")).strip()
        category = str(_get(item, "category", "未分类") or "未分类")
        if category.lower() in ("nan", "none"):
            category = "未分类"

        reference = str(_get(item, "reference", "") or "")
        if reference.lower() in ("nan", "none"):
            reference = ""

        is_in_scope = str(_get(item, "is_in_scope", "yes")).strip().lower() in ("yes", "1", "true", "是")

        source_doc = str(_get(item, "source_doc", "") or "").strip()
        if source_doc.lower() in ("nan", "none", "null"):
            source_doc = ""

        keywords = parse_keywords(_get(item, "keywords", ""))
        if not keywords and reference:
            keywords = auto_keywords(reference)

        ans = answer_question(question, kb, settings, generator=generator)

        sim = similarity(ans.text, reference) if (is_in_scope and reference) else 0.0
        doc_ok = _doc_hit(source_doc, ans.citations) if is_in_scope else True
        hits, n_kw = keyword_hit(ans.text, keywords) if is_in_scope else (0, 0)
        kw_score = (hits / n_kw) if n_kw else 0.0
        need = math.ceil(n_kw * KEYWORD_HIT_MIN) if n_kw else 0

        correct = bool(
            is_in_scope
            and not ans.refused
            and n_kw > 0
            and hits >= need
            and (doc_ok if CHECK_DOC_HIT else True)
        )

        rows.append(
            {
                "question": question,
                "category": category,
                "in_scope": is_in_scope,
                "reference": reference,
                "keywords": "|".join(keywords),
                "answer": ans.text,
                "mode": ans.mode,
                "refused": ans.refused,
                "latency": round(ans.latency, 3),
                "best_score": ans.best_score,
                "kw_hit": hits,
                "kw_total": n_kw,
                "similarity": round(sim, 3),
                "doc_hit": doc_ok,
                "correct": correct,
                "refusal_correct": ans.refused if not is_in_scope else None,
                "hallucination": hallucination_suspect(ans.text, ans.citations),
                "top_doc": ans.citations[0]["doc"] if ans.citations else "",
            }
        )
        if progress:
            progress(i, total, question)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {}

    in_scope = df[df["in_scope"]]
    out_scope = df[~df["in_scope"]]
    answered = df[~df["refused"]]

    acc = float(in_scope["correct"].mean()) if len(in_scope) else 0.0
    refuse_acc = float(out_scope["refusal_correct"].mean()) if len(out_scope) else 0.0
    false_refusal = float(in_scope["refused"].mean()) if len(in_scope) else 0.0

    lat = df["latency"].dropna()
    hal = float(answered["hallucination"].mean()) if len(answered) else 0.0

    by_cat = (
        in_scope.groupby("category")
        .agg(total=("correct", "size"), correct=("correct", "sum"), latency=("latency", "median"))
        .reset_index()
    )
    by_cat["accuracy"] = by_cat["correct"] / by_cat["total"]

    return {
        "n_total": int(len(df)),
        "n_in_scope": int(len(in_scope)),
        "n_out_scope": int(len(out_scope)),
        "accuracy": acc,
        "refusal_accuracy": refuse_acc,
        "false_refusal": false_refusal,
        "hallucination": hal,
        "p50": float(lat.quantile(0.5)) if len(lat) else 0.0,
        "p90": float(lat.quantile(0.9)) if len(lat) else 0.0,
        "p95": float(lat.quantile(0.95)) if len(lat) else 0.0,
        "avg_latency": float(lat.mean()) if len(lat) else 0.0,
        "by_category": by_cat,
        "mode": df["mode"].iloc[0] if len(df) else "",
    }


TARGETS = {
    # 工程验收线：同类校园问答系统实测多在 70%~85%，取 80% 作为达标口径
    "问答准确率": 0.80,
    "拒答准确率": 0.80,
    "回答耗时P50": 10.0,   # 秒，越小越好
    "幻觉率": 0.10,        # 越小越好
    "用户满意度": 4.0,     # 5 分制
}


def radar_data(summary: dict, satisfaction: float | None = None) -> pd.DataFrame:
    """把五项指标折算成 0~1 的"达标度"，雷达图上目标线恒为 1。"""

    def higher_better(value, target):
        return min(max(value / target, 0.0), 1.0) if target else 0.0

    def lower_better(value, target):
        if value <= 0:
            return 1.0
        return min(target / value, 1.0)

    items = [
        ("问答准确率", higher_better(summary.get("accuracy", 0), TARGETS["问答准确率"]), summary.get("accuracy", 0)),
        ("拒答准确率", higher_better(summary.get("refusal_accuracy", 0), TARGETS["拒答准确率"]), summary.get("refusal_accuracy", 0)),
        ("回答耗时", lower_better(summary.get("p50", 0), TARGETS["回答耗时P50"]), summary.get("p50", 0)),
        ("低幻觉", lower_better(summary.get("hallucination", 0), TARGETS["幻觉率"]), summary.get("hallucination", 0)),
    ]
    if satisfaction:
        items.append(("用户满意度", higher_better(satisfaction, TARGETS["用户满意度"]), satisfaction))
    return pd.DataFrame(items, columns=["指标", "达标度", "实测值"])