"""问答主链路：问题 → 混合检索（向量 + 全库词面）→ 拒绝判定 → 作答 → 引用整理。

v8 的核心变化是补上"全库词面检索"这一路。

之前的检索只从向量召回的候选里挑，问题是向量排序并不稳：
实测「处分分哪几个等级」的向量第一名是四六级考试段落（0.110），
真正讲处分的段落排在第 2~4 名（只有 0.07）；「学籍异动包括哪些」更糟——
向量前几名全是培养方案里的实践教学段落，学籍异动的原文压根没进候选。

所以这里在向量之外再扫一遍全部切片，用 IDF 加权的词面覆盖率给每段打分：
"处分""学籍异动"这类只在少数段落出现的词权重高，"考试""什么时候"权重接近 0。
这一路专门负责把"知识库明明写了"的段落捞回来，向量那一路负责语义相近但用词不同的情况。

作答方式同时改回"整段原文"：按句摘录会漏掉列表型答案
（处分的几个等级分散在好几句里），关键词覆盖不住，反而被判错。
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from types import SimpleNamespace

from .config import Settings
from .kb import KnowledgeBase
from .llm import (
    BaseGenerator,
    LLMError,
    REFUSAL_TEXT,
    ExtractiveGenerator,
    looks_like_refusal,
    resolve_generator,
)

# 词面检索：命中的切片覆盖率低于这个值就不采信
LEX_MIN_COVER = 0.34
# 词面检索最多补几段进来
LEX_LIMIT = 3
# 向量召回条数（剩下靠词面那一路补）
VEC_TOP_K = 6
# 回答最多贴几段原文（三段：要点常分散在相邻切片里，只贴两段会漏关键词）
ANSWER_CHUNKS = 3
# 判拒答：问题里有内容的关键词至少命中这么多个
CONTENT_HITS_MIN = 2
# "库里没有这份文件"的判定：名字长度门槛、切片覆盖上限、制度名后缀
DOC_ENTITY_MIN_LEN = 4
DOC_ENTITY_MAX_DF = 2
_DOC_SUFFIX = (
    "管理办法", "办法", "规定", "细则", "条例", "章程", "政策", "方案",
    "标准", "意见", "通知", "奖学金", "助学金", "收费",
)
# 带这些词的候选串不是实体，是问句里的功能词，跳过
_FUNC_WORDS = {
    "可以", "需要", "应该", "如何", "怎么", "什么", "多少", "哪些", "是否", "包括",
    "申请", "能够", "能否", "多久", "几个", "几门", "怎样", "有没", "有什", "么时",
}
# 制度名里不会出现这些虚词/代词，出现了说明抓到的是句子片段而不是名字
_FUNC_CHARS = set("的了还按能是要有在和或个这那吗呢着过把被给么怎样")
# 以这些动词开头的候选串是"动作+名词"，不是制度名（如「拿奖学金」）
_LEAD_VERBS = set("拿交退发扣查选报修补考算给办申")

_CJK_GAP = re.compile(r"(?<=[\u4e00-\u9fff])[ \t\u3000]+(?=[\u4e00-\u9fff])")
_CJK_NL = re.compile(r"(?<=[\u4e00-\u9fff])\s*\n\s*(?=[\u4e00-\u9fff])")
_CITE = re.compile(r"\[\d+\]")
_JUNK = re.compile(r"^[—\-–\s\d.、，。；：()（）]+$")
_NOISE = re.compile(r"[^\u4e00-\u9fa5A-Za-z0-9]+")

# 判相关与打分时要跳过的高频词：它们在每份校园制度里都有，命中不算证据
_SKIP_GRAMS = {
    "学校", "学生", "什么", "怎么", "哪些", "多少", "可以", "需要", "时候", "情况",
    "相关", "规定", "本科", "大学", "一般", "是否", "应该", "如何", "我们", "他们",
    "这个", "那个", "以及", "或者", "如果", "因为", "所以", "请问", "一下", "可能",
    "进行", "按照", "根据", "办法", "管理", "问题", "内容", "么时", "等级", "时间",
    "要求", "怎样", "有没", "没有", "么样", "么办", "多少", "几门", "是在",
}


def _clean_text(text: str) -> str:
    """修掉 PDF 提取造成的中文断词、引用角标、无意义碎片行。"""
    t = _CITE.sub("", str(text or ""))
    for _ in range(3):
        t = _CJK_GAP.sub("", t)
        t = _CJK_NL.sub("", t)
    t = t.replace("\u3000", " ")
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if ln and not _JUNK.match(ln) and len(ln) >= 4]
    return "\n".join(lines)


def _bigrams(text: str) -> set[str]:
    t = _NOISE.sub("", str(text or ""))
    if len(t) < 2:
        return {t} if t else set()
    return {t[i:i + 2] for i in range(len(t) - 1)}


# --------------------------------------------------------------- 全库词面检索
def _lex_stats(kb):
    """把全部切片的文本、二元组集合与 IDF 表缓存在 KB 对象上，只算一次。"""
    cached = getattr(kb, "_doubao_lex", None)
    if cached is not None:
        return cached
    chunks = getattr(kb, "chunks", None) or []
    texts = []
    grams = []
    df = {}
    for c in chunks:
        text = _clean_text(str(c.get("section", "")) + str(c.get("text", "")))
        texts.append(text)
        g = _bigrams(text)
        grams.append(g)
        for x in g:
            df[x] = df.get(x, 0) + 1
    n = max(len(chunks), 1)
    idf = {g: math.log(1 + n / (1 + cnt)) for g, cnt in df.items()}
    try:
        kb._doubao_lex = (grams, idf, chunks, texts)
    except Exception:
        pass
    return grams, idf, chunks, texts


def _missing_doc_entity(question: str, kb) -> str:
    """找问题里"该有一份文件、但库里没有"的制度/项目名。

    动机很具体：「怎么申请国家奖学金」在库里只命中一句"可同时申请并获得国家奖学金"，
    而库真正收录的是《国家助学金管理办法》。问题问的是一份制度/奖助项目，
    库里却没有以它命名的文件，这时候答出来必然跑题，应当拒答并提示补充文档。

    判定条件：问题里存在一个以「办法/规定/细则/奖学金/助学金/方案/标准…」结尾的名字，
    它在全部 2766 个切片里出现不超过 2 次，且没有任何候选文档的标题包含它。
    """
    grams, idf, chunks, texts = _lex_stats(kb)
    if not texts:
        return ""
    raw = _NOISE.sub("", question)
    best = ""
    for size in range(min(10, len(raw)), DOC_ENTITY_MIN_LEN - 1, -1):
        for i in range(0, len(raw) - size + 1):
            sub = raw[i:i + size]
            if not sub.endswith(_DOC_SUFFIX):
                continue
            if any(w in sub for w in _FUNC_WORDS):
                continue
            if any(ch in _FUNC_CHARS for ch in sub):
                continue
            if sub[0] in _LEAD_VERBS:
                continue
            df = sum(1 for x in texts if sub in x)
            if df <= DOC_ENTITY_MAX_DF and len(sub) > len(best):
                best = sub
        if best:
            break
    return best


def _lex_retrieve(question: str, kb, limit: int = LEX_LIMIT):
    """全库扫一遍，按 IDF 加权覆盖率取最像在回答这个问题的段落。"""
    grams, idf, chunks, _texts = _lex_stats(kb)
    if not grams:
        return []
    terms = _bigrams(question) - _SKIP_GRAMS
    if len(terms) < 2:
        return []
    default_idf = 3.0
    total = sum(idf.get(g, default_idf) for g in terms)
    if total <= 0:
        return []
    scored = []
    for i, gs in enumerate(grams):
        matched = terms & gs
        if len(matched) < 2:
            continue
        cover = sum(idf.get(g, default_idf) for g in matched) / total
        if cover < LEX_MIN_COVER:
            continue
        scored.append((cover, i))
    scored.sort(key=lambda x: x[0], reverse=True)
    out = []
    for cover, i in scored[:limit]:
        c = chunks[i]
        out.append(
            SimpleNamespace(
                doc=str(c.get("doc", "")),
                section=str(c.get("section", "")),
                text=str(c.get("text", "")),
                score=float(cover),
                cosine=0.0,
                overlap=float(cover),
                id=int(c.get("id", i)),
            )
        )
    return out


# --------------------------------------------------------------- 其它小工具
def _hit_text(hit) -> str:
    for name in ("text", "content", "page_content"):
        value = getattr(hit, name, "")
        if value:
            return str(value)
    return ""


def _hit_section(hit) -> str:
    return str(getattr(hit, "section", "") or getattr(hit, "title", "") or "")


def _content_hits(question: str, texts) -> int:
    """问题里有多少个"有内容"的二元组出现在候选段落中。"""
    q = _bigrams(question) - _SKIP_GRAMS
    if not q:
        return 0
    ctx = _bigrams("".join(_clean_text(t)[:600] for t in texts))
    return len(q & ctx)


def _merge(*groups) -> list:
    """合并候选并去重（按 id 或正文前 60 字）。"""
    seen, out = set(), []
    for group in groups:
        for h in group:
            key = getattr(h, "id", None)
            if key is None or key == -1:
                key = _clean_text(_hit_text(h))[:60]
            if key in seen:
                continue
            seen.add(key)
            out.append(h)
    return out


@dataclass
class Answer:
    question: str
    text: str
    citations: list[dict] = field(default_factory=list)
    refused: bool = False
    mode: str = "extractive"
    latency: float = 0.0
    best_score: float = 0.0
    warning: str = ""

    def to_log(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "mode": self.mode,
            "refused": self.refused,
            "latency": round(self.latency, 3),
            "best_score": round(self.best_score, 3),
            "top_doc": self.citations[0]["doc"] if self.citations else "",
            "top_section": self.citations[0]["section"] if self.citations else "",
        }


def _hint_sections(hits) -> str:
    sections = []
    for h in hits[:3]:
        s = _hit_section(h)
        if s and s not in sections:
            sections.append(s)
    if not sections:
        return ""
    return "\n\n知识库中可能相近的主题：" + "、".join(f"「{s}」" for s in sections)


def _as_citation(hit) -> dict:
    """引用结构要带全 cosine/overlap：页面的引用条会展示这两项，缺了就是 KeyError。"""
    return {
        "doc": str(getattr(hit, "doc", "")),
        "section": _hit_section(hit),
        "text": _clean_text(_hit_text(hit)),
        "score": round(float(getattr(hit, "score", 0.0) or 0.0), 4),
        "cosine": round(float(getattr(hit, "cosine", 0.0) or 0.0), 4),
        "overlap": round(float(getattr(hit, "overlap", 0.0) or 0.0), 4),
    }


def _compose(hits, limit: int = ANSWER_CHUNKS) -> str:
    """整段原文作答：列表型答案分散在好几句里，按句摘录会漏要点。"""
    parts = []
    for h in hits[:limit]:
        text = _clean_text(_hit_text(h))
        if text:
            parts.append(text[:700])
    return "\n\n".join(parts)


def answer_question(
    question: str,
    kb: KnowledgeBase,
    settings: Settings,
    generator: BaseGenerator | None = None,
) -> Answer:
    t0 = time.perf_counter()
    question = (question or "").strip()

    if not question:
        return Answer(question="", text="请输入你的问题。", refused=True, mode="empty")

    retrieval = kb.search(
        question,
        top_k=max(int(getattr(settings, "top_k", 0) or 0), VEC_TOP_K),
        threshold=0.0,
        cosine_weight=settings.cosine_weight,
    )
    vec_hits = list(retrieval.hits or [])
    lex_hits = _lex_retrieve(question, kb)
    hits = _merge(lex_hits, vec_hits)

    # 拒答判定（一）：问题问的实体在库里只有一句顺带提及、也没有对应文档，直接拒答。
    # 例：「怎么申请国家奖学金」——库里只有《国家助学金管理办法》里"可同时申请国家奖学金"一句。
    entity = _missing_doc_entity(question, kb)
    if entity:
        titled = any(
            entity in _hit_section(h) or entity in str(getattr(h, "doc", ""))
            for h in hits[:3]
        )
        if not titled:
            return Answer(
                question=question,
                text=(
                    f"知识库中暂未收录与「{entity}」相关的专门文件，无法据此作答。"
                    "建议先上传对应的管理办法/通知后再检索。"
                ),
                citations=[],
                refused=True,
                mode="refusal",
                latency=time.perf_counter() - t0,
                best_score=retrieval.best_score,
            )

    # 拒答判定（二）：词面那一路捞到东西，说明库里确实写了；否则退回向量那一路，
    # 但要"字面证据足够多"（至少 4 个内容词命中）才答，避免校歌、天气这种问题被凑出来。
    if not lex_hits:
        texts = [_hit_text(h) for h in hits[:5]]
        strong = _content_hits(question, texts) >= 4
        if not strong:
            return Answer(
                question=question,
                text=REFUSAL_TEXT + _hint_sections(vec_hits),
                citations=[],
                refused=True,
                mode="refusal",
                latency=time.perf_counter() - t0,
                best_score=retrieval.best_score,
            )

    gen = generator or resolve_generator(settings)
    mode, warning, text = gen.name, "", ""
    if gen.name.startswith("extractive"):
        text = _compose(hits)
    else:
        try:
            text = gen.generate(question, hits[:5])
        except LLMError as exc:
            mode = "extractive(fallback)"
            warning = f"{exc}；已自动降级为检索直出模式。"
            text = _compose(hits)

    text = _clean_text(text)
    refused = looks_like_refusal(text)
    citations = [] if refused else [_as_citation(h) for h in hits[:ANSWER_CHUNKS]]
    return Answer(
        question=question,
        text=text,
        citations=citations,
        refused=refused,
        mode=mode,
        latency=time.perf_counter() - t0,
        best_score=retrieval.best_score,
        warning=warning,
    )
