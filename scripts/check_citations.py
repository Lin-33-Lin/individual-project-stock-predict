"""检查引用结构字段是否齐全（页面引用条要用 score/cosine/overlap）。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_settings
from src.kb import KnowledgeBase
from src.rag import answer_question

QS = ["考试时没带有效证件会有什么后果？", "怎么申请国家奖学金？", "休假期间还享受在校学生待遇吗？"]

settings = load_settings()
kb = KnowledgeBase(settings).load_or_build()
ok = True
for q in QS:
    a = answer_question(q, kb, settings)
    print(f"Q: {q} | refused={a.refused} | cites={len(a.citations)}")
    for c in a.citations:
        missing = [k for k in ("doc", "section", "text", "score", "cosine", "overlap") if k not in c]
        if missing:
            ok = False
            print("   缺字段:", missing)
        else:
            print(f"   字段齐全 score={c['score']} cosine={c['cosine']} overlap={c['overlap']}")
print("结果:", "OK" if ok else "有缺失")