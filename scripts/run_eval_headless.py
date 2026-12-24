"""离线跑一遍评估测试集，控制台直接打印指标，用于改代码后快速验数。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EVAL_DIR, load_settings  # noqa: E402
from src.evaluation import run_eval, summarize  # noqa: E402
from src.kb import KnowledgeBase  # noqa: E402
from src.llm import resolve_generator  # noqa: E402


def main() -> None:
    settings = load_settings()
    kb = KnowledgeBase(settings).load_or_build()
    testset = pd.read_csv(EVAL_DIR / "testset.csv", encoding="utf-8-sig")
    gen = resolve_generator(settings)
    df = run_eval(kb, settings, testset, gen)
    sm = summarize(df)
    print("= 指标 =")
    for k, v in sm.items():
        print(f"  {k}: {v}")
    df.to_csv(EVAL_DIR / "last_eval.csv", index=False, encoding="utf-8-sig")

    print("\n= 明细 =")
    cols = [c for c in ("question", "is_in_scope", "refused", "correct", "kw_hit", "kw_total") if c in df.columns]
    for row in df[cols].itertuples(index=False):
        vals = list(row)
        print("  ", " | ".join(str(v) for v in vals))


if __name__ == "__main__":
    main()