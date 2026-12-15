"""What has OpenAI cost, per feature? Reads ai_tutor.usage_log (written by app/services/usage.py).

On the server:
    docker exec -e PYTHONPATH=/app ai-tutor-app-1 python scripts/usage_report.py --days 7
Locally: DATABASE_URL=... python scripts/usage_report.py

Costs are estimates from OpenAI's list prices (see app/services/usage.py): compare with the OpenAI dashboard.
"""
import argparse
import asyncio
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text  # noqa: E402

from app.db.base import AsyncSessionLocal  # noqa: E402


async def main(days: int, school: str | None) -> None:
    scope = "at > now() - make_interval(days => :days)" + (" AND school_id = :school" if school else "")
    params = {"days": days, **({"school": school} if school else {})}
    async with AsyncSessionLocal() as db:
        total = (await db.execute(text(
            f"SELECT count(*), coalesce(sum(est_usd),0), coalesce(sum(input_tokens),0), coalesce(sum(output_tokens),0), "
            f"count(*) FILTER (WHERE est_usd IS NULL) FROM ai_tutor.usage_log WHERE {scope}"), params)).one()
        by_feature = (await db.execute(text(
            f"SELECT feature, kind, count(*) calls, coalesce(sum(input_tokens),0) tin, coalesce(sum(output_tokens),0) tout, "
            f"coalesce(sum(est_usd),0) usd FROM ai_tutor.usage_log WHERE {scope} GROUP BY feature, kind ORDER BY usd DESC"), params)).all()
        by_day = (await db.execute(text(
            f"SELECT date_trunc('day', at)::date d, count(*) calls, coalesce(sum(est_usd),0) usd "
            f"FROM ai_tutor.usage_log WHERE {scope} GROUP BY 1 ORDER BY 1"), params)).all()
        # a "request" is a run_tool/ask_question call: its LLM calls are tagged with one feature; count LLM calls as a proxy
        llm_calls = (await db.execute(text(
            f"SELECT count(*) FROM ai_tutor.usage_log WHERE kind = 'llm' AND {scope}"), params)).scalar() or 0

    calls, usd, tin, tout, unpriced = total
    print(f"Last {days} day(s){' for school ' + school if school else ''}: {calls} OpenAI calls, "
          f"{tin:,} input + {tout:,} output tokens, estimated ${float(usd):.4f}"
          + (f"  ({unpriced} calls on a model with no price: not counted)" if unpriced else ""))
    print(f"\n{'feature':42} {'kind':10} {'calls':>6} {'in tok':>10} {'out tok':>9} {'est $':>9} {'$/call':>8}")
    for f, k, c, ti, to, u in by_feature:
        print(f"{f:42} {k:10} {c:6} {ti:10,} {to:9,} {float(u):9.4f} {float(u) / max(c, 1):8.5f}")
    print(f"\n{'day':12} {'calls':>7} {'est $':>9}")
    for d, c, u in by_day:
        print(f"{str(d):12} {c:7} {float(u):9.4f}")
    if llm_calls:
        print(f"\nAbout ${float(usd) / llm_calls * 1000:.2f} per 1,000 model calls (a tutor question is usually 2-3 calls).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--school", help="only this school id")
    a = p.parse_args()
    asyncio.run(main(a.days, a.school))
