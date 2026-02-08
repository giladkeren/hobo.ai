"""Simulate a KB Q&A query locally without going through WhatsApp.

Usage:
    python scripts/simulate_query.py "מה הנושאים שדיברנו עליהם בשבועיים האחרונים?"
    python scripts/simulate_query.py "summarize last month" --group-jid 972548155774-1503655542@g.us
"""

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import get_settings  # noqa: E402
from handler.knowledge_base_answers import TimeRange  # noqa: E402
from pydantic_ai import Agent  # noqa: E402
from search.hybrid_search import (  # noqa: E402
    format_search_results_for_prompt,
    hybrid_search,
)
from services.prompt_manager import prompt_manager  # noqa: E402
from utils.voyage_embed_text import voyage_embed_text  # noqa: E402
from voyageai.client_async import AsyncClient  # noqa: E402


async def simulate(query: str, group_jid: str) -> None:
    settings = get_settings()
    engine = create_async_engine(settings.db_uri)
    async_session = async_sessionmaker(
        engine, expire_on_commit=False, class_=AsyncSession
    )
    embedding_client = AsyncClient(
        api_key=settings.voyage_api_key, max_retries=settings.voyage_max_retries
    )

    async with async_session() as session:
        # Step 1: Extract time range
        print("=" * 60)
        print(f"Query: {query}")
        print(f"Group: {group_jid}")
        print("=" * 60)

        now = datetime.now(timezone.utc)
        time_range_agent = Agent(
            model="anthropic:claude-haiku-4-5-20251001",
            system_prompt=(
                f"Extract the time range from the user's query. "
                f"Today is {now.strftime('%Y-%m-%d')}. "
                f"Return since/until as ISO datetime strings. "
                f"Examples: 'last week' → since=7 days ago, until=now. "
                f"'last month' → since=30 days ago, until=now. "
                f"'yesterday' → since=yesterday 00:00, until=now. "
                f"If no time reference, return both as null."
            ),
            output_type=TimeRange,
        )
        time_result = await time_range_agent.run(query)
        time_range = time_result.output
        print(f"\n[1] Time Range: since={time_range.since}, until={time_range.until}")

        # Step 2: Rephrase
        rephrase_agent = Agent(
            model=settings.model_name,
            system_prompt=prompt_manager.render("rephrase.j2", my_jid="bot"),
        )
        rephrased = await rephrase_agent.run(query)
        print(f"\n[2] Rephrased: {rephrased.output}")

        # Step 3: Embed
        embedded = (await voyage_embed_text(embedding_client, [rephrased.output]))[0]
        print(f"\n[3] Embedding: [{len(embedded)} dimensions]")

        # Step 4: Hybrid search
        vector_limit = 30 if time_range.since else 10
        results = await hybrid_search(
            session=session,
            query=query,
            query_embedding=embedded,
            group_jids=[group_jid],
            vector_limit=vector_limit,
            messages_per_topic=5,
            since=time_range.since,
            until=time_range.until,
        )
        print(f"\n[4] Search Results: {len(results)} topics found")
        for i, r in enumerate(results):
            date = (
                r.topic.start_time.strftime("%Y-%m-%d") if r.topic.start_time else "?"
            )
            print(
                f"    {i + 1}. [{date}] {r.topic.subject} "
                f"(distance={r.vector_distance:.3f}, msgs={len(r.messages)})"
            )

        # Step 5: Format for prompt
        formatted = format_search_results_for_prompt(results)
        print(f"\n[5] Formatted prompt ({len(formatted)} chars):")
        print("-" * 60)
        # Show first 2000 chars
        print(formatted[:2000])
        if len(formatted) > 2000:
            print(f"... [{len(formatted) - 2000} more chars]")
        print("-" * 60)

        # Step 6: Generate response
        gen_agent = Agent(
            model=settings.model_name,
            system_prompt=prompt_manager.render("rag.j2"),
        )
        prompt = f"""
        @User: {query}

        # Related Topics:
        {formatted}
        """
        gen_result = await gen_agent.run(prompt)
        print("\n[6] Bot Response:")
        print("=" * 60)
        print(gen_result.output)
        print("=" * 60)

    await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description="Simulate a KB Q&A query")
    parser.add_argument("query", help="The question to ask")
    parser.add_argument(
        "--group-jid",
        default="972548155774-1503655542@g.us",
        help="Group JID to search in",
    )
    args = parser.parse_args()
    asyncio.run(simulate(args.query, args.group_jid))


if __name__ == "__main__":
    main()
