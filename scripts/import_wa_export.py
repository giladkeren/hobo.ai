"""Import a WhatsApp chat export (.txt) into the database.

Usage:
    python scripts/import_wa_export.py <export_file> <group_jid> [--group-name "Name"]

The export file should be the standard WhatsApp "Export Chat" .txt format:
    [DD/MM/YY, HH:MM:SS] Sender Name: message text
"""

import argparse
import asyncio
import hashlib
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

# Add src to path so imports work
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import get_settings  # noqa: E402
from models import Group, Message, Sender, bulk_upsert, upsert  # noqa: E402

# Matches: [25/8/17, 03:05:42] Sender Name: message text
LINE_RE = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{2}:\d{2}:\d{2})\]\s(.+?):\s(.*)$"
)

# System messages start with U+200E (LTR mark)
SYSTEM_MSG_PREFIX = "\u200e"


def _make_sender_jid(sender_name: str) -> str:
    """Create a deterministic synthetic JID from a sender display name."""
    name_hash = hashlib.sha256(sender_name.encode()).hexdigest()[:12]
    return f"{name_hash}@import.local"


def _make_message_id(
    group_jid: str, timestamp: datetime, sender: str, text: str, index: int
) -> str:
    """Create a deterministic message ID from message attributes."""
    key = f"{group_jid}|{timestamp.isoformat()}|{sender}|{index}|{text[:50]}"
    return f"import_{hashlib.sha256(key.encode()).hexdigest()[:20]}"


def _parse_timestamp(date_str: str, time_str: str) -> datetime:
    """Parse DD/M/YY + HH:MM:SS into a timezone-aware datetime."""
    # Try 2-digit year first, then 4-digit
    for fmt in ("%d/%m/%y", "%d/%m/%Y"):
        try:
            dt = datetime.strptime(f"{date_str} {time_str}", f"{fmt} %H:%M:%S")
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date/time: {date_str} {time_str}")


def parse_export(file_path: Path) -> list[dict]:
    """Parse a WhatsApp export file into a list of message dicts.

    Returns list of {"timestamp": datetime, "sender": str, "text": str}.
    """
    messages: list[dict] = []

    with open(file_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            match = LINE_RE.match(line)

            if match:
                date_str, time_str, sender, text = match.groups()

                # Skip system messages (prefixed with LTR mark)
                if text.startswith(SYSTEM_MSG_PREFIX):
                    continue

                timestamp = _parse_timestamp(date_str, time_str)
                messages.append(
                    {"timestamp": timestamp, "sender": sender, "text": text}
                )
            elif messages:
                # Continuation line — append to previous message
                messages[-1]["text"] += "\n" + line

    return messages


async def import_messages(
    file_path: Path, group_jid: str, group_name: str | None
) -> None:
    settings = get_settings()
    engine = create_async_engine(settings.db_uri)
    async_session = async_sessionmaker(
        engine, expire_on_commit=False, class_=AsyncSession
    )

    parsed = parse_export(file_path)
    if not parsed:
        print("No messages found in export file.")
        return

    print(f"Parsed {len(parsed)} messages from {file_path.name}")

    # Collect unique senders
    unique_senders = {msg["sender"] for msg in parsed}
    print(
        f"Found {len(unique_senders)} unique senders: {', '.join(sorted(unique_senders))}"
    )

    # Earliest message timestamp for last_ingest (naive, matching DB column type)
    earliest = min(msg["timestamp"] for msg in parsed).replace(tzinfo=None)

    async with async_session() as session:
        # Upsert group
        display_name = group_name or file_path.stem
        group = Group(
            group_jid=group_jid,
            group_name=display_name,
            managed=True,
            last_ingest=earliest - timedelta(days=1),
            last_summary_sync=earliest - timedelta(days=1),
        )
        await upsert(session, group)
        print(f"Upserted group: {display_name} ({group_jid})")

        # Upsert senders
        sender_jid_map: dict[str, str] = {}
        for name in unique_senders:
            jid = _make_sender_jid(name)
            sender_jid_map[name] = jid
            await upsert(session, Sender(jid=jid, push_name=name))
        print(f"Upserted {len(sender_jid_map)} senders")

        # Build message records
        message_records = []
        for i, msg in enumerate(parsed):
            sender_jid = sender_jid_map[msg["sender"]]
            msg_id = _make_message_id(
                group_jid, msg["timestamp"], msg["sender"], msg["text"], i
            )
            message_records.append(
                Message(
                    message_id=msg_id,
                    timestamp=msg["timestamp"],
                    text=msg["text"],
                    chat_jid=group_jid,
                    sender_jid=sender_jid,
                    group_jid=group_jid,
                )
            )

        # Bulk upsert messages in batches
        batch_size = 500
        for i in range(0, len(message_records), batch_size):
            batch = message_records[i : i + batch_size]
            await bulk_upsert(session, batch)
            print(
                f"  Inserted messages {i + 1}-{min(i + batch_size, len(message_records))}"
            )

        await session.commit()

    await engine.dispose()
    print(f"Done. Imported {len(message_records)} messages into group {group_jid}")


def main():
    parser = argparse.ArgumentParser(
        description="Import a WhatsApp chat export into the database"
    )
    parser.add_argument("export_file", type=Path, help="Path to the .txt export file")
    parser.add_argument("group_jid", help="WhatsApp group JID (e.g. 120363xxx@g.us)")
    parser.add_argument(
        "--group-name", help="Display name for the group (defaults to filename)"
    )
    args = parser.parse_args()

    if not args.export_file.exists():
        print(f"Error: file not found: {args.export_file}")
        sys.exit(1)

    asyncio.run(import_messages(args.export_file, args.group_jid, args.group_name))


if __name__ == "__main__":
    main()
