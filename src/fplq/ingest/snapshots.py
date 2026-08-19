"""Immutable append-only raw snapshot store.

Every external response is persisted before any transformation.
Path layout: data/raw/{source}/{season}/{date}/{snapshot_id}.json
Metadata lives beside each payload as {snapshot_id}.meta.json and is also
appended to data/raw/snapshot_index.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from fplq.config import DATA_DIR


@dataclass(frozen=True)
class SnapshotMeta:
    snapshot_id: str
    source: str
    endpoint: str
    fetched_at_utc: str
    available_at_utc: str
    effective_at_utc: str
    season: str
    gameweek: int | None
    http_status: int | None
    sha256: str
    schema_fingerprint: str
    payload_path: str
    parser_version: str
    ingest_run_id: str
    parse_status: str


def schema_fingerprint(obj: object, max_depth: int = 3) -> str:
    """Stable fingerprint of the JSON structure (keys/types, not values)."""

    def shape(o: object, depth: int) -> object:
        if depth <= 0:
            return type(o).__name__
        if isinstance(o, dict):
            return {k: shape(v, depth - 1) for k, v in sorted(o.items())}
        if isinstance(o, list):
            return [shape(o[0], depth - 1)] if o else []
        return type(o).__name__

    blob = json.dumps(shape(obj, max_depth), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


class SnapshotStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else DATA_DIR / "raw"
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "snapshot_index.jsonl"

    def save(
        self,
        payload: object,
        *,
        source: str,
        endpoint: str,
        season: str,
        gameweek: int | None = None,
        http_status: int | None = 200,
        available_at_utc: datetime | None = None,
        effective_at_utc: datetime | None = None,
        parser_version: str = "1",
        ingest_run_id: str | None = None,
        parse_status: str = "ok",
    ) -> SnapshotMeta:
        for name, dt in (("available_at_utc", available_at_utc),
                         ("effective_at_utc", effective_at_utc)):
            if dt is not None and dt.tzinfo is None:
                raise ValueError(
                    f"{name} must be timezone-aware; a naive stamp would be "
                    "misread as UTC downstream and can leak future data")
        now = datetime.now(timezone.utc)
        snapshot_id = f"{now.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        day_dir = self.root / source / season.replace("/", "-") / now.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        payload_path = day_dir / f"{snapshot_id}.json"
        if payload_path.exists():
            raise FileExistsError(f"snapshot {payload_path} already exists (append-only store)")
        blob = json.dumps(payload, ensure_ascii=False)
        payload_path.write_text(blob)

        meta = SnapshotMeta(
            snapshot_id=snapshot_id,
            source=source,
            endpoint=endpoint,
            fetched_at_utc=now.isoformat(),
            available_at_utc=(available_at_utc or now).isoformat(),
            effective_at_utc=(effective_at_utc or now).isoformat(),
            season=season,
            gameweek=gameweek,
            http_status=http_status,
            sha256=hashlib.sha256(blob.encode()).hexdigest(),
            schema_fingerprint=schema_fingerprint(payload),
            payload_path=str(payload_path.relative_to(self.root)),
            parser_version=parser_version,
            ingest_run_id=ingest_run_id or uuid.uuid4().hex[:12],
            parse_status=parse_status,
        )
        (day_dir / f"{snapshot_id}.meta.json").write_text(json.dumps(asdict(meta), indent=2))
        with open(self.index_path, "a") as f:
            f.write(json.dumps(asdict(meta)) + "\n")
        return meta

    def list_snapshots(self, source: str | None = None) -> list[SnapshotMeta]:
        if not self.index_path.exists():
            return []
        out = []
        for line in self.index_path.read_text().splitlines():
            if not line.strip():
                continue
            m = SnapshotMeta(**json.loads(line))
            if source is None or m.source == source:
                out.append(m)
        return out

    def latest(self, source: str) -> SnapshotMeta | None:
        snaps = self.list_snapshots(source)
        return max(snaps, key=lambda m: m.fetched_at_utc) if snaps else None

    def load_payload(self, meta: SnapshotMeta) -> object:
        return json.loads((self.root / meta.payload_path).read_text())

    def known_fingerprints(self, source: str) -> set[str]:
        return {m.schema_fingerprint for m in self.list_snapshots(source)}
