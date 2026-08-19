"""Official FPL / FPL Draft adapters.

Every response is persisted to the immutable snapshot store before use.
The Draft league-details endpoint is undocumented: it stays isolated behind
DraftLeagueAdapter and the whole system works without it (manual fallback).
"""
from __future__ import annotations

from fplq.config import load_settings
from fplq.ingest.http import FetchError, get_json
from fplq.ingest.snapshots import SnapshotStore


class SchemaDriftWarning(RuntimeWarning):
    pass


def _fetch_and_snapshot(store: SnapshotStore, url: str, source: str,
                        season: str, settings: dict) -> tuple[object, object]:
    http = settings.get("http", {})
    payload, status = get_json(
        url,
        connect_timeout=http.get("connect_timeout", 5),
        read_timeout=http.get("read_timeout", 20),
        retries=http.get("retries", 3),
        backoff_base=http.get("backoff_base", 0.5),
    )
    known = store.known_fingerprints(source)
    meta = store.save(payload, source=source, endpoint=url, season=season,
                      http_status=status)
    drift = bool(known) and meta.schema_fingerprint not in known
    return payload, {"meta": meta, "schema_drift": drift}


class FplAdapter:
    """Official FPL game API (documented, public)."""

    def __init__(self, store: SnapshotStore | None = None, settings: dict | None = None):
        self.settings = settings or load_settings()
        self.store = store or SnapshotStore()
        self.season = self.settings["season"]

    def fetch_bootstrap(self):
        return _fetch_and_snapshot(
            self.store, self.settings["sources"]["fpl_bootstrap"],
            "fpl_bootstrap", self.season, self.settings)

    def fetch_fixtures(self):
        return _fetch_and_snapshot(
            self.store, self.settings["sources"]["fpl_fixtures"],
            "fpl_fixtures", self.season, self.settings)


class DraftBootstrapAdapter:
    """Official FPL Draft bootstrap (public, includes draft_rank)."""

    def __init__(self, store: SnapshotStore | None = None, settings: dict | None = None):
        self.settings = settings or load_settings()
        self.store = store or SnapshotStore()
        self.season = self.settings["season"]

    def fetch_bootstrap(self):
        return _fetch_and_snapshot(
            self.store, self.settings["sources"]["draft_bootstrap"],
            "draft_bootstrap", self.season, self.settings)


class DraftLeagueAdapter:
    """League-specific Draft state (UNDOCUMENTED endpoint).

    Kept isolated: failures raise FetchError and the caller must fall back to
    manual state. Never deeply coupled to the application.
    """

    def __init__(self, league_id: str, store: SnapshotStore | None = None,
                 settings: dict | None = None):
        self.settings = settings or load_settings()
        self.store = store or SnapshotStore()
        self.season = self.settings["season"]
        self.league_id = league_id

    def fetch_details(self):
        url = self.settings["sources"]["draft_league_details"].format(
            league_id=self.league_id)
        return _fetch_and_snapshot(self.store, url, "draft_league_details",
                                   self.season, self.settings)

    def fetch_choices(self):
        url = self.settings["sources"]["draft_choices"].format(
            league_id=self.league_id)
        return _fetch_and_snapshot(self.store, url, "draft_choices",
                                   self.season, self.settings)


__all__ = ["FplAdapter", "DraftBootstrapAdapter", "DraftLeagueAdapter",
           "FetchError", "SchemaDriftWarning"]
