"""CFPB Consumer Complaint Database ingestion client (Hugging Face Parquet archive & CFPB API)."""

from __future__ import annotations

import calendar
import io
import time
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from rich.console import Console

from modelguard.config import DataConfig

console = Console()

PUBLIC_FIELDS = (
    "complaint_id",
    "date_received",
    "product",
    "sub_product",
    "issue",
    "sub_issue",
    "company_response",
    "submitted_via",
    "state",
    "timely",
    "complaint_what_happened",
)

HF_PARQUET_COLUMNS = [
    "complaint_id",
    "date_received",
    "product",
    "sub_product",
    "issue",
    "sub_issue",
    "company_response_to_consumer",
    "submitted_via",
    "state",
    "timely_response",
    "consumer_complaint_narrative",
]


def iter_month_ranges(start_month: str, end_month: str) -> list[tuple[str, str, str]]:
    """Generate (year_month, min_date, max_date) tuples inclusively."""
    sy, sm = map(int, start_month.split("-"))
    ey, em = map(int, end_month.split("-"))
    ranges: list[tuple[str, str, str]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        last_day = calendar.monthrange(y, m)[1]
        ym = f"{y:04d}-{m:02d}"
        ranges.append((ym, date(y, m, 1).isoformat(), date(y, m, last_day).isoformat()))
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return ranges


def _extract_hit(hit: dict[str, Any]) -> dict[str, Any] | None:
    src = hit.get("_source", {})
    narrative = (src.get("complaint_what_happened") or "").strip()
    if not narrative:
        return None
    record = {field: src.get(field) for field in PUBLIC_FIELDS}
    if not record["complaint_id"]:
        record["complaint_id"] = hit.get("_id")
    return record


def fetch_month_complaints(
    client: httpx.Client,
    api_url: str,
    min_date: str,
    max_date: str,
    size: int,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    """Fetch a bounded slice of narrative-bearing CFPB complaints via the Search API."""
    params = {
        "date_received_min": min_date,
        "date_received_max": max_date,
        "has_narrative": "true",
        "no_aggs": "true",
        "no_highlight": "true",
        "size": min(size, 1000),
        "sort": "created_date_desc",
    }
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.get(api_url, params=params)
            resp.raise_for_status()
            payload = resp.json()
            hits = payload.get("hits", {}).get("hits", [])
            return [r for h in hits if (r := _extract_hit(h)) is not None]
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 * attempt, 8.0))
    raise RuntimeError(f"Failed fetching CFPB data for {min_date}..{max_date}") from last_err


def _ingest_from_hf_parquet(cfg: DataConfig) -> pd.DataFrame:
    """
    Stream public archived CFPB Consumer Complaint Narrative Parquet shards from Hugging Face,
    collecting balanced monthly narrative cohorts across start_month..end_month.
    """
    target_months = {ym for ym, _, _ in iter_month_ranges(cfg.start_month, cfg.end_month)}
    per_month_cap = cfg.samples_per_month
    buckets: dict[str, list[pd.DataFrame]] = {ym: [] for ym in target_months}
    bucket_counts: dict[str, int] = dict.fromkeys(target_months, 0)

    headers = {"User-Agent": "Mozilla/5.0 (compatible; ModelGuard-Research/0.1)"}
    with httpx.Client(headers=headers, timeout=60.0, follow_redirects=True) as client:
        meta_resp = client.get(
            "https://datasets-server.huggingface.co/parquet",
            params={"dataset": cfg.hf_dataset},
        )
        meta_resp.raise_for_status()
        parquet_files = meta_resp.json().get("parquet_files", [])
        if not parquet_files:
            raise RuntimeError(f"No Parquet shards found for Hugging Face dataset {cfg.hf_dataset}")

        # Build scan order: stride first for broad temporal spread, then fill any remaining gaps
        stride = max(1, cfg.hf_shard_stride)
        primary = list(range(0, len(parquet_files), stride))
        secondary = [i for i in range(len(parquet_files)) if i not in set(primary)]
        scan_order = primary + secondary

        console.print(
            f"Scanning archived CFPB Parquet shards from [cyan]{cfg.hf_dataset}[/cyan] "
            f"({len(target_months)} target months, cap={per_month_cap}/month)..."
        )

        scanned = 0
        for idx in scan_order:
            unfilled = [m for m, cnt in bucket_counts.items() if cnt < per_month_cap]
            if not unfilled:
                break

            url = parquet_files[idx]["url"]
            resp = client.get(url)
            resp.raise_for_status()
            scanned += 1

            shard_df = pd.read_parquet(io.BytesIO(resp.content), columns=HF_PARQUET_COLUMNS)
            shard_df = shard_df.rename(
                columns={
                    "consumer_complaint_narrative": "complaint_what_happened",
                    "company_response_to_consumer": "company_response",
                    "timely_response": "timely",
                }
            )
            nar = shard_df["complaint_what_happened"].fillna("").astype(str).str.strip()
            shard_df = shard_df[nar.str.len() >= cfg.min_narrative_chars].copy()
            if shard_df.empty:
                continue

            shard_df["ym"] = shard_df["date_received"].astype(str).str.slice(0, 7)
            shard_df = shard_df[shard_df["ym"].isin(unfilled)].copy()
            if shard_df.empty:
                continue

            for ym, grp in shard_df.groupby("ym"):
                need = per_month_cap - bucket_counts[str(ym)]
                if need <= 0:
                    continue
                if len(grp) > need:
                    # Stratify mildly by product when subsampling a large month shard
                    grp = grp.sample(n=need, random_state=42)
                buckets[str(ym)].append(grp.drop(columns=["ym"]))
                bucket_counts[str(ym)] += len(grp)

            filled_months = sum(1 for c in bucket_counts.values() if c >= per_month_cap)
            if scanned % 6 == 0 or filled_months == len(target_months):
                total_collected = sum(bucket_counts.values())
                console.print(
                    f"  Scanned {scanned} shards | filled {filled_months}/{len(target_months)} months | "
                    f"collected {total_collected:,} real narratives"
                )

    frames = [frame for month_frames in buckets.values() for frame in month_frames]
    if not frames:
        raise RuntimeError("HF Parquet ingestion yielded zero narrative-bearing CFPB complaints.")

    df = pd.concat(frames, ignore_index=True)
    return df


def ingest_cfpb_data(cfg: DataConfig, force_refresh: bool = False) -> pd.DataFrame:
    """Download or load cached CFPB complaint narratives across the configured month span."""
    cache_path = Path(cfg.raw_cache_path)
    if cache_path.exists() and not force_refresh:
        console.print(f"[green]Loading cached CFPB dataset from {cache_path}[/green]")
        return pd.read_parquet(cache_path)

    if cfg.source == "local_parquet":
        raise FileNotFoundError(f"Configured local_parquet cache not found: {cache_path}")

    if cfg.source == "cfpb_hf_parquet":
        df = _ingest_from_hf_parquet(cfg)
    else:
        month_ranges = iter_month_ranges(cfg.start_month, cfg.end_month)
        all_rows: list[dict[str, Any]] = []
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; ModelGuard-Research/0.1)",
            "Accept": "application/json",
        }
        with httpx.Client(headers=headers, timeout=45.0, follow_redirects=True) as client:
            for _ym, dmin, dmax in month_ranges:
                rows = fetch_month_complaints(
                    client=client,
                    api_url=cfg.api_url,
                    min_date=dmin,
                    max_date=dmax,
                    size=cfg.samples_per_month,
                )
                all_rows.extend(rows)
                time.sleep(0.15)
        df = pd.DataFrame(all_rows)

    if df.empty:
        raise RuntimeError("CFPB ingestion returned zero complaint records.")

    df["complaint_id"] = df["complaint_id"].astype(str)
    df = df.drop_duplicates(subset=["complaint_id"]).reset_index(drop=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    console.print(f"[green]Saved {len(df):,} raw CFPB complaints to {cache_path}[/green]")
    return df
