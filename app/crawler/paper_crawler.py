import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import requests

ARXIV_API_URL = "http://export.arxiv.org/api/query"
S2_API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_API_URL = "https://api.openalex.org/works"
CROSSREF_API_URL = "https://api.crossref.org/works"
DEFAULT_FIELDS_S2 = (
    "title,abstract,year,venue,url,authors,externalIds,openAccessPdf"
)
DEFAULT_FIELDS_OPENALEX = "id,doi,title,abstract_inverted_index,publication_year,primary_location,authorships"
WINDOWS_RESERVED_CHARS = r'[<>:"/\\|?*]'


def _is_direct_run_without_args() -> bool:
    return len(sys.argv) <= 1


def _project_root_dir() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class CrawlConfig:
    queries: List[str]
    sources: List[str]
    from_year: Optional[int]
    to_year: Optional[int]
    max_results: int
    page_size: int
    min_delay_sec: float
    timeout_sec: float
    retries: int
    out_prefix: str
    out_formats: List[str]
    dedup_priority: List[str]
    report_path: str
    download_pdf: bool
    pdf_dir: str
    max_pdf_downloads: int
    semscholar_api_key: Optional[str]
    emit_ingest_docs: bool
    ingest_doc_dir: str
    ingest_auto_index: bool
    ingest_source_dir: str


def _safe_request(
    method: str,
    url: str,
    *,
    params: Optional[Dict] = None,
    headers: Optional[Dict] = None,
    timeout: float = 20.0,
    retries: int = 3,
    min_delay_sec: float = 1.0,
) -> requests.Response:
    backoff = 1.5
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.request(
                method=method,
                url=url,
                params=params,
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_sec = min_delay_sec * (backoff ** (attempt - 1))
                last_err = requests.HTTPError(f"HTTP {resp.status_code} for {method} {url} with params={params}")
                time.sleep(wait_sec)
                continue
            resp.raise_for_status()
            time.sleep(min_delay_sec)
            return resp
        except requests.RequestException as err:
            last_err = err
            wait_sec = min_delay_sec * (backoff ** (attempt - 1))
            time.sleep(wait_sec)
    raise RuntimeError(
        f"HTTP request failed after retries: method={method} url={url} params={params} error={last_err}"
    )


def _normalize_title(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text


def _extract_year(text: str) -> Optional[int]:
    if not text:
        return None
    m = re.search(r"(19|20)\d{2}", text)
    return int(m.group(0)) if m else None


def _safe_filename(text: str, max_len: int = 120) -> str:
    text = re.sub(WINDOWS_RESERVED_CHARS, "_", (text or "").strip())
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._")
    if not text:
        return "paper"
    return text[:max_len]


def _normalize_url(url: str) -> str:
    text = (url or "").strip().lower()
    if not text:
        return ""
    return text.rstrip("/")


def _infer_topic_tags(record: Dict) -> List[str]:
    # Lightweight rule tags for downstream routing/analysis.
    text = " ".join(
        [
            str(record.get("query", "") or ""),
            str(record.get("title", "") or ""),
            str(record.get("abstract", "") or ""),
            str(record.get("venue", "") or ""),
        ]
    ).lower()

    tags: List[str] = []
    fl_keywords = [
        "federated",
        "federation",
        "non-iid",
        "fedavg",
        "federated learning",
        "联邦学习",
    ]
    ad_keywords = [
        "autonomous driving",
        "self-driving",
        "av",
        "vehicular",
        "vehicle",
        "自动驾驶",
    ]
    its_keywords = [
        "intelligent transportation",
        "traffic",
        "trajectory",
        "transportation",
        "交通",
        "轨迹",
    ]

    if any(k in text for k in fl_keywords):
        tags.append("federated_learning")
    if any(k in text for k in ad_keywords):
        tags.append("autonomous_driving")
    if any(k in text for k in its_keywords):
        tags.append("intelligent_transportation")

    if not tags:
        tags.append("other")
    return tags


def _get_dedup_value(record: Dict, key_type: str) -> str:
    if key_type == "doi":
        return (record.get("doi") or "").strip().lower()
    if key_type == "title_norm":
        return _normalize_title(record.get("title") or "")
    if key_type == "url":
        return _normalize_url(record.get("url") or "")
    return ""


def _build_dedup_key(record: Dict, dedup_priority: List[str]) -> Dict:
    for key_type in dedup_priority:
        value = _get_dedup_value(record, key_type)
        if value:
            return {"type": key_type, "value": value}

    fallback = "{}:{}".format(
        record.get("source", "unknown"),
        record.get("paper_id") or _normalize_title(record.get("title") or "") or "unknown",
    )
    return {"type": "fallback", "value": fallback}


def _reconstruct_openalex_abstract(inv_idx: Optional[Dict]) -> str:
    if not isinstance(inv_idx, dict) or not inv_idx:
        return ""
    max_pos = -1
    for positions in inv_idx.values():
        if isinstance(positions, list) and positions:
            max_pos = max(max_pos, max(positions))
    if max_pos < 0:
        return ""
    words = [""] * (max_pos + 1)
    for token, positions in inv_idx.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int) and 0 <= pos <= max_pos:
                words[pos] = token
    return " ".join([w for w in words if w])


def _within_year_range(
    year: Optional[int], from_year: Optional[int], to_year: Optional[int]
) -> bool:
    if year is None:
        return True
    if from_year is not None and year < from_year:
        return False
    if to_year is not None and year > to_year:
        return False
    return True


def _fetch_arxiv_for_query(query: str, config: CrawlConfig) -> List[Dict]:
    records: List[Dict] = []
    fetched = 0

    while fetched < config.max_results:
        batch_size = min(config.page_size, config.max_results - fetched)
        params = {
            "search_query": f"all:{query}",
            "start": fetched,
            "max_results": batch_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        resp = _safe_request(
            "GET",
            ARXIV_API_URL,
            params=params,
            timeout=config.timeout_sec,
            retries=config.retries,
            min_delay_sec=config.min_delay_sec,
        )
        root = ET.fromstring(resp.text)

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)
        if not entries:
            break

        for entry in entries:
            title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
            abstract = (
                entry.findtext("atom:summary", default="", namespaces=ns) or ""
            ).strip()
            published = (
                entry.findtext("atom:published", default="", namespaces=ns) or ""
            ).strip()
            year = _extract_year(published)
            if not _within_year_range(year, config.from_year, config.to_year):
                continue

            id_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            paper_id = id_url.rsplit("/", 1)[-1] if id_url else ""
            authors = [
                (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
                for a in entry.findall("atom:author", ns)
            ]

            pdf_url = ""
            for link in entry.findall("atom:link", ns):
                if link.attrib.get("title") == "pdf":
                    pdf_url = link.attrib.get("href", "")
                    break
            if not pdf_url and paper_id:
                pdf_url = f"https://arxiv.org/pdf/{paper_id}.pdf"

            records.append(
                {
                    "source": "arxiv",
                    "query": query,
                    "paper_id": paper_id,
                    "title": title,
                    "abstract": abstract,
                    "year": year,
                    "venue": "arXiv",
                    "doi": "",
                    "url": id_url,
                    "pdf_url": pdf_url,
                    "authors": authors,
                }
            )

        fetched += len(entries)

    return records


def _fetch_semantic_scholar_for_query(query: str, config: CrawlConfig) -> List[Dict]:
    records: List[Dict] = []
    fetched = 0

    headers = {"User-Agent": "RagProjectCrawler/1.0"}
    if config.semscholar_api_key:
        headers["x-api-key"] = config.semscholar_api_key

    while fetched < config.max_results:
        batch_size = min(config.page_size, config.max_results - fetched)
        params = {
            "query": query,
            "offset": fetched,
            "limit": batch_size,
            "fields": DEFAULT_FIELDS_S2,
        }
        resp = _safe_request(
            "GET",
            S2_API_URL,
            params=params,
            headers=headers,
            timeout=config.timeout_sec,
            retries=config.retries,
            min_delay_sec=config.min_delay_sec,
        )
        payload = resp.json()
        data = payload.get("data", [])
        if not data:
            break

        for item in data:
            year = item.get("year")
            if not _within_year_range(year, config.from_year, config.to_year):
                continue

            ext_ids = item.get("externalIds", {}) or {}
            open_access_pdf = item.get("openAccessPdf") or {}
            pdf_url = open_access_pdf.get("url") if isinstance(open_access_pdf, dict) else ""

            records.append(
                {
                    "source": "semanticscholar",
                    "query": query,
                    "paper_id": item.get("paperId", ""),
                    "title": item.get("title", "") or "",
                    "abstract": item.get("abstract", "") or "",
                    "year": year,
                    "venue": item.get("venue", "") or "",
                    "doi": ext_ids.get("DOI", "") if isinstance(ext_ids, dict) else "",
                    "url": item.get("url", "") or "",
                    "pdf_url": pdf_url or "",
                    "authors": [a.get("name", "") for a in (item.get("authors") or [])],
                }
            )

        fetched += len(data)

    return records


def _fetch_openalex_for_query(query: str, config: CrawlConfig) -> List[Dict]:
    records: List[Dict] = []
    fetched = 0

    while fetched < config.max_results:
        batch_size = min(config.page_size, config.max_results - fetched)
        params = {
            "search": query,
            "per-page": batch_size,
            "page": (fetched // batch_size) + 1,
            "select": DEFAULT_FIELDS_OPENALEX,
            "sort": "publication_year:desc",
        }
        resp = _safe_request(
            "GET",
            OPENALEX_API_URL,
            params=params,
            timeout=config.timeout_sec,
            retries=config.retries,
            min_delay_sec=config.min_delay_sec,
        )
        payload = resp.json()
        data = payload.get("results", [])
        if not data:
            break

        for item in data:
            year = item.get("publication_year")
            if not _within_year_range(year, config.from_year, config.to_year):
                continue

            doi = (item.get("doi") or "").replace("https://doi.org/", "")
            loc = item.get("primary_location") or {}
            pdf_url = ""
            if isinstance(loc, dict):
                pdf_url = (loc.get("pdf_url") or "").strip()

            venue = ""
            if isinstance(loc, dict):
                source = loc.get("source") or {}
                if isinstance(source, dict):
                    venue = source.get("display_name", "") or ""

            records.append(
                {
                    "source": "openalex",
                    "query": query,
                    "paper_id": (item.get("id") or "").rsplit("/", 1)[-1],
                    "title": (item.get("title") or "").strip(),
                    "abstract": _reconstruct_openalex_abstract(item.get("abstract_inverted_index")),
                    "year": year,
                    "venue": venue,
                    "doi": doi,
                    "url": (item.get("id") or "").strip(),
                    "pdf_url": pdf_url,
                    "authors": [
                        (a.get("author") or {}).get("display_name", "")
                        for a in (item.get("authorships") or [])
                    ],
                }
            )
        fetched += len(data)

    return records


def _fetch_crossref_for_query(query: str, config: CrawlConfig) -> List[Dict]:
    records: List[Dict] = []
    fetched = 0

    while fetched < config.max_results:
        batch_size = min(config.page_size, config.max_results - fetched)
        filters: List[str] = []
        if config.from_year is not None:
            filters.append(f"from-pub-date:{config.from_year}-01-01")
        if config.to_year is not None:
            filters.append(f"until-pub-date:{config.to_year}-12-31")

        params = {
            "query": query,
            "rows": batch_size,
            "offset": fetched,
            "sort": "published",
            "order": "desc",
            "select": "DOI,title,URL,author,published-print,published-online,container-title,abstract,link",
        }
        if filters:
            params["filter"] = ",".join(filters)

        resp = _safe_request(
            "GET",
            CROSSREF_API_URL,
            params=params,
            timeout=config.timeout_sec,
            retries=config.retries,
            min_delay_sec=config.min_delay_sec,
        )
        payload = resp.json()
        data = ((payload.get("message") or {}).get("items") or [])
        if not data:
            break

        for item in data:
            title = ""
            if isinstance(item.get("title"), list) and item.get("title"):
                title = item["title"][0]

            year = None
            for key in ["published-print", "published-online"]:
                date_parts = ((item.get(key) or {}).get("date-parts") or [])
                if date_parts and isinstance(date_parts[0], list) and date_parts[0]:
                    year = date_parts[0][0]
                    break
            if not _within_year_range(year, config.from_year, config.to_year):
                continue

            venue = ""
            if isinstance(item.get("container-title"), list) and item.get("container-title"):
                venue = item["container-title"][0]

            links = item.get("link") or []
            pdf_url = ""
            for link in links:
                if "pdf" in (link.get("content-type") or "").lower():
                    pdf_url = link.get("URL", "")
                    break

            records.append(
                {
                    "source": "crossref",
                    "query": query,
                    "paper_id": item.get("DOI", ""),
                    "title": title,
                    "abstract": re.sub(r"<[^>]+>", " ", item.get("abstract", "") or "").strip(),
                    "year": year,
                    "venue": venue,
                    "doi": item.get("DOI", "") or "",
                    "url": item.get("URL", "") or "",
                    "pdf_url": pdf_url,
                    "authors": [
                        " ".join(
                            [x for x in [a.get("given", ""), a.get("family", "")] if x]
                        ).strip()
                        for a in (item.get("author") or [])
                    ],
                }
            )

        fetched += len(data)

    return records


def _get_source_fetcher(source: str):
    if source == "arxiv":
        return _fetch_arxiv_for_query
    if source == "semanticscholar":
        return _fetch_semantic_scholar_for_query
    if source == "openalex":
        return _fetch_openalex_for_query
    if source == "crossref":
        return _fetch_crossref_for_query
    raise ValueError(f"Unsupported source: {source}")


def crawl_metadata_with_failures(config: CrawlConfig) -> Tuple[List[Dict], List[Dict]]:
    results: List[Dict] = []
    failures: List[Dict] = []
    for query in config.queries:
        for source in config.sources:
            fetcher = _get_source_fetcher(source)
            try:
                results.extend(fetcher(query, config))
            except Exception as err:
                failure = {
                    "source": source,
                    "query": query,
                    "error": str(err),
                    "failed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                failures.append(failure)
                print(
                    "[crawler][warn] source fetch failed; continue with next source: "
                    f"source={source} query={query!r} error={err}"
                )
    return results, failures


def crawl_metadata(config: CrawlConfig) -> List[Dict]:
    # Keep backward-compatible return type for existing callers.
    results, _ = crawl_metadata_with_failures(config)
    return results


def deduplicate_records(
    records: Iterable[Dict], dedup_priority: Optional[List[str]] = None
) -> Tuple[List[Dict], Dict]:
    dedup_priority = dedup_priority or ["doi", "title_norm", "url"]
    seen: set = set()
    deduped: List[Dict] = []
    removed_by_type: Dict[str, int] = {}
    kept_by_type: Dict[str, int] = {}
    raw_count = 0

    for rec in records:
        raw_count += 1
        dedup_key = _build_dedup_key(rec, dedup_priority)
        key_type = dedup_key["type"]
        key_value = dedup_key["value"]
        key = (key_type, key_value)
        if key in seen:
            removed_by_type[key_type] = removed_by_type.get(key_type, 0) + 1
            continue

        seen.add(key)
        kept_by_type[key_type] = kept_by_type.get(key_type, 0) + 1
        out = dict(rec)
        out["dedup_key_type"] = key_type
        out["dedup_key_value"] = key_value
        deduped.append(out)

    stats = {
        "raw_count": raw_count,
        "deduped_count": len(deduped),
        "removed_count": raw_count - len(deduped),
        "removed_by_type": removed_by_type,
        "kept_by_type": kept_by_type,
        "dedup_priority": dedup_priority,
    }
    return deduped, stats


def enrich_records(records: Iterable[Dict]) -> List[Dict]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    enriched = []
    for rec in records:
        out = dict(rec)
        out["authors"] = "; ".join([a for a in (rec.get("authors") or []) if a])
        out["title_norm"] = _normalize_title(rec.get("title", ""))
        out["topic_tags"] = "; ".join(_infer_topic_tags(rec))
        out["dedup_key_type"] = out.get("dedup_key_type", "")
        out["dedup_key_value"] = out.get("dedup_key_value", "")
        out["collected_at"] = now
        enriched.append(out)
    return enriched


def export_dedup_report(path: str, report: Dict) -> None:
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def export_jsonl(path: str, records: Iterable[Dict]) -> None:
    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def export_csv(path: str, records: List[Dict]) -> None:
    _ensure_parent_dir(path)
    if not records:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        return

    headers = [
        "source",
        "query",
        "paper_id",
        "title",
        "abstract",
        "year",
        "venue",
        "doi",
        "url",
        "pdf_url",
        "authors",
        "topic_tags",
        "dedup_key_type",
        "dedup_key_value",
        "title_norm",
        "collected_at",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec.get(k, "") for k in headers})


def _markdown_doc_name(record: Dict, idx: int) -> str:
    key_type = (record.get("dedup_key_type") or "fallback").strip() or "fallback"
    key_value = (record.get("dedup_key_value") or "").strip()
    title = (record.get("title") or "paper").strip()
    candidate = key_value or title
    safe = _safe_filename(candidate, max_len=100)
    return f"{idx:05d}_{_safe_filename(key_type, max_len=24)}_{safe}.md"


def _record_to_markdown(record: Dict) -> str:
    fields = {
        "source": record.get("source", ""),
        "query": record.get("query", ""),
        "year": record.get("year", ""),
        "venue": record.get("venue", ""),
        "doi": record.get("doi", ""),
        "url": record.get("url", ""),
        "pdf_url": record.get("pdf_url", ""),
        "authors": record.get("authors", ""),
        "topic_tags": record.get("topic_tags", ""),
        "dedup_key_type": record.get("dedup_key_type", ""),
        "dedup_key_value": record.get("dedup_key_value", ""),
        "collected_at": record.get("collected_at", ""),
    }
    lines = [
        f"# {record.get('title', 'Untitled Paper')}",
        "",
        "## Metadata",
    ]
    for k, v in fields.items():
        lines.append(f"- **{k}**: {v}")

    lines.extend(
        [
            "",
            "## Abstract",
            record.get("abstract", "") or "",
            "",
            "## Notes",
            "- This file is auto-generated from crawler metadata for RAG ingestion.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def export_ingest_markdown_docs(out_dir: str, records: List[Dict]) -> int:
    os.makedirs(out_dir, exist_ok=True)
    exported = 0
    for idx, rec in enumerate(records, start=1):
        out_file = os.path.join(out_dir, _markdown_doc_name(rec, idx))
        content = _record_to_markdown(rec)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(content)
        exported += 1
    return exported


def _download_pdf(url: str, out_path: str, config: CrawlConfig) -> bool:
    if not url:
        return False

    try:
        resp = _safe_request(
            "GET",
            url,
            timeout=config.timeout_sec,
            retries=config.retries,
            min_delay_sec=config.min_delay_sec,
        )
        content_type = (resp.headers.get("Content-Type", "") or "").lower()
        starts_with_pdf_header = resp.content[:5] == b"%PDF-"
        url_looks_like_pdf = (url or "").lower().split("?")[0].endswith(".pdf")
        if (
            "application/pdf" not in content_type
            and not starts_with_pdf_header
            and not url_looks_like_pdf
        ):
            return False
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(resp.content)
        return True
    except Exception:
        return False


def maybe_download_pdfs(records: List[Dict], config: CrawlConfig) -> int:
    if not config.download_pdf:
        return 0

    downloaded = 0
    seen_pdf_urls = set()
    for rec in records:
        if config.max_pdf_downloads > 0 and downloaded >= config.max_pdf_downloads:
            break
        pdf_url = rec.get("pdf_url", "")
        if not pdf_url or pdf_url in seen_pdf_urls:
            continue
        seen_pdf_urls.add(pdf_url)

        paper_id = rec.get("paper_id") or urllib.parse.quote_plus(rec.get("title", "paper"))
        source = rec.get("source", "unknown")
        year = rec.get("year") or "na"
        title = _safe_filename(rec.get("title") or "paper")
        safe_paper_id = _safe_filename(str(paper_id))
        out_file = os.path.join(config.pdf_dir, f"{source}_{year}_{title}_{safe_paper_id}.pdf")
        if _download_pdf(pdf_url, out_file, config):
            downloaded += 1
    return downloaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crawl federated learning/autonomous driving papers from public APIs."
    )
    parser.add_argument(
        "--queries",
        type=str,
        default="federated learning,autonomous driving,vehicle trajectory prediction,intelligent transportation",
        help="Comma-separated queries.",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="arxiv,semanticscholar,openalex,crossref",
        help="Comma-separated sources: arxiv, semanticscholar, openalex, crossref",
    )
    parser.add_argument("--from-year", type=int, default=2020)
    parser.add_argument("--to-year", type=int, default=datetime.now(timezone.utc).year)
    parser.add_argument("--max-results", type=int, default=100)
    parser.add_argument("--page-size", type=int, default=20)
    parser.add_argument("--min-delay-sec", type=float, default=1.5)
    parser.add_argument("--timeout-sec", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--out-prefix", type=str, default="data/crawled/papers")
    parser.add_argument(
        "--out-formats",
        type=str,
        default="jsonl,csv",
        help="Comma-separated formats: jsonl,csv",
    )
    parser.add_argument(
        "--dedup-priority",
        type=str,
        default="doi,title_norm,url",
        help="Comma-separated dedup key priority, e.g. doi,title_norm,url",
    )
    parser.add_argument(
        "--report-path",
        type=str,
        default="",
        help="Path to dedup report JSON. Default: <out-prefix>.dedup_report.json",
    )
    parser.add_argument(
        "--download-pdf",
        action="store_true",
        help="Download open-access PDFs when url is available.",
    )
    parser.add_argument("--pdf-dir", type=str, default="data/crawled/pdfs")
    parser.add_argument(
        "--max-pdf-downloads",
        type=int,
        default=30,
        help="Maximum number of PDFs to download. 0 means no limit.",
    )
    parser.add_argument(
        "--semanticscholar-api-key",
        type=str,
        default=os.getenv("SEMANTIC_SCHOLAR_API_KEY", ""),
    )
    parser.add_argument(
        "--emit-ingest-docs",
        action="store_true",
        help="Export crawl records as markdown docs for ingestion.",
    )
    parser.add_argument(
        "--ingest-doc-dir",
        type=str,
        default="data/crawled/ingest_docs",
        help="Directory to write generated markdown docs.",
    )
    parser.add_argument(
        "--ingest-auto-index",
        action="store_true",
        help="Run ingestion automatically after exporting ingest docs.",
    )
    parser.add_argument(
        "--ingest-source-dir",
        type=str,
        default="",
        help="Optional source_dir passed to ingestion; defaults to --ingest-doc-dir.",
    )
    return parser.parse_args()


def _build_config(args: argparse.Namespace) -> CrawlConfig:
    queries = [q.strip() for q in args.queries.split(",") if q.strip()]
    sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    out_formats = [f.strip().lower() for f in args.out_formats.split(",") if f.strip()]
    dedup_priority = [k.strip().lower() for k in args.dedup_priority.split(",") if k.strip()]

    if not queries:
        raise ValueError("At least one query is required.")
    if not sources:
        raise ValueError("At least one source is required.")
    unsupported = [
        s
        for s in sources
        if s not in {"arxiv", "semanticscholar", "openalex", "crossref"}
    ]
    if unsupported:
        raise ValueError(f"Unsupported sources: {unsupported}")
    invalid_formats = [f for f in out_formats if f not in {"jsonl", "csv"}]
    if invalid_formats:
        raise ValueError(f"Unsupported output formats: {invalid_formats}")
    supported_dedup_keys = {"doi", "title_norm", "url"}
    invalid_dedup_keys = [k for k in dedup_priority if k not in supported_dedup_keys]
    if invalid_dedup_keys:
        raise ValueError(f"Unsupported dedup keys: {invalid_dedup_keys}")
    report_path = args.report_path.strip() or f"{args.out_prefix}.dedup_report.json"

    emit_ingest_docs = bool(args.emit_ingest_docs)
    ingest_auto_index = bool(args.ingest_auto_index)
    ingest_doc_dir = args.ingest_doc_dir
    ingest_source_dir = (args.ingest_source_dir or "").strip()
    download_pdf = bool(args.download_pdf)
    max_pdf_downloads = args.max_pdf_downloads
    max_results = args.max_results
    if _is_direct_run_without_args():
        # IDE direct-run convenience: one-click crawl -> markdown/PDF export -> auto ingest.
        project_root = _project_root_dir()
        crawled_dir = project_root / "data" / "crawled"
        max_results = 500
        emit_ingest_docs = True
        ingest_auto_index = True
        ingest_doc_dir = str(crawled_dir)
        ingest_source_dir = str(crawled_dir)
        download_pdf = True
        max_pdf_downloads = 100

    return CrawlConfig(
        queries=queries,
        sources=sources,
        from_year=args.from_year,
        to_year=args.to_year,
        max_results=max_results,
        page_size=args.page_size,
        min_delay_sec=args.min_delay_sec,
        timeout_sec=args.timeout_sec,
        retries=args.retries,
        out_prefix=args.out_prefix,
        out_formats=out_formats,
        dedup_priority=dedup_priority,
        report_path=report_path,
        download_pdf=download_pdf,
        pdf_dir=args.pdf_dir,
        max_pdf_downloads=max_pdf_downloads,
        semscholar_api_key=args.semanticscholar_api_key or None,
        emit_ingest_docs=emit_ingest_docs,
        ingest_doc_dir=ingest_doc_dir,
        ingest_auto_index=ingest_auto_index,
        ingest_source_dir=ingest_source_dir,
    )


class PaperCrawlerApp:
    """论文元数据抓取应用封装。"""

    def __init__(self) -> None:
        # CLI 应用本身无持久化状态，保留显式初始化函数。
        pass

    @staticmethod
    def parse_args() -> argparse.Namespace:
        return parse_args()

    @staticmethod
    def build_config(args: argparse.Namespace) -> CrawlConfig:
        return _build_config(args)

    @staticmethod
    def run(config: CrawlConfig) -> None:
        print("[crawler] start crawling metadata...")
        raw, failures = crawl_metadata_with_failures(config)
        deduped, dedup_stats = deduplicate_records(raw, config.dedup_priority)
        final_records = enrich_records(deduped)

        print(
            f"[crawler] done. raw={len(raw)} deduped={len(deduped)} sources={config.sources} queries={len(config.queries)}"
        )

        if "jsonl" in config.out_formats:
            jsonl_path = f"{config.out_prefix}.jsonl"
            export_jsonl(jsonl_path, final_records)
            print(f"[crawler] jsonl saved -> {jsonl_path}")

        if "csv" in config.out_formats:
            csv_path = f"{config.out_prefix}.csv"
            export_csv(csv_path, final_records)
            print(f"[crawler] csv saved -> {csv_path}")

        if config.emit_ingest_docs:
            exported = export_ingest_markdown_docs(config.ingest_doc_dir, final_records)
            print(f"[crawler] ingest docs saved -> {config.ingest_doc_dir} (count={exported})")

        report = {
            **dedup_stats,
            "sources": config.sources,
            "queries": config.queries,
            "failures": failures,
            "failed_source_query_count": len(failures),
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        export_dedup_report(config.report_path, report)
        print(f"[crawler] dedup report saved -> {config.report_path}")

        if failures:
            print(f"[crawler][warn] partial failures detected: {len(failures)}")

        downloaded = maybe_download_pdfs(final_records, config)
        if config.download_pdf:
            print(f"[crawler] pdf downloaded: {downloaded} files -> {config.pdf_dir}")

        if config.ingest_auto_index:
            ingest_source_dir = config.ingest_source_dir or config.ingest_doc_dir
            print(f"[crawler] auto indexing start -> source_dir={ingest_source_dir}")
            from app.ingestion.ingestion import ingest_documents_optimized

            ingest_documents_optimized(source_dir=ingest_source_dir)
            print("[crawler] auto indexing finished")

        print("[crawler] finished")


def main() -> None:
    app = PaperCrawlerApp()
    args = app.parse_args()
    config = app.build_config(args)
    app.run(config)


if __name__ == "__main__":
    main()

