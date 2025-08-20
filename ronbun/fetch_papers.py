# usage:
# python fetch_papers.py --query 脳波 --outdir downloads --lang ja --max 50
import argparse
import re
import time
from pathlib import Path
from typing import Iterator, Optional
import requests
from tqdm import tqdm

OPENALEX_BASE = "https://api.openalex.org/works"

def sanitize_filename(s: str, maxlen: int = 120) -> str:
    """日本語は残しつつ、Windows等でNGな文字を除去して長さを抑える"""
    s = re.sub(r"[\\/:*?\"<>|]", " ", s).strip()
    s = re.sub(r"\s+", " ", s)
    return (s[:maxlen]).strip()

def unique_path(base_path: Path) -> Path:
    """同名ファイルがあれば _2, _3... を付けて衝突回避"""
    if not base_path.exists():
        return base_path
    stem, suffix = base_path.stem, base_path.suffix
    i = 2
    while True:
        cand = base_path.with_name(f"{stem}_{i}{suffix}")
        if not cand.exists():
            return cand
        i += 1

def pick_pdf_url(work: dict) -> Optional[str]:
    """
    OpenAlexレスポンスからPDF URLを抽出。
    優先: best_oa_location.pdf_url -> primary_location.pdf_url -> locations[*].pdf_url
    """
    for key in ("best_oa_location", "primary_location"):
        loc = work.get(key) or {}
        pdf = (loc or {}).get("pdf_url")
        if pdf:
            return pdf
    for loc in (work.get("locations") or []):
        pdf = (loc or {}).get("pdf_url")
        if pdf:
            return pdf
    return None

def openalex_search(
    query: str,
    lang: Optional[str],
    year_from: Optional[int],
    year_to: Optional[int],
    max_results: int,
) -> Iterator[dict]:
    """
    OpenAlexでキーワード検索し、worksを逐次返す。
    OA限定・パラテキスト除外でPDF成功率を上げる。
    """
    params = {
        "search": query,
        "per_page": 200,  # リクエスト回数削減
        "sort": "relevance_score:desc",
        "cursor": "*",
    }

    filters = ["has_fulltext:true", "is_oa:true", "is_paratext:false"]
    if lang:
        filters.append(f"language:{lang}")
    if year_from:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to:
        filters.append(f"to_publication_date:{year_to}-12-31")
    params["filter"] = ",".join(filters)

    headers = {"User-Agent": "PaperFetcher/1.0 (contact: your_email@example.com)"}

    fetched = 0
    backoff = 1.0  # 429/5xx対策：指数バックオフ
    while True:
        try:
            r = requests.get(OPENALEX_BASE, params=params, headers=headers, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff)
                backoff = min(backoff * 2, 32)
                continue
            r.raise_for_status()
            backoff = 1.0
        except requests.RequestException:
            time.sleep(backoff)
            backoff = min(backoff * 2, 32)
            continue

        data = r.json()
        results = data.get("results", [])
        for w in results:
            yield w
            fetched += 1
            if fetched >= max_results:
                return
        next_cursor = data.get("meta", {}).get("next_cursor")
        if not next_cursor:
            return
        params["cursor"] = next_cursor
        time.sleep(0.2)  # マナー休止

def get_first_author(work: dict) -> str:
    auths = work.get("authorships") or []
    if not auths:
        return "Unknown"
    name = (auths[0].get("author") or {}).get("display_name") or "Unknown"
    return re.sub(r"\s+", " ", name)

def build_filename(work: dict) -> str:
    year = work.get("publication_year") or "n.d."
    title = work.get("title") or "untitled"
    first_author = get_first_author(work)
    short_title = title[:50]  # タイトルを先頭50文字だけ使う
    base = f"{year}_{first_author}_{short_title}"
    return sanitize_filename(base) + ".pdf"

def download_pdf(url: str, dest_path: Path, session: requests.Session) -> bool:
    try:
        with session.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
            resp.raise_for_status()
            ctype = (resp.headers.get("Content-Type") or "").lower()
            # 一部サイトはoctet-streamで返すので許容
            if ("pdf" not in ctype) and (not url.lower().endswith(".pdf")) and ("octet-stream" not in ctype):
                return False
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest_path.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 64):
                    if chunk:
                        f.write(chunk)
            tmp.replace(dest_path)
            return True
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser(description="OpenAlexからOA PDFを収集して保存")
    ap.add_argument("--query", required=True, help="検索キーワード（例: 脳波）")
    ap.add_argument("--outdir", default="downloads", help="保存先ルートディレクトリ")
    ap.add_argument("--max", type=int, default=100, help="最大取得件数")
    ap.add_argument("--lang", default=None, help="言語フィルタ（例: ja, en）")
    ap.add_argument("--year-from", type=int, default=None)
    ap.add_argument("--year-to", type=int, default=None)
    ap.add_argument("--email", default="your_email@example.com", help="連絡先（User-Agent用）")
    args = ap.parse_args()

    root = Path(args.outdir) / args.query
    root.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": f"PaperFetcher/1.0 (contact: {args.email})"})

    seen_ids = set()
    works_iter = openalex_search(
        query=args.query,
        lang=args.lang,
        year_from=args.year_from,
        year_to=args.year_to,
        max_results=args.max,
    )

    successes = 0
    total = 0
    with tqdm(unit="paper") as pbar:
        for w in works_iter:
            total += 1
            work_id = w.get("id") or w.get("doi") or w.get("title")
            if work_id in seen_ids:
                pbar.set_postfix_str("dup")
                pbar.update(1)
                continue
            seen_ids.add(work_id)

            pdf_url = pick_pdf_url(w)
            if not pdf_url:
                pbar.set_postfix_str("no_pdf_url")
                pbar.update(1)
                continue

            fname = build_filename(w)
            dest = unique_path(root / fname)  # 重複名回避

            if dest.exists():
                pbar.set_postfix_str("exists")
                pbar.update(1)
                continue

            ok = download_pdf(pdf_url, dest, session)
            if ok:
                successes += 1
                pbar.set_postfix_str("saved")
            else:
                pbar.set_postfix_str("skip_nonpdf_or_error")
            pbar.update(1)
            time.sleep(0.1)  # マナー休止

    print(f"\nDone. tried={total}, saved={successes}, out={root}")

if __name__ == "__main__":
    main()
