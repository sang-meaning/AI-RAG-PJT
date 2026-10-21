"""위키백과 수집 — 후보 검색과 본문 받기. 받은 것은 캐시에 남겨 같은 요청을 다시 보내지 않는다.

실행 (터미널에서 맛보기, LLM 호출 없음):
    python -m data_prep.wiki                    # 기본 검색어 "현대 아반떼"
    python -m data_prep.wiki "하이브리드 자동차"
    같은 명령을 두 번 실행해 보세요. 두 번째는 위키에 요청하지 않고 캐시에서 읽습니다.

이 모듈은 '받아 오기'만 한다. 무엇을 검색하고 무엇을 색인할지는 정하지 않는다.
    무엇을 검색할지   프롬프트 1 (검색어 추출)        F2003
    무엇을 색인할지   프롬프트 2 (후보 선별)          F2004
    청킹 · 색인       Vector Store 영역               F2005

    search(검색어)  → 후보 목록 [{title, summary, url, pageid}]   ← 프롬프트 2에 보여 줄 '제목과 요약'
    fetch(제목)     → 본문 {title, url, pageid, text} 또는 None

명세 대응
    NF2002  같은 검색어 · 같은 문서는 캐시(data/cache)에서 읽는다.
    NF2006  User-Agent 에 연락처(WIKI_CONTACT)를 넣고, 호출 간격 · 재시도 규칙을 지킨다.
            연락처가 없으면 분당 10회로 제한된다. (수업 8단계에서 직접 측정)
"""

import hashlib
import html
import json
import os
import re
import sys
import time
from collections import Counter

import requests

import config

stats = Counter()          # 위키에 실제로 요청한 횟수(api) · 캐시에서 읽은 횟수(cache)
_last_call = 0.0           # 마지막 요청 시각 — 호출 간격을 지키는 데 쓴다


# ── 요청 ─────────────────────────────────────────────
def _user_agent() -> str:
    """'CarLab/0.1 (me@example.com) python-requests' — HTTP 헤더에는 영문만 들어갈 수 있다."""
    contact = os.environ.get("WIKI_CONTACT", "").strip()
    if contact and contact.isascii():
        return f"{config.WIKI_APP_NAME} ({contact}) python-requests"
    return f"{config.WIKI_APP_NAME} python-requests"


def has_contact() -> bool:
    return f"({os.environ.get('WIKI_CONTACT', '').strip()})" in _user_agent()


def _get(params: dict) -> dict:
    """MediaWiki API 를 한 번 호출한다. 간격을 지키고, 실패하면 간격을 늘려 다시 시도한다. (NF2006)"""
    global _last_call
    params = {**params, "format": "json", "formatversion": 2}
    headers = {"User-Agent": _user_agent()}
    wait = config.REQUEST_RETRY_WAIT
    last_error = ""

    for attempt in range(1, config.REQUEST_RETRIES + 1):
        gap = config.REQUEST_INTERVAL - (time.time() - _last_call)
        if gap > 0:
            time.sleep(gap)
        try:
            _last_call = time.time()
            res = requests.get(config.WIKI_API_URL, params=params, headers=headers, timeout=config.REQUEST_TIMEOUT)
            if res.status_code == 429:
                # 너무 자주 요청했다. 서버가 알려 준 시간만큼 기다린다.
                retry_after = res.headers.get("Retry-After", "")
                wait = max(wait, float(retry_after)) if retry_after.isdigit() else wait
                raise requests.HTTPError(response=res)
            res.raise_for_status()
            stats["api"] += 1
            return res.json()
        except requests.HTTPError as e:
            last_error = f"HTTP {e.response.status_code}"
        except requests.RequestException as e:
            last_error = type(e).__name__
        except ValueError:
            last_error = "JSON이 아닌 응답"

        if attempt < config.REQUEST_RETRIES:
            time.sleep(wait)
            wait *= 2

    raise RuntimeError(f"위키백과 요청 실패 ({last_error})")


# ── 캐시 (NF2002) ─────────────────────────────────────
def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write_json(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


def _page_cache_path(title: str):
    # 제목에는 파일 이름에 못 쓰는 글자(/ : ? 등)가 있을 수 있어 해시로 파일 이름을 만든다.
    return config.WIKI_PAGE_CACHE_DIR / f"{hashlib.sha1(title.encode('utf-8')).hexdigest()[:16]}.json"


# ── 다듬기 ───────────────────────────────────────────
def _plain(text: str) -> str:
    """검색 결과의 <span class="searchmatch"> 같은 태그와 &quot; 같은 엔티티를 지운다."""
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def clean_text(text: str) -> str:
    """본문에서 각주 · 외부 링크 같은 뒷부분을 잘라 내고 빈 줄을 정리한다."""
    names = "|".join(re.escape(n) for n in config.WIKI_CUT_SECTIONS)
    cut = re.search(rf"^=+\s*(?:{names})\s*=+\s*$", text, flags=re.MULTILINE)
    if cut:
        text = text[: cut.start()]
    text = re.sub(r"^(=+)\s*(.*?)\s*\1\s*$", r"\n## \2", text, flags=re.MULTILINE)   # == 역사 == → ## 역사
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ── 공개 함수 ─────────────────────────────────────────
def search(query: str, limit: int = config.WIKI_SEARCH_LIMIT) -> list[dict]:
    """검색어로 후보 문서를 찾는다. 본문은 받지 않고 제목 · 첫 문단 요약 · URL만 받는다.

    프롬프트 2는 이 '제목과 요약'만 보고 색인할 문서를 고른다.
    본문을 받기 전에 버릴 문서를 정하는 이유 — 외부 호출 수를 줄이기 위해서다. (명세서 2.4)
    """
    query = query.strip()
    cache = _read_json(config.WIKI_SEARCH_CACHE, {})
    key = f"{query}|{limit}"
    if key in cache:
        stats["cache"] += 1
        return cache[key]

    # generator=search 로 검색과 요약을 한 번의 요청으로 받는다.
    data = _get({
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": limit,
        "gsrnamespace": 0,
        "prop": "extracts|info",
        "exintro": 1,
        "explaintext": 1,
        "exsentences": 2,
        "exlimit": "max",
        "inprop": "url",
    })
    pages = data.get("query", {}).get("pages", [])
    pages.sort(key=lambda p: p.get("index", 0))      # 검색 순위대로
    results = [
        {
            "title": p["title"],
            "pageid": p["pageid"],
            "summary": _plain(p.get("extract", ""))[:300],
            "url": p.get("fullurl") or config.WIKI_PAGE_URL + p["title"].replace(" ", "_"),
        }
        for p in pages
    ]

    cache[key] = results
    _write_json(config.WIKI_SEARCH_CACHE, cache)
    return results


def fetch(title: str, min_len: int = config.WIKI_MIN_TEXT_LEN) -> dict | None:
    """문서 제목으로 본문 전체를 받는다. 없는 문서이거나 min_len 보다 짧으면 None.

    리다이렉트는 따라간다. 예) "BMW 3시리즈" → "BMW 3 시리즈"
    선택한 차 자체의 문서는 길이와 상관없이 색인해야 하므로(F2004) 호출하는 쪽에서 min_len=0 을 준다.
    """
    title = title.strip()
    path = _page_cache_path(title)
    cached = _read_json(path, None)
    if cached is not None:
        stats["cache"] += 1
        # 없는 문서였다는 것도 캐시한다 ({} 로 저장). 길이 기준은 캐시와 상관없이 매번 적용한다.
        return cached if cached and len(cached["text"]) >= min_len else None

    data = _get({
        "action": "query",
        "titles": title,
        "redirects": 1,
        "prop": "extracts|info",
        "explaintext": 1,
        "inprop": "url",
    })
    pages = data.get("query", {}).get("pages", [])
    page = pages[0] if pages else {}
    text = clean_text(page.get("extract", ""))

    if page.get("missing") or not text:
        _write_json(path, {})
        return None

    doc = {
        "title": page["title"],
        "pageid": page["pageid"],
        "url": page.get("fullurl") or config.WIKI_PAGE_URL + page["title"].replace(" ", "_"),
        "text": text,
        "source": "kowiki",
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_json(path, doc)
    return doc if len(text) >= min_len else None


# ── 맛보기 ───────────────────────────────────────────
def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    query = sys.argv[1] if len(sys.argv) > 1 else "현대 아반떼"
    if not has_contact():
        print("주의: .env 에 WIKI_CONTACT(영문 이메일)가 없습니다. 분당 10회로 제한됩니다.\n")

    try:
        candidates = search(query)
        print(f"검색어 '{query}' — 후보 {len(candidates)}건")
        for i, c in enumerate(candidates, 1):
            print(f"  {i}. {c['title']} — {c['summary'][:60]}")

        if candidates:
            doc = fetch(candidates[0]["title"])
            if doc:
                print(f"\n1번 본문: {doc['title']} · {len(doc['text'])}자 · {doc['url']}")
                print(doc["text"][:300] + " …")
    except RuntimeError as e:
        sys.exit(str(e))

    print(f"\n위키 요청 {stats['api']}회 · 캐시 사용 {stats['cache']}회")


if __name__ == "__main__":
    main()
