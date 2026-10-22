"""외부 문서 색인 (RAG 2) — 수집한 본문을 청킹해 car_docs 컬렉션에 넣는다. (F2005)

    index_document(item, doc, query)   본문 1건을 청크로 나눠 색인하고, 넣은 청크 수를 돌려준다
    indexed_titles(item_id)            이 차에 대해 이미 색인한 문서 제목들
    collected_queries(item_id)         이 차에 대해 이미 수집한 검색어들 (NF2002)
    remember_queries(item_id, 검색어)   수집을 마친 검색어를 기록한다
    rechunk_all()                      이미 색인한 문서를 지금 청크 설정으로 다시 나눠 색인한다

실행 (청크 크기 · 중복을 바꾼 뒤, 프로젝트 폴더에서):
    python -m store.index_docs --rechunk
    위키 본문은 캐시에서 읽으므로 위키 요청 · LLM 호출이 없다. (임베딩만 다시 한다)

청크 규칙
    크기 · 중복 길이는 config.CHUNK_SIZE / CHUNK_OVERLAP 에서 바꾼다. (코드에 숫자를 쓰지 않는다)
    소제목(## 1세대)과 빈 줄을 먼저 경계로 삼아, 문단이 가능한 한 통째로 한 청크에 들어가게 한다.
    청크 ID = "항목ID:문서ID:순번"   예) hyundai_avante:100069:3
        → 두 차가 같은 문서(예: 하이브리드 자동차)를 수집해도 서로 덮어쓰지 않는다.
        → 같은 차가 같은 문서를 다시 넣으면 덮어쓰기만 일어난다.
    청크마다 문서 제목 · 원문 URL · 관련 항목을 메타데이터로 저장한다. (근거 표시 — F2008)
    목차 청크 — 문서마다 소제목을 순서대로 모은 청크를 하나 더 넣는다. ID = "항목ID:문서ID:toc"
        → "몇 세대까지 나왔어?"처럼 문서 전체 구조를 묻는 질문은 본문 청크 하나로는 답할 수 없다.
          (실험: 쏘나타 3만 자 · 56청크에서 "8세대(DN8)" 청크가 검색되지 않으면 마지막 세대를 알 수 없었다)

수집한 검색어 기록은 data/cache/collected.json 에 둔다.
Vector DB(data/chroma)를 지웠는데 기록만 남아 있으면 수집을 건너뛰게 되므로,
그 차의 청크가 0건이면 기록도 없는 것으로 본다.
"""

import json
from datetime import datetime
from functools import lru_cache

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from store.vectorstore import get_store


# 소제목 → 빈 줄 → 줄바꿈 → 문장 순서로 자른다. 세대 · 섹션이 가능한 한 통째로 한 청크에 들어가게. (설정 실험도 같은 기준을 쓴다)
SEPARATORS = ["\n## ", "\n\n", "\n", ". ", " ", ""]


@lru_cache(maxsize=1)
def get_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=SEPARATORS,
    )


def _collection():
    return get_store(config.DOCS_COLLECTION)._collection


# ── 이미 색인한 것 ────────────────────────────────────
def indexed_titles(item_id: str) -> set[str]:
    got = _collection().get(where={"item_id": item_id}, include=["metadatas"])
    return {meta["doc_title"] for meta in got["metadatas"]}


def item_chunk_count(item_id: str) -> int:
    return len(_collection().get(where={"item_id": item_id}, include=[])["ids"])


def _read_registry() -> dict:
    try:
        with open(config.COLLECTED_REGISTRY, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def collected_queries(item_id: str) -> set[str]:
    if item_chunk_count(item_id) == 0:
        return set()
    return set(_read_registry().get(item_id, []))


def _write_registry(registry: dict) -> None:
    config.COLLECTED_REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    with open(config.COLLECTED_REGISTRY, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=1)


def remember_queries(item_id: str, queries: list[str]) -> None:
    registry = _read_registry()
    registry[item_id] = sorted(set(registry.get(item_id, [])) | set(queries))
    _write_registry(registry)


def reset_item(item_id: str) -> int:
    """이 차의 문서 청크와 수집 기록을 지운다. 프롬프트 · 청크 설정을 바꿔 다시 비교할 때 쓴다.

    위키 본문 캐시(data/cache/wiki_pages)는 남기므로 다시 수집해도 위키 요청은 늘지 않는다.
    지운 청크 수를 돌려준다.
    """
    ids = _collection().get(where={"item_id": item_id}, include=[])["ids"]
    if ids:
        _collection().delete(ids=ids)
    registry = _read_registry()
    registry.pop(item_id, None)
    _write_registry(registry)
    return len(ids)


# ── 색인 ─────────────────────────────────────────────
# 목차에서 뺄 소제목 — 세대마다 반복돼 목차를 길게만 만든다
TOC_SKIP = {"라인업", "제원", "각주", "같이 보기", "외부 링크"}
TOC_MIN_HEADINGS = 3                # 소제목이 이보다 적은 짧은 문서는 목차 청크를 만들지 않는다


def toc_text(doc: dict, text: str) -> str | None:
    """'## 1세대(Y)' 같은 소제목을 순서대로 모아 한 줄로 만든다. 소제목이 적으면 None."""
    headings = []
    for line in text.splitlines():
        if line.startswith("## "):
            h = line[3:].strip()
            if h and h not in TOC_SKIP and h not in headings:
                headings.append(h)
    if len(headings) < TOC_MIN_HEADINGS:
        return None
    return f"[{doc['title']}]\n목차 (문서의 소제목 순서): " + " · ".join(headings)


def index_document(item: dict, doc: dict, query: str, max_len: int | None = None) -> int:
    """본문 1건을 청킹해 car_docs 에 넣는다. 넣은 청크 수를 돌려준다.

    max_len 을 주면 앞에서부터 그 길이까지만 색인한다. (선택한 차 자체 문서는 자르지 않는다 — F2004)
    """
    text = doc["text"][:max_len] if max_len else doc["text"]
    chunks = get_splitter().split_text(text)
    if not chunks:
        return 0

    collected_at = datetime.now().isoformat(timespec="seconds")
    ids, texts, metas = [], [], []
    for i, chunk in enumerate(chunks):
        ids.append(f"{item['item_id']}:{doc['pageid']}:{i}")
        # 청크 앞에 문서 제목을 붙인다. "1세대는 …"처럼 주어가 빠진 청크도 무엇에 대한 내용인지 검색에 걸리게.
        texts.append(f"[{doc['title']}]\n{chunk}")
        metas.append({
            "item_id": item["item_id"],          # 검색 범위를 이 차로 좁히는 필터 (F2006)
            "item_title": item["title"],
            "doc_id": str(doc["pageid"]),
            "doc_title": doc["title"],
            "url": doc["url"],
            "source": doc.get("source", "kowiki"),
            "query": query,
            "chunk_index": i,
            "collected_at": collected_at,
        })

    toc = toc_text(doc, text)
    if toc:
        ids.append(f"{item['item_id']}:{doc['pageid']}:toc")
        texts.append(toc)
        metas.append({**metas[0], "chunk_index": "toc"})

    get_store(config.DOCS_COLLECTION).add_texts(texts=texts, metadatas=metas, ids=ids)
    return len(texts)


def rechunk_all() -> dict:
    """car_docs 의 차 → 문서 구성은 그대로 두고, 지금 청크 설정으로 다시 나눠 넣는다. 수집 기록도 그대로 둔다."""
    from data_prep import wiki
    from data_prep.build_items import load_items

    items = {i["item_id"]: i for i in load_items()}
    got = _collection().get(include=["metadatas"])
    docs = {}                                    # (item_id, doc_title) → 처음 수집할 때의 검색어
    for meta in got["metadatas"]:
        docs.setdefault((meta["item_id"], meta["doc_title"]), meta.get("query", meta["doc_title"]))
    if got["ids"]:
        for start in range(0, len(got["ids"]), 500):
            _collection().delete(ids=got["ids"][start:start + 500])

    stats = {"docs": 0, "chunks": 0, "missing": []}
    for (item_id, title), query in sorted(docs.items()):
        item, doc = items.get(item_id), wiki.fetch(title, min_len=0)
        if not item or not doc:
            stats["missing"].append(f"{item_id}:{title}")
            continue
        own = title == item["kowiki_title"]          # 차 자체 문서는 자르지 않는다 (F2004)
        stats["chunks"] += index_document(item, doc, query=query, max_len=None if own else config.WIKI_MAX_TEXT_LEN)
        stats["docs"] += 1
    return stats


if __name__ == "__main__":
    import sys

    from dotenv import load_dotenv

    load_dotenv()
    if "--rechunk" not in sys.argv:
        sys.exit("사용법: python -m store.index_docs --rechunk")
    before = _collection().count()
    out = rechunk_all()
    print(f"청크 {config.CHUNK_SIZE}/{config.CHUNK_OVERLAP} 로 다시 색인 — 문서 {out['docs']}건, 청크 {before} → {out['chunks']}개")
    if out["missing"]:
        print(f"  캐시에 없어 건너뛴 문서: {out['missing']}")
