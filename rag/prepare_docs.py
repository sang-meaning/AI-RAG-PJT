"""문서 준비 (RAG 2) — 질문이 들어올 때마다 필요한 위키 문서를 찾아 색인한다. (F2003 · F2004 · F2005)

    prepare_documents(항목, 질문, on_progress)  →  무엇을 검색하고 무엇을 색인했는지 보고서(dict)

흐름 (B 방식 — 매 질문마다 검색어를 뽑고, 이미 수집한 검색어는 건너뛴다)
    ① 프롬프트 1     차 + 질문 → 검색어 배열
    ② 거르기         이 차에 대해 이미 수집한 검색어는 뺀다 (NF2002). 남은 게 없으면 여기서 끝
    ③ 차 자체 문서   items.csv 의 kowiki_title — 선별 · 길이와 상관없이 항상 색인 (F2004)
    ④ 후보 모으기     새 검색어마다 위키 검색 → 제목 + 요약 (본문은 아직 안 받는다)
    ⑤ 프롬프트 2     후보 중 색인할 문서만 고른다
    ⑥ 본문 받기 · 청킹 · 색인   고른 문서만 받아 car_docs 에 넣는다
    ⑦ 기록           수집을 마친 검색어를 남긴다

실행 (프로젝트 폴더에서, LLM 2회 + 임베딩 사용):
    python -m rag.prepare_docs hyundai_avante "아반떼 하이브리드는 어떤 방식이야?"
    같은 명령을 한 번 더 실행하면 ②에서 끝난다. (검색어 추출 LLM 1회만 쓰고 수집 · 임베딩 없음)
    프롬프트 · 청크 설정을 바꿔 다시 비교하려면 --reset 을 붙인다. (그 차의 청크와 수집 기록만 지운다)
"""

import sys

import config
from data_prep import wiki
from rag.llm import ask, parse_json_array
from rag.prompts import QUERY_SYSTEM, QUERY_USER, SELECT_SYSTEM, SELECT_USER
from store.index_docs import (collected_queries, index_document, indexed_titles, item_chunk_count,
                              remember_queries, reset_item)


def extract_queries(item: dict, question: str) -> list[str]:
    """프롬프트 1 — 차 + 질문에서 위키 검색어를 뽑는다."""
    answer = ask(
        QUERY_SYSTEM.format(max_queries=config.MAX_QUERIES),
        QUERY_USER.format(
            title=item["title"], origin=item["origin"], body_type=item["body_type"],
            powertrains=item["meta"]["powertrains"], question=question,
        ),
    )
    return parse_json_array(answer)[: config.MAX_QUERIES]


def select_candidates(item: dict, question: str, candidates: list[dict]) -> list[str]:
    """프롬프트 2 — 후보(제목 · 요약) 중 색인할 문서 제목을 고른다. 목록에 없는 제목은 버린다."""
    listing = "\n".join(f"{i}. {c['title']} — {c['summary'] or '(요약 없음)'}" for i, c in enumerate(candidates, 1))
    answer = ask(
        SELECT_SYSTEM.format(max_docs=config.MAX_SELECTED_DOCS),
        SELECT_USER.format(title=item["title"], question=question, candidates=listing),
    )
    allowed = {c["title"] for c in candidates}
    picked = [t for t in parse_json_array(answer) if t in allowed]
    return list(dict.fromkeys(picked))[: config.MAX_SELECTED_DOCS]


def prepare_documents(item: dict, question: str, on_progress=print) -> dict:
    """질문 하나에 필요한 문서를 준비한다. 화면에는 on_progress 로 진행 상황을 알린다. (F2012)"""
    report = {
        "queries": [], "new_queries": [], "candidates": [], "selected": [], "dropped": [],
        "indexed": [], "chunks_added": 0, "skipped": False,
    }

    # ① 프롬프트 1 — 차 자체 문서 제목은 항상 검색 대상에 넣는다. (F2003)
    on_progress("검색어를 고르는 중…")
    own_title = item["kowiki_title"]
    queries = [own_title] + [q for q in extract_queries(item, question) if q != own_title]
    report["queries"] = queries

    # ② 이미 수집한 검색어는 건너뛴다. (NF2002)
    done = collected_queries(item["item_id"])
    new_queries = [q for q in queries if q not in done]
    report["new_queries"] = new_queries
    already = indexed_titles(item["item_id"])
    if not new_queries:
        report["skipped"] = True
        on_progress(f"이미 수집된 문서 {len(already)}건 사용")
        return report

    # ③ 차 자체 문서 — 어떤 제외 규칙보다 우선해 항상 색인한다. (F2004)
    if own_title not in already:
        on_progress(f"'{own_title}' 문서를 받는 중…")
        doc = wiki.fetch(own_title, min_len=0)
        if doc:
            report["chunks_added"] += index_document(item, doc, query=own_title)
            report["indexed"].append(doc["title"])
            already.add(doc["title"])

    # ④ 새 검색어마다 후보를 모은다. 이미 색인한 문서와 겹치는 후보는 뺀다.
    candidates, seen = [], set(already)
    for query in new_queries:
        if query == own_title:
            continue
        on_progress(f"위키백과에서 '{query}' 검색 중…")
        for c in wiki.search(query):
            if c["title"] not in seen:
                seen.add(c["title"])
                candidates.append({**c, "query": query})
    report["candidates"] = [c["title"] for c in candidates]

    # ⑤ 프롬프트 2 — 본문을 받기 전에 버릴 문서를 정한다.
    picked = []
    if candidates:
        on_progress(f"후보 {len(candidates)}건 중 필요한 문서를 고르는 중…")
        picked = select_candidates(item, question, candidates)
    report["selected"] = picked
    report["dropped"] = [c["title"] for c in candidates if c["title"] not in picked]

    # ⑥ 고른 문서만 본문을 받아 색인한다.
    by_title = {c["title"]: c for c in candidates}
    for title in picked:
        on_progress(f"'{title}' 문서를 받아 색인하는 중…")
        doc = wiki.fetch(title)
        if doc and doc["title"] not in already:
            report["chunks_added"] += index_document(item, doc, query=by_title[title]["query"],
                                                     max_len=config.WIKI_MAX_TEXT_LEN)
            report["indexed"].append(doc["title"])
            already.add(doc["title"])

    # ⑦ 기록 — 다음에 같은 검색어가 나오면 ②에서 건너뛴다.
    remember_queries(item["item_id"], new_queries)
    on_progress(f"문서 {len(report['indexed'])}건 새로 색인 (청크 {report['chunks_added']}개)")
    return report


def main() -> None:
    from dotenv import load_dotenv

    from data_prep.build_items import load_items
    from store.vectorstore import MissingKeyError

    load_dotenv()
    args = [a for a in sys.argv[1:] if a != "--reset"]
    if len(args) < 2:
        sys.exit('사용법: python -m rag.prepare_docs <item_id> "질문" [--reset]')
    item_id, question = args[0], args[1]
    item = next((i for i in load_items() if i["item_id"] == item_id), None)
    if not item:
        sys.exit(f"항목 '{item_id}' 이 없습니다. data_prep/items.csv 의 item_id 를 확인하세요.")

    try:
        if "--reset" in sys.argv:
            print(f"  … {item['title']}의 문서 청크 {reset_item(item_id)}개와 수집 기록을 지웠습니다. (위키 본문 캐시는 유지)")
        report = prepare_documents(item, question, on_progress=lambda msg: print(f"  … {msg}"))
    except (MissingKeyError, RuntimeError) as e:
        sys.exit(str(e))

    print(f"\n[{item['title']}] {question}")
    print(f"  검색어         {report['queries']}")
    print(f"  새 검색어       {report['new_queries']}")
    if not report["skipped"]:
        print(f"  후보           {report['candidates']}")
        print(f"  선별 (색인)     {report['selected']}")
        print(f"  버림           {report['dropped']}")
        print(f"  새로 색인한 문서 {report['indexed']} · 청크 {report['chunks_added']}개")
    print(f"  이 차의 문서 청크 합계 {item_chunk_count(item_id)}개 · 위키 요청 {wiki.stats['api']}회 · 캐시 {wiki.stats['cache']}회")


if __name__ == "__main__":
    main()
