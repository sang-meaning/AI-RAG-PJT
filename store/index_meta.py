"""메타데이터 색인 (RAG 1) — 항목 텍스트를 임베딩해 car_meta 컬렉션에 넣는다. (F2002)

준비:
    .env 에  GMS_KEY=발급받은_키
    python -m data_prep.merge_careff       # 2024 API + 2026 파일 합치기
    python -m data_prep.build_items        # data/items/items.json 이 있어야 한다

실행 (프로젝트 폴더에서):
    python -m store.index_meta
    python -m store.index_meta --query "연비 좋은 하이브리드 SUV"    # 색인 후 검색 맛보기 (임베딩 1회)

다시 실행해도 같은 항목이 두 번 들어가지 않는다.
    청크 ID = 항목 ID (예: hyundai_avante) 로 고정해 덮어쓰기만 일어난다.
    텍스트와 메타데이터가 이미 같은 항목은 임베딩하지 않고 건너뛴다. → 두 번째 실행부터 API 호출 0회
    items.json 에서 빠진 항목은 컬렉션에서도 지운다.

확인할 것 (명세서 4.1)
    로드한 항목 수 = 색인된 청크 수
    두 번 실행해도 청크 수가 늘지 않는다
"""

import argparse
import sys

from dotenv import load_dotenv

import config
from data_prep.build_items import load_items
from store.vectorstore import MissingKeyError, count, get_store

load_dotenv()


def index_items(items: list[dict]) -> dict:
    """항목을 car_meta 에 맞춰 넣는다. {added, updated, skipped, deleted} 건수를 돌려준다."""
    store = get_store(config.META_COLLECTION)
    collection = store._collection          # 이미 들어 있는 내용을 비교하려고 Chroma 원본 컬렉션을 쓴다

    existing = collection.get(include=["documents", "metadatas"])
    before = {
        cid: (doc, meta)
        for cid, doc, meta in zip(existing["ids"], existing["documents"], existing["metadatas"])
    }

    changed = [item for item in items if before.get(item["item_id"]) != (item["text"], item["meta"])]
    stale = sorted(set(before) - {item["item_id"] for item in items})

    if changed:
        store.add_texts(                       # 같은 ID가 있으면 덮어쓴다 (upsert)
            texts=[item["text"] for item in changed],
            metadatas=[item["meta"] for item in changed],
            ids=[item["item_id"] for item in changed],
        )
    if stale:
        collection.delete(ids=stale)

    added = sum(1 for item in changed if item["item_id"] not in before)
    return {
        "added": added,
        "updated": len(changed) - added,
        "skipped": len(items) - len(changed),
        "deleted": len(stale),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="항목 메타데이터 색인 (car_meta)")
    parser.add_argument("--query", help="색인 후 이 문장으로 검색해 상위 3건을 보여 준다")
    args = parser.parse_args()

    try:
        items = load_items()
    except FileNotFoundError as e:
        sys.exit(str(e))

    try:
        result = index_items(items)
    except MissingKeyError as e:
        sys.exit(str(e))

    total = count(config.META_COLLECTION)
    print(f"항목 {len(items)}건 → {config.META_COLLECTION} 컬렉션 {total}건")
    print(f"  새로 임베딩 {result['added'] + result['updated']}건 (추가 {result['added']} · 갱신 {result['updated']})"
          f" · 그대로 {result['skipped']}건 · 삭제 {result['deleted']}건")
    if total != len(items):
        print("  주의: 항목 수와 청크 수가 다릅니다.")

    if args.query:
        hits = get_store(config.META_COLLECTION).similarity_search_with_score(args.query, k=3)
        print(f"\n검색 맛보기 — '{args.query}' (거리가 작을수록 가깝다)")
        for doc, score in hits:
            print(f"  {score:.3f}  {doc.metadata['title']}  ({doc.metadata['body_type']} · {doc.metadata['powertrains']})")


if __name__ == "__main__":
    main()
