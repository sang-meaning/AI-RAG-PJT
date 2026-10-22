"""답변 파이프라인 — LangGraph 두 노드 retrieve → generate. (F2006 · F2007 · F2008)

    answer_question(항목, 질문, 대화기록, on_progress)
        문서 준비(prepare_documents) → 그래프 실행 → {answer, evidence, used, prep}
    run_graph(항목, 질문, 대화기록)
        문서 준비 없이 그래프만 실행한다. (이미 색인된 문서로만 답한다)

노드
    retrieve   ① 선택한 차의 메타 청크 — 검색 없이 ID로 꺼내 항상 [근거 1] 로 넣는다
               ② 질문에 다른 차 이름이 있으면 그 차의 메타 청크도 넣는다 (비교 질문용, 최대 2대)
               ②' 선택한 차 자체 위키 문서의 목차 청크 — 검색 없이 항상 넣는다 ("몇 세대까지?" 같은 개요 질문용)
               ③ car_docs 에서 선택한 차로 범위를 좁혀(item_id 필터) 의미 검색 — Top-k · 검색 방식 · 차 이름 붙이기는 config
               ④ 병합 · 중복 제거 → 근거 번호 부여, 출처 종류(공단 연비 데이터 / 위키백과) 표시
    generate   프롬프트 3 — 근거만으로 답하고 주장마다 [근거 n] 을 붙인다. 근거가 없으면 확인되지 않는다고 답한다.
               답변에서 [근거 n] 을 찾아 실제로 인용된 근거만 used 로 돌려준다.

실행 (프로젝트 폴더에서):
    python -m rag.graph --graph                                         # 그래프 구조만 출력 (LLM 호출 없음)
    python -m rag.graph hyundai_avante "아반떼 하이브리드 복합연비는?"     # 문서 준비 + 답변
    ... --top-k 3 / --mmr                                               # 검증용 — 설정 파일을 고치지 않고 이번 실행만 바꾼다
"""

import re
import sys
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import config
from data_prep.build_items import load_items
from rag.llm import get_llm
from rag.prepare_docs import prepare_documents
from rag.prompts import ANSWER_SYSTEM, ANSWER_USER
from store.vectorstore import get_store

# [근거 1] · [근거 1, 3] · [근거 1, 근거 3] 을 모두 인식한다. (LLM이 세 가지를 섞어 쓴다)
CITATION = re.compile(r"\[근거\s*(\d+(?:\s*,\s*(?:근거\s*)?\d+)*)\s*\]")
MAX_EXTRA_ITEMS = 2


class RAGState(TypedDict, total=False):
    item: dict              # 선택한 차 (items.json 1건)
    question: str
    history: list[dict]     # 이전 대화 [{"role", "content"}]
    evidence: list[dict]    # retrieve 결과 — 번호가 붙은 근거 목록
    answer: str             # generate 결과
    used: list[dict]        # 답변에 실제로 인용된 근거


# ── 근거 만들기 ───────────────────────────────────────
@lru_cache(maxsize=1)
def _items_by_id() -> dict:
    return {item["item_id"]: item for item in load_items()}


def mentioned_items(question: str, exclude: str) -> list[str]:
    """질문에 이름이 나온 다른 차의 item_id. 예) 아반떼를 고르고 "그랜저랑 비교하면?" → ['hyundai_grandeur']

    이름이 긴 것부터 맞춰 'K8'이 'K8 하이브리드'보다, '레인지로버 스포츠'가 '레인지로버'보다 먼저 잡히게 한다.
    두 글자 미만 이름은 오인이 많아 쓰지 않는다.
    """
    found, text = [], question
    candidates = sorted(_items_by_id().values(), key=lambda i: -len(i["model"]))
    for item in candidates:
        name = item["model"].replace("-클래스", "")
        if item["item_id"] == exclude or len(name) < 2:
            continue
        pattern = rf"(?<![0-9A-Za-z가-힣]){re.escape(name)}(?![0-9A-Za-z])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            found.append(item["item_id"])
            text = re.sub(pattern, " ", text, flags=re.IGNORECASE)   # 더 짧은 이름에 다시 걸리지 않게 지운다
        if len(found) >= MAX_EXTRA_ITEMS:
            break
    return found


def _meta_evidence(item_ids: list[str]) -> list[dict]:
    got = get_store(config.META_COLLECTION)._collection.get(ids=item_ids, include=["documents", "metadatas"])
    by_id = {cid: (doc, meta) for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"])}
    source = config.SOURCES["kea_careff"]
    return [
        {
            "chunk_id": cid,
            "item_id": cid,
            "source": "kea_careff",
            "label": source["label"],
            "title": by_id[cid][1]["title"],
            "url": source["url"],
            "text": by_id[cid][0],
        }
        for cid in item_ids if cid in by_id
    ]


def search_query(item: dict, question: str) -> str:
    """위키 청크 검색에 쓸 문장. 질문에 차 이름이 없으면 같은 차에 묶인 다른 차 문서(아이오닉 5 등)가 더 비슷하게 잡힌다.
    그래서 설정에 따라 차 이름을 앞에 붙인다. (검색 설정 실험 — evaluation/tune_retrieval.py)"""
    return f"{item['title']} {question}" if config.QUERY_WITH_TITLE else question


def _doc_evidence(item: dict, question: str) -> list[dict]:
    store = get_store(config.DOCS_COLLECTION)
    where = {"item_id": item["item_id"]}
    query = search_query(item, question)
    if config.SEARCH_TYPE == "mmr":
        docs = store.max_marginal_relevance_search(
            query, k=config.TOP_K, fetch_k=config.MMR_FETCH_K, lambda_mult=config.MMR_LAMBDA, filter=where)
    else:
        docs = store.similarity_search(query, k=config.TOP_K, filter=where)

    results = []
    for doc in docs:
        meta = doc.metadata
        source = meta.get("source", "kowiki")
        results.append({
            "chunk_id": f"{meta['item_id']}:{meta['doc_id']}:{meta['chunk_index']}",
            "item_id": meta["item_id"],
            "source": source,
            "label": config.SOURCES.get(source, {}).get("label", source),
            "title": meta["doc_title"],
            "url": meta["url"],
            "text": doc.page_content,
        })
    return results


def _toc_evidence(item: dict) -> list[dict]:
    """선택한 차 자체 위키 문서의 목차 청크. 소제목 나열이라 질문과의 유사도가 낮아 검색으로는 잘 잡히지 않는다.
    (실험: 쏘나타 "몇 세대까지 나왔어?" — 목차 청크가 색인돼 있어도 Top-k 5 에 들지 못했다) 그래서 ID 대신 조건으로 꺼내 항상 넣는다."""
    where = {"$and": [{"item_id": item["item_id"]}, {"chunk_index": "toc"}, {"doc_title": item["kowiki_title"]}]}
    got = get_store(config.DOCS_COLLECTION)._collection.get(where=where, include=["documents", "metadatas"])
    source = config.SOURCES["kowiki"]
    return [
        {"chunk_id": cid, "item_id": item["item_id"], "source": "kowiki", "label": source["label"],
         "title": meta["doc_title"], "url": meta["url"], "text": doc}
        for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"])
    ]


def format_evidence(evidence: list[dict]) -> str:
    return "\n\n".join(f"[근거 {e['no']}] {e['label']} · {e['title']}\n{e['text']}" for e in evidence)


# ── 노드 ─────────────────────────────────────────────
def retrieve(state: RAGState) -> dict:
    item, question = state["item"], state["question"]
    ids = [item["item_id"]] + mentioned_items(question, exclude=item["item_id"])

    merged, seen_ids, seen_text = [], set(), set()
    for e in _meta_evidence(ids) + _toc_evidence(item) + _doc_evidence(item, question):
        key = " ".join(e["text"].split())          # 같은 내용이 다른 청크로 두 번 들어오는 경우도 거른다
        if e["chunk_id"] in seen_ids or key in seen_text:
            continue
        seen_ids.add(e["chunk_id"])
        seen_text.add(key)
        merged.append(e)

    for no, e in enumerate(merged, 1):
        e["no"] = no
    return {"evidence": merged}


def _clean_history(history: list[dict]) -> list[dict]:
    """이전 답변의 [근거 n] 은 그때의 근거 목록 번호라 지금 목록과 맞지 않는다. 지워서 보낸다."""
    recent = history[-config.MAX_HISTORY_MESSAGES:] if config.MAX_HISTORY_MESSAGES else []
    return [{"role": m["role"], "content": re.sub(r"[ \t]*" + CITATION.pattern, "", m["content"]).strip()}
            for m in recent]


def cited_numbers(answer: str) -> list[int]:
    """'… [근거 1, 3] … [근거 2, 근거 4]' → [1, 3, 2, 4] (처음 나온 순서, 중복 없음)"""
    numbers = []
    for group in CITATION.findall(answer):
        for n in re.findall(r"\d+", group):
            if int(n) not in numbers:
                numbers.append(int(n))
    return numbers


def generate(state: RAGState) -> dict:
    item, evidence = state["item"], state["evidence"]
    messages = [{"role": "system", "content": ANSWER_SYSTEM.format(title=item["title"])}]
    messages += _clean_history(state.get("history", []))
    messages.append({"role": "user", "content": ANSWER_USER.format(
        evidence=format_evidence(evidence), question=state["question"])})

    answer = get_llm().invoke(messages).content.strip()

    by_no = {e["no"]: e for e in evidence}
    used = [by_no[n] for n in cited_numbers(answer) if n in by_no]   # 목록에 없는 번호는 버린다
    return {"answer": answer, "used": used}


# ── 그래프 ───────────────────────────────────────────
@lru_cache(maxsize=1)
def get_graph():
    builder = StateGraph(RAGState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    return builder.compile()


def run_graph(item: dict, question: str, history: list[dict] | None = None) -> dict:
    return get_graph().invoke({"item": item, "question": question, "history": history or []})


def answer_question(item: dict, question: str, history: list[dict] | None = None, on_progress=print) -> dict:
    """문서 준비(RAG 2) → retrieve → generate. 화면과 터미널이 함께 쓰는 입구."""
    prep = prepare_documents(item, question, on_progress=on_progress)
    on_progress("근거를 찾아 답변을 만드는 중…")
    result = run_graph(item, question, history)
    return {"answer": result["answer"], "evidence": result["evidence"], "used": result["used"], "prep": prep}


# ── 터미널 확인 ───────────────────────────────────────
def main() -> None:
    from dotenv import load_dotenv

    from store.vectorstore import MissingKeyError, count

    load_dotenv()
    if "--graph" in sys.argv:
        print(get_graph().get_graph().draw_mermaid())        # 명세서 4.3 — 두 노드 구성 확인
        return
    args = sys.argv[1:]
    if "--top-k" in args:                                   # 검증용 (명세 4.3 — Top-k 를 바꿨을 때 근거 목록 비교)
        i = args.index("--top-k")
        config.TOP_K = int(args[i + 1])
        del args[i:i + 2]
    if "--mmr" in args:                                     # 검증용 (F2014 — 유사도 / MMR 근거 목록 비교)
        config.SEARCH_TYPE = "mmr"
        args.remove("--mmr")
    if len(args) < 2:
        sys.exit('사용법: python -m rag.graph <item_id> "질문" [--top-k N] [--mmr]   또는   python -m rag.graph --graph')

    item = _items_by_id().get(args[0])
    if not item:
        sys.exit(f"항목 '{args[0]}' 이 없습니다.")
    try:
        if count(config.META_COLLECTION) == 0:
            sys.exit("메타데이터 색인이 비어 있습니다. python -m store.index_meta 를 먼저 실행하세요.")
        print(f"  … 검색 설정: Top-k {config.TOP_K} · {config.SEARCH_TYPE} · 검색 문장 \"{search_query(item, args[1])}\"")
        result = answer_question(item, args[1], on_progress=lambda m: print(f"  … {m}"))
    except (MissingKeyError, RuntimeError) as e:
        sys.exit(str(e))

    print(f"\n[{item['title']}] {args[1]}\n")
    print(result["answer"])
    print("\n── 검색된 근거 ──")
    for e in result["evidence"]:
        mark = "✔" if e in result["used"] else " "
        print(f"  {mark} [근거 {e['no']}] {e['label']} · {e['title']}")
    if not result["used"]:
        print("\n  ※ 답변에 인용된 근거가 없습니다.")                 # F2008
    print(f"\n※ {config.DATA_NOTICE}")


if __name__ == "__main__":
    main()
