"""검색 설정 실험 — 청크 크기 · 중복, Top-k, 검색 방식(유사도 / MMR)을 바꿔 근거가 어떻게 달라지는지 잰다. (명세 2.5 · 4.2 · 4.3 · F2014)

    질문 · 정답 키워드  evaluation/tune_questions.json   (답이 위키 문서에만 있는 질문 12개)
    결과               evaluation/results/tune_retrieval.md · .json

왜 이렇게 재는가
    서비스의 car_docs 는 질문마다 문서가 쌓여 설정을 바꿔 비교하기 어렵다. 그래서
    ① 지금 car_docs 에 색인된 "차 → 문서" 구성을 그대로 가져와 (잡음 문서까지 포함 — 실제 상황과 같게)
    ② 위키 본문은 로컬 캐시에서 읽고 (위키 재요청 없음)
    ③ 청크 설정마다 실험용 컬렉션을 따로 만든다. (data/cache/chroma_exp — 서비스 색인은 건드리지 않는다)
    ④ 같은 질문을 Top-k × 검색 방식 × 검색어 구성으로 검색해, 정답 키워드가 담긴 청크가 근거에 들어왔는지 본다.

바꾸는 값 (한 번에 하나씩 효과를 볼 수 있게 축을 나눈다)
    청크 크기   500 · 1000 · 1500 (중복은 크기의 20%)
    중복 길이   크기를 고정하고 중복만 — 500 / 0 · 50 · 100 · 200,  1000 / 0 · 100 · 200 · 300
    Top-k      3 · 5 · 8
    검색 방식   유사도(sim) · MMR
    검색어     질문 그대로(plain) · 차 이름 + 질문(title)  — config.QUERY_WITH_TITLE

지표 (검색 단계 — LLM 호출 없음, 질문 임베딩 12회 + 실험 컬렉션 색인 임베딩)
    적중        정답 키워드가 모두 검색된 청크 안에 있는 질문 수
    첫 적중 순위  정답 키워드가 처음 나온 청크의 순위 (작을수록 좋음)
    자기 문서     검색된 청크 중 그 차 자체 문서의 비율 (낮으면 다른 문서가 자리를 차지한 것)
    문서 종류     검색된 청크가 몇 개의 문서에서 왔는가 (MMR 의 다양성 효과)
    근거 글자 수  답변 프롬프트에 들어갈 위키 근거의 길이 (비용 · 잡음)

답변 단계 (--answer, 대표 조합만 — 질문 12개 × 조합 수 만큼 LLM 호출)
    서비스와 같은 프롬프트 3으로 답하게 하고, 정답 키워드가 답에 들어 있는지 본다.

실행 (프로젝트 폴더에서):
    python -m evaluation.tune_retrieval                         # 검색 단계 전 조합 (18개)
    python -m evaluation.tune_retrieval --answer                # + 기본 조합 · 최고 조합 · 최고 조합의 반대 검색 방식 답변
    python -m evaluation.tune_retrieval --answer 1000/200/k5/sim/plain 500/100/k5/sim/title   # 답변 조합 직접 지정
    python -m evaluation.tune_retrieval --rebuild               # 실험 컬렉션을 지우고 다시 만든다
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from data_prep import wiki
from data_prep.build_items import load_items
from rag.graph import _meta_evidence, cited_numbers, format_evidence
from rag.llm import get_llm
from rag.prompts import ANSWER_SYSTEM, ANSWER_USER
from store.index_docs import SEPARATORS
from store.vectorstore import get_embeddings, get_store

HERE = Path(__file__).resolve().parent
QUESTIONS_PATH = HERE / "tune_questions.json"
RAW_PATH = HERE / "results" / "tune_retrieval.json"
REPORT_PATH = HERE / "results" / "tune_retrieval.md"
EXP_DIR = config.CACHE_DIR / "chroma_exp"          # 형상관리 제외 폴더

CHUNKINGS = [(500, 0), (500, 50), (500, 100), (500, 200), (1000, 0), (1000, 100), (1000, 200), (1000, 300), (1500, 300)]
TOP_KS = [3, 5, 8]
METHODS = ["sim", "mmr"]
QUERIES = ["plain", "title"]
BASELINE = "1000/200/k5/sim/plain"           # 실험을 시작할 때의 서비스 설정


def norm(s: str) -> str:
    return "".join((s or "").split())


# ── ① ② 실험할 문서 구성 ───────────────────────────────
def corpus(item_ids: set[str]) -> dict[str, list[dict]]:
    """지금 car_docs 에 있는 차 → 문서 목록. 본문은 위키 캐시에서 읽는다."""
    got = get_store(config.DOCS_COLLECTION)._collection.get(include=["metadatas"])
    titles = defaultdict(dict)
    for m in got["metadatas"]:
        if m["item_id"] in item_ids:
            titles[m["item_id"]][m["doc_title"]] = m["url"]
    items = {i["item_id"]: i for i in load_items()}
    out = {}
    for item_id, docs in titles.items():
        out[item_id] = []
        for title, url in docs.items():
            doc = wiki.fetch(title, min_len=0)
            if not doc:
                continue
            own = title == items[item_id]["kowiki_title"]
            text = doc["text"] if own else doc["text"][: config.WIKI_MAX_TEXT_LEN]   # 서비스와 같은 규칙
            out[item_id].append({"title": doc["title"], "pageid": doc["pageid"], "url": url, "text": text, "own": own})
    return out


# ── ③ 청크 설정별 실험 컬렉션 ───────────────────────────
def exp_store(size: int, overlap: int, docs: dict, rebuild: bool) -> tuple[Chroma, int]:
    store = Chroma(collection_name=f"exp_{size}_{overlap}", embedding_function=get_embeddings(),
                   persist_directory=str(EXP_DIR))
    if rebuild:
        store.delete_collection()
        store = Chroma(collection_name=f"exp_{size}_{overlap}", embedding_function=get_embeddings(),
                       persist_directory=str(EXP_DIR))
    if store._collection.count():
        return store, store._collection.count()

    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, separators=SEPARATORS)
    ids, texts, metas = [], [], []
    for item_id, item_docs in docs.items():
        for doc in item_docs:
            for i, chunk in enumerate(splitter.split_text(doc["text"])):
                ids.append(f"{item_id}:{doc['pageid']}:{i}")
                texts.append(f"[{doc['title']}]\n{chunk}")
                metas.append({"item_id": item_id, "doc_title": doc["title"], "url": doc["url"],
                              "own": doc["own"], "chunk_index": i})
    for start in range(0, len(ids), 100):               # 한 번에 너무 많이 보내지 않게 나눠 넣는다
        store.add_texts(texts=texts[start:start + 100], metadatas=metas[start:start + 100], ids=ids[start:start + 100])
    return store, len(ids)


# ── ④ 검색 · 채점 ─────────────────────────────────────
def search(store: Chroma, vector: list[float], item_id: str, k: int, method: str):
    where = {"item_id": item_id}
    if method == "mmr":
        return store.max_marginal_relevance_search_by_vector(
            vector, k=k, fetch_k=config.MMR_FETCH_K, lambda_mult=config.MMR_LAMBDA, filter=where)
    return store.similarity_search_by_vector(vector, k=k, filter=where)


def judge(q: dict, docs) -> dict:
    texts = [norm(d.page_content) for d in docs]
    keys = [norm(k) for k in q["keywords"]]
    hit = all(any(k in t for t in texts) for k in keys)
    first = next((n for n, t in enumerate(texts, 1) if any(k in t for k in keys)), None)
    return {"hit": hit, "first": first,
            "own": sum(d.metadata["own"] for d in docs) / len(docs) if docs else 0,
            "docs": len({d.metadata["doc_title"] for d in docs}),
            "chars": sum(len(d.page_content) for d in docs),
            "titles": [d.metadata["doc_title"] for d in docs]}


def summarize(rows: list[dict]) -> dict:
    firsts = [r["first"] for r in rows if r["first"]]
    return {"hit": sum(r["hit"] for r in rows), "n": len(rows),
            "first": sum(firsts) / len(firsts) if firsts else None,
            "own": sum(r["own"] for r in rows) / len(rows),
            "docs": sum(r["docs"] for r in rows) / len(rows),
            "chars": sum(r["chars"] for r in rows) / len(rows)}


# ── 답변 단계 (대표 조합) ──────────────────────────────
def answer(item: dict, question: str, docs) -> str:
    evidence = _meta_evidence([item["item_id"]]) + [
        {"label": config.SOURCES["kowiki"]["label"], "title": d.metadata["doc_title"], "text": d.page_content} for d in docs]
    for no, e in enumerate(evidence, 1):
        e["no"] = no
    messages = [{"role": "system", "content": ANSWER_SYSTEM.format(title=item["title"])},
                {"role": "user", "content": ANSWER_USER.format(evidence=format_evidence(evidence), question=question)}]
    return get_llm().invoke(messages).content


# ── 리포트 ───────────────────────────────────────────
def fmt(s: dict) -> list[str]:
    first = f"{s['first']:.1f}" if s["first"] else "-"
    return [f"{s['hit']}/{s['n']}", first, f"{s['own']:.0%}", f"{s['docs']:.1f}", f"{s['chars']:,.0f}"]


HEAD = "| 조합 | 적중 | 첫 적중 순위 | 자기 문서 | 문서 종류 | 근거 글자 수 |\n|---|---|---|---|---|---|"


def rows_for(raw: dict, names: list[str]) -> list[str]:
    out = []
    for name in names:
        mark = " **(시작 설정)**" if name == BASELINE else ""
        out.append(f"| `{name}`{mark} | " + " | ".join(fmt(raw["summary"][name])) + " |")
    return out


def report(raw: dict) -> str:
    S = raw["summary"]
    lines = ["# 검색 설정 실험 (청크 크기 · 중복 · Top-k · 유사도/MMR · 검색어 구성)", "",
             f"- 질문 {raw['n_questions']}개 (답이 위키 문서에만 있는 질문) · 차 {raw['n_items']}대 · 문서 {raw['n_docs']}건 "
             f"(서비스 car_docs 의 차 → 문서 구성을 그대로 사용, 잡음 문서 포함)",
             f"- 조합 이름: `크기/중복/k(Top-k)/검색 방식/검색어` · MMR 후보 {config.MMR_FETCH_K}건, λ {config.MMR_LAMBDA} · 시작 설정 `{BASELINE}`",
             "- 지표: 적중(정답 키워드가 검색된 청크에 모두 있음) · 첫 적중 순위 · 자기 문서 비율 · 문서 종류 수 · 위키 근거 글자 수(질문당 평균)",
             "", "## 청크 설정별 청크 수", "", "| 크기 / 중복 | 청크 수 |", "|---|---|"]
    lines += [f"| {c} | {n} |" for c, n in raw["chunk_counts"].items()]

    lines += ["", "## ① 검색어 구성 — 차 이름을 붙이면 (Top-k 5 · 유사도)", "", HEAD]
    lines += rows_for(raw, [f"{c}/k5/sim/{qm}" for c in ("500/100", "1000/200", "1500/300") for qm in QUERIES])
    for qm in QUERIES:
        lines += ["", f"## ② 청크 크기 (중복 20% · Top-k 5 · 유사도 · {qm})", "", HEAD]
        lines += rows_for(raw, [f"{c}/k5/sim/{qm}" for c in ("500/100", "1000/200", "1500/300")])
        lines += ["", f"## ③ 중복 길이 (크기 고정 · Top-k 5 · 유사도 · {qm})", "", HEAD]
        lines += rows_for(raw, [f"{c}/k5/sim/{qm}" for c in ("500/0", "500/50", "500/100", "500/200",
                                                            "1000/0", "1000/100", "1000/200", "1000/300")])
        lines += ["", f"## ④ Top-k · 검색 방식 (중복 20% · {qm})", "", HEAD]
        lines += rows_for(raw, [f"{c}/k{k}/{m}/{qm}" for c in ("500/100", "1000/200", "1500/300") for k in TOP_KS for m in METHODS])

    picks = list(dict.fromkeys([BASELINE] + list(raw.get("answers", {})) +
                               [f"{c}/k5/sim/title" for c in ("500/100", "1000/200", "1500/300")]))
    lines += ["", "## 질문별 적중 (○ 적중 / × 놓침)", "",
              "| # | 질문 | " + " | ".join(f"`{n}`" for n in picks) + " |", "|---|---|" + "---|" * len(picks)]
    for q in raw["questions"]:
        cells = ["○" if raw["detail"][n][str(q["id"])]["hit"] else "×" for n in picks]
        lines.append(f"| {q['id']} | {raw['titles'][q['item_id']]} — {q['question']} | " + " | ".join(cells) + " |")

    if raw.get("answers"):
        lines += ["", "## 답변 단계 — 대표 조합", "", "| 조합 | 정답 키워드가 답에 있음 | [근거 n] 인용 | 평균 답변 시간 |", "|---|---|---|---|"]
        for name, rows in raw["answers"].items():
            ok = sum(r["ok"] for r in rows.values())
            cites = sum(r["cites"] for r in rows.values()) / len(rows)
            sec = sum(r["seconds"] for r in rows.values()) / len(rows)
            lines.append(f"| `{name}` | {ok}/{len(rows)} | {cites:.1f} | {sec:.1f}초 |")
        lines += ["", "### 답변 전문", ""]
        for q in raw["questions"]:
            lines.append(f"**{q['id']}. [{raw['titles'][q['item_id']]}] {q['question']}** — 정답 키워드: {', '.join(q['keywords'])}")
            for name, rows in raw["answers"].items():
                r = rows[str(q["id"])]
                text = r["answer"].replace("~", "\\~").replace("\n", " ")
                lines.append(f"- `{name}` {'○' if r['ok'] else '×'} — {text}")
            lines.append("")
    lines += ["", "## 전 조합", "", HEAD] + rows_for(raw, list(S))
    return "\n".join(lines) + "\n"


def pick_answer_configs(summary: dict, args: list[str]) -> list[str]:
    chosen = [a for a in args if a in summary]
    if chosen:
        return chosen
    # 적중이 가장 많고, 같으면 근거가 짧은 조합 — 그리고 그 조합의 검색 방식만 바꾼 것
    best = max(summary, key=lambda n: (summary[n]["hit"], -summary[n]["chars"]))
    other = best.rsplit("/", 1)[0] + ("/plain" if best.endswith("/title") else "/title")   # 검색어 구성만 바꾼 것
    return list(dict.fromkeys([BASELINE, best, other]))


def main() -> None:
    from dotenv import load_dotenv

    from store.vectorstore import MissingKeyError

    load_dotenv()
    args = sys.argv[1:]
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    items = {i["item_id"]: i for i in load_items()}
    try:
        docs = corpus({q["item_id"] for q in questions})
        missing = sorted({q["item_id"] for q in questions} - set(docs))
        if missing:
            sys.exit(f"car_docs 에 문서가 없는 차가 있습니다: {missing} — 화면에서 그 차에 한 번 질문해 문서를 모은 뒤 다시 실행하세요.")
        print(f"차 {len(docs)}대 · 문서 {sum(len(v) for v in docs.values())}건")

        emb = get_embeddings()
        texts = {"plain": [q["question"] for q in questions],
                 "title": [f"{items[q['item_id']]['title']} {q['question']}" for q in questions]}   # rag.graph.search_query 와 같은 규칙
        vectors = {qm: emb.embed_documents(texts[qm]) for qm in QUERIES}     # 질문 임베딩은 한 번만
        raw = {"n_questions": len(questions), "n_items": len(docs), "n_docs": sum(len(v) for v in docs.values()),
               "questions": questions, "titles": {k: items[k]["title"] for k in docs},
               "chunk_counts": {}, "summary": {}, "detail": {}}
        stores = {}
        for size, overlap in CHUNKINGS:
            store, n = exp_store(size, overlap, docs, rebuild="--rebuild" in args)
            stores[(size, overlap)] = store
            raw["chunk_counts"][f"{size}/{overlap}"] = n
            print(f"  청크 {size}/{overlap}: {n}개")
            for k in TOP_KS:
                for method in METHODS:
                    for qm in QUERIES:
                        name = f"{size}/{overlap}/k{k}/{method}/{qm}"
                        rows = {str(q["id"]): judge(q, search(store, v, q["item_id"], k, method))
                                for q, v in zip(questions, vectors[qm])}
                        raw["detail"][name] = rows
                        raw["summary"][name] = summarize(list(rows.values()))

        if "--answer" in args:
            raw["answers"] = {}
            for name in pick_answer_configs(raw["summary"], args):
                size, overlap, k, method, qm = name.split("/")
                store = stores[(int(size), int(overlap))]
                print(f"  답변 생성 — {name}")
                rows = {}
                for q, v in zip(questions, vectors[qm]):
                    t0 = time.time()
                    text = answer(items[q["item_id"]], q["question"], search(store, v, q["item_id"], int(k[1:]), method))
                    rows[str(q["id"])] = {"answer": text, "seconds": round(time.time() - t0, 1),
                                          "ok": all(norm(kw) in norm(text) for kw in q["keywords"]),
                                          "cites": len(cited_numbers(text))}
                raw["answers"][name] = rows
    except (MissingKeyError, RuntimeError) as e:
        sys.exit(str(e))

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(report(raw), encoding="utf-8")
    print(f"\n결과 저장: {REPORT_PATH.relative_to(config.ROOT_DIR)}")
    for name in [f"{c}/k5/sim/{qm}" for c in ("500/100", "1000/200", "1500/300") for qm in QUERIES]:
        s = raw["summary"][name]
        print(f"  {name:<26} 적중 {s['hit']}/{s['n']}  자기 문서 {s['own']:.0%}  근거 {s['chars']:,.0f}자")
    for name, rows in raw.get("answers", {}).items():
        print(f"  답변 {name:<21} 정답 {sum(r['ok'] for r in rows.values())}/{len(rows)}")


if __name__ == "__main__":
    main()
