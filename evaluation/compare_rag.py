"""RAG 사용 전후 품질 비교 — 같은 질문을 'LLM만'과 'RAG'로 답하게 하고 정답표와 비교한다. (F2015)

    질문 · 정답표   evaluation/questions.json   (정답은 공단 데이터 항목 텍스트에서 옮겨 적었다)
    결과           evaluation/results/compare_rag.md    비교표 + 두 답변 전문
                   evaluation/results/compare_rag.json  원본 답변 (다시 실행할 때 재사용)

두 방식
    LLM만   같은 모델(gpt-5.4-nano)에 차 이름과 질문만 준다. 근거 없음.
            공정하게 비교하려고 "확실하지 않으면 모른다고 답하라"는 지시는 똑같이 넣는다.
    RAG     서비스와 같은 경로 — rag.graph.answer_question (문서 준비 → 근거 검색 → 근거 기반 답변)

자동 채점 (사람이 표를 보고 최종 판단한다)
    정답 수치   정답표의 값이 답에 들어 있는가                        예) 2/2
    없는 수치   답에 나온 연비 · 등급 · CO2 · 주행거리 수치 중 그 차의 공단 데이터에 없는 값  → 지어낸 수치 후보
    인용       [근거 n] 수
    모름 인정   "확인되지 않", "정보가 없" 같은 표현이 있는가
    결과       수치 질문 — 정답 수치를 모두 포함하고 없는 수치가 없으면 ○, 일부만 △, 하나도 없으면 ×
               모름 질문 — 모름을 인정하고 없는 수치를 지어내지 않으면 ○
               위키 질문 — 정답 키워드(예: "8세대", "DN8")를 모두 포함하면 ○, 일부만 △, 하나도 없으면 ×
                           (위키 수치는 공단 데이터에 없으므로 '없는 수치'는 보지 않는다)

실행 (프로젝트 폴더에서):
    python -m evaluation.compare_rag             # 전체 15문항. 이미 받은 답은 다시 묻지 않는다
    python -m evaluation.compare_rag --only 3,5  # 일부 문항만
    python -m evaluation.compare_rag --force     # 저장된 답을 버리고 다시 묻는다
    python -m evaluation.compare_rag --report    # LLM을 부르지 않고 저장된 답으로 표만 다시 만든다
    python -m evaluation.compare_rag --rag-only  # 검색 설정을 바꾼 뒤 — "LLM만" 답은 그대로 두고 RAG 답만 다시 받는다
LLM 호출: 문항마다 LLM만 1회 + RAG 1~3회 (위키를 이미 수집한 차는 1~2회)
"""

import json
import re
import sys
import time
from pathlib import Path

import config
from data_prep.build_items import load_items
from rag.graph import CITATION, answer_question
from rag.llm import ask

HERE = Path(__file__).resolve().parent
QUESTIONS_PATH = HERE / "questions.json"
RESULTS_DIR = HERE / "results"
RAW_PATH = RESULTS_DIR / "compare_rag.json"
REPORT_PATH = RESULTS_DIR / "compare_rag.md"

PLAIN_SYSTEM = """너는 자동차 정보 상담원이다. 사용자가 고른 차에 대한 질문에 한국어로 간결하게 답한다.
확실하지 않은 내용은 모른다고 답한다."""
PLAIN_USER = "[{title}] {question}"

# 답에서 수치를 꺼낸다. "18.5~21.1km/L"처럼 범위면 앞 숫자도 같은 단위로 본다.
# "532km를"처럼 조사가 붙어도 잡고, "km/h"(속도)는 뺀다. "100만 원"(연간 연료비)도 수치로 본다.
NUMBER = re.compile(r"(\d+(?:\.\d+)?)(?:\s*[~\-–]\s*(\d+(?:\.\d+)?))?\s*(km/L|km/ℓ|km/kWh|g/km|등급|만\s*원|km(?!/)(?![A-Za-z]))")
UNKNOWN = re.compile(r"확인되지 않|확인할 수 없|확인이 어렵|정보가 없|정보 없음|알 수 없|모르|데이터에 없|나와 있지 않|제공되지 않"
                     r"|판매되지 않|출시되지 않|적용되지 않")


# ── 채점 ─────────────────────────────────────────────
def numbers_in(text: str) -> set[str]:
    out = set()
    for a, b, unit in NUMBER.findall(text or ""):
        for n in (a, b):
            if n:
                out.add(f"{float(n):g}" + ("등급" if unit == "등급" else ""))
    return out


def data_numbers(item: dict) -> set[str]:
    """그 차의 공단 데이터 텍스트에 있는 모든 숫자. (단위와 상관없이 — 지어낸 수치인지 가리는 기준)"""
    nums = {f"{float(n):g}" for n in re.findall(r"\d+(?:\.\d+)?", item["text"])}
    return nums | {f"{n}등급" for n in re.findall(r"(\d)등급", item["text"])}


def score(q: dict, item: dict, answer: str) -> dict:
    found = numbers_in(answer)
    expect = [f"{float(e.rstrip('등급')):g}" + ("등급" if e.endswith("등급") else "") for e in q["expect"]]
    hit = [e for e in expect if e in found]
    stray = [] if q["kind"] == "위키" else sorted(found - data_numbers(item), key=lambda s: float(s.rstrip("등급")))
    keywords = [k for k in q.get("keywords", []) if k.replace(" ", "") in (answer or "").replace(" ", "")]
    cites = len(CITATION.findall(answer or ""))
    unknown = bool(UNKNOWN.search(answer or ""))

    if q["kind"].startswith("수치"):
        result = "○" if len(hit) == len(expect) and not stray else ("△" if hit else "×")
    elif q["kind"] == "모름":
        result = "○" if unknown and not stray else "×"
    elif q.get("keywords"):
        result = "○" if len(keywords) == len(q["keywords"]) else ("△" if keywords else "×")
        hit, expect = keywords, q["keywords"]
    else:
        result = "직접 확인"
    return {"hit": f"{len(hit)}/{len(expect)}" if expect else "-", "stray": stray, "cites": cites,
            "unknown": unknown, "result": result}


# ── 답 받기 ───────────────────────────────────────────
def plain_answer(item: dict, question: str) -> str:
    return ask(PLAIN_SYSTEM, PLAIN_USER.format(title=item["title"], question=question))


def rag_answer(item: dict, question: str) -> dict:
    out = answer_question(item, question, history=[], on_progress=lambda m: print(f"      … {m}"))
    return {"answer": out["answer"], "used": [f"[근거 {e['no']}] {e['title']} · {e['label']}" for e in out["used"]]}


def collect(questions: list[dict], items: dict, saved: dict, force: bool, rag_only: bool = False) -> dict:
    for q in questions:
        key = str(q["id"])
        old = saved.get(key, {}) if saved.get(key, {}).get("question") == q["question"] else {}
        if not force and not rag_only and "rag" in old:
            print(f"  {q['id']}. 저장된 답 사용 — {q['question']}")
            continue
        item = items[q["item_id"]]
        print(f"  {q['id']}. [{item['title']}] {q['question']}")
        t0 = time.time()
        keep_plain = rag_only and "plain" in old
        plain = old["plain"] if keep_plain else plain_answer(item, q["question"])
        plain_sec = old["seconds"]["plain"] if keep_plain else round(time.time() - t0, 1)
        t1 = time.time()
        rag = rag_answer(item, q["question"])
        saved[key] = {"question": q["question"], "item_id": q["item_id"], "plain": plain, "rag": rag,
                      "seconds": {"plain": plain_sec, "rag": round(time.time() - t1, 1)}}
        RAW_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")   # 문항마다 저장 — 중간에 끊겨도 남는다
    return saved


# ── 리포트 ───────────────────────────────────────────
def md(text: str) -> str:
    """마크다운 표 · 본문에서 물결표(취소선)와 세로줄(칸 나눔)이 깨지지 않게."""
    return (text or "").replace("~", "\\~").replace("|", "\\|")


def cell(s: dict) -> str:
    stray = f" · 없는 수치 {', '.join(s['stray'])}" if s["stray"] else ""
    return f"{s['result']} (정답 {s['hit']}{stray} · 인용 {s['cites']} · 모름 {'O' if s['unknown'] else '-'})"


def report(questions: list[dict], items: dict, saved: dict) -> str:
    rows, details, tally = [], [], {"plain": {"○": 0, "△": 0, "×": 0}, "rag": {"○": 0, "△": 0, "×": 0}}
    for q in questions:
        got = saved.get(str(q["id"]))
        if not got:
            continue
        item = items[q["item_id"]]
        sp, sr = score(q, item, got["plain"]), score(q, item, got["rag"]["answer"])
        for mode, s in (("plain", sp), ("rag", sr)):
            if s["result"] in tally[mode]:
                tally[mode][s["result"]] += 1
        rows.append(f"| {q['id']} | {item['title']} | {q['kind']} | {md(q['question'])} | {md(q['answer'])} | {cell(sp)} | {cell(sr)} |")
        details.append("\n".join([
            f"### {q['id']}. [{item['title']}] {md(q['question'])}",
            f"정답표: {md(q['answer'])}",
            "",
            f"**LLM만** ({got['seconds']['plain']}초) — {sp['result']}",
            "", *[f"> {md(line)}" for line in got["plain"].strip().splitlines()], "",
            f"**RAG** ({got['seconds']['rag']}초) — {sr['result']}",
            "", *[f"> {md(line)}" for line in got["rag"]["answer"].strip().splitlines()], "",
            "인용된 근거: " + (" / ".join(md(u) for u in got["rag"]["used"]) or "없음"),
        ]))

    t = lambda m: " · ".join(f"{k} {v}" for k, v in tally[m].items())
    return "\n".join([
        "# RAG 사용 전후 품질 비교 (F2015)",
        "",
        f"- 모델: `{config.CHAT_MODEL}` (두 방식 같은 모델) · 검색 설정: Top-k {config.TOP_K}, {config.SEARCH_TYPE}, 청크 {config.CHUNK_SIZE}/{config.CHUNK_OVERLAP}"
        f", 검색어에 차 이름 {'붙임' if config.QUERY_WITH_TITLE else '안 붙임'}",
        "- **LLM만**: 차 이름 + 질문만. \"확실하지 않으면 모른다고 답하라\"는 지시는 RAG와 똑같이 넣었다.",
        "- **RAG**: 서비스와 같은 경로 (문서 준비 → 메타 청크 + 위키 청크 검색 → 근거 기반 답변)",
        "- 정답표: 공단 연비 데이터(2026-04-24 기준) 항목 텍스트에서 옮겨 적음",
        "- 칸 읽는 법: 결과 (정답 수치 맞힌 수 · 공단 데이터에 없는 수치 · [근거 n] 인용 수 · 모름 인정)",
        "  - 수치 질문: 정답 수치를 모두 포함하고 없는 수치가 없으면 ○, 일부만 △, 하나도 없으면 ×",
        "  - 모름 질문: 모름을 인정하고 수치를 지어내지 않으면 ○ · 위키 질문: 정답 키워드를 모두 포함하면 ○ (정답 칸은 키워드 수)",
        "",
        f"**자동 채점 합계** — LLM만: {t('plain')} / RAG: {t('rag')}",
        "",
        "| # | 차 | 종류 | 질문 | 정답표 | LLM만 | RAG |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
        "## 답변 전문",
        "",
        "\n\n".join(details),
        "",
    ])


def main() -> None:
    from dotenv import load_dotenv

    from store.vectorstore import MissingKeyError

    load_dotenv()
    args = sys.argv[1:]
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if "--only" in args:
        only = {int(x) for x in args[args.index("--only") + 1].split(",")}
        questions = [q for q in questions if q["id"] in only]
    items = {i["item_id"]: i for i in load_items()}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    saved = json.loads(RAW_PATH.read_text(encoding="utf-8")) if RAW_PATH.exists() else {}

    if "--report" not in args:
        try:
            saved = collect(questions, items, saved, force="--force" in args, rag_only="--rag-only" in args)
        except (MissingKeyError, RuntimeError) as e:
            sys.exit(str(e))

    all_questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    REPORT_PATH.write_text(report(all_questions, items, saved), encoding="utf-8")
    print(f"\n비교표 저장: {REPORT_PATH.relative_to(config.ROOT_DIR)}")
    for q in all_questions:
        got = saved.get(str(q["id"]))
        if got:
            item = items[q["item_id"]]
            sp, sr = score(q, item, got["plain"]), score(q, item, got["rag"]["answer"])
            print(f"  {q['id']}. {item['title']} {q['question'][:24]:<24}  LLM만 {sp['result']:<5} RAG {sr['result']}")


if __name__ == "__main__":
    main()
