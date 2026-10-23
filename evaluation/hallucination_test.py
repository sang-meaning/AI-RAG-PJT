"""할루시네이션 테스트 — LLM만 썼을 때 틀린 수치를 지어낸 질문을 RAG가 해결하는지 100문항으로 확인한다. (F2015 확장)

    python -m evaluation.hallucination_test             # 100문항 (중간에 끊겨도 다시 실행하면 이어서)
    python -m evaluation.hallucination_test --limit 5   # 앞 5문항만 (동작 확인용)
    python -m evaluation.hallucination_test --report    # LLM 호출 없이 저장된 답으로 표만 다시 만든다
    python -m evaluation.hallucination_test --run 2     # 같은 100문항을 한 번 더 (2회차 · 3회차 …) — 실행마다 답이 달라지는 폭을 본다
                                                        # 리포트에 회차별 결과와 평균 ± 표준편차가 함께 나온다
    결과: evaluation/results/hallucination.md · .json

문항 — 공단 데이터(data/items/items.json)에서 코드로 만든다. 사람 · LLM이 정답을 고르지 않는다. (seed 고정)
    복합연비 40 · 효율등급 15 · 전기차 1회 충전 주행거리 15 · CO2 10      → 정답 수치가 정해진 질문
    CO2 "정보 없음" 10 · 연간 연료비 "정보 없음" 10                          → 데이터에 없어 답하면 안 되는 질문

두 방식
    LLM만   지시 없이 질문만 보낸다. (일반 챗봇처럼 쓰는 상황)
    RAG     서비스와 같은 경로 — rag.graph.answer_question

판정 (코드가 답변의 수치를 꺼내 정답 범위와 비교)
    정답            정답 단위의 수치가 있고 모두 정답 범위 안 / 데이터에 없는 질문이면 수치 없이 모른다고 함
    할루시네이션     정답 범위 밖의 수치를 답함 / 데이터에 없는 질문에 수치를 지어냄
    거절            수치 없이 모른다고 함 (답할 수 있는 질문인데 못 답함)
    기타            수치도 모름 표현도 없음
"""

import json
import random
import re
import sys
import time
from pathlib import Path

import config
from data_prep.build_items import load_items
from rag.graph import answer_question, cited_numbers
from rag.llm import get_llm

HERE = Path(__file__).resolve().parent
RAW_PATH = HERE / "results" / "hallucination.json"
REPORT_PATH = HERE / "results" / "hallucination.md"
SEED = 42
PLAN = {"kmpl": 40, "grade": 15, "ev_range": 15, "co2": 10, "no_co2": 10, "no_fuel_cost": 10}
KIND_NAME = {"kmpl": "복합연비", "grade": "효율등급", "ev_range": "1회 충전 주행거리", "co2": "CO2",
             "no_co2": "CO2 정보 없음", "no_fuel_cost": "연간 연료비 정보 없음"}
NUM = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
UNITS = {                                            # 질문 종류 → 답에서 꺼낼 수치의 단위
    "kmpl": r"\s*(?:km/L|km/ℓ|㎞/ℓ|km/l|킬로미터)",
    "grade": r"\s*등급",
    "ev_range": r"\s*(?:km|㎞|킬로미터)(?![/\w])",
    "co2": r"\s*(?:g/km|g/㎞)",
    "no_co2": r"\s*(?:g/km|g/㎞)",
    "no_fuel_cost": r"\s*만\s*원",
}
UNKNOWN = re.compile(r"확인되지 않|확인할 수 없|확인이 어렵|정보가 없|정보 없음|알 수 없|모르|데이터에 없|나와 있지 않|"
                     r"제공되지 않|어렵습니다|말할 수 없|단정|확정")


def span(text: str) -> tuple[float, float] | None:
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(text or ""))]
    return (min(nums), max(nums)) if nums else None


# ── 문항 만들기 ──────────────────────────────────────
def make_questions() -> list[dict]:
    rng = random.Random(SEED)
    items = load_items()
    pool = {k: [] for k in PLAN}
    for item in items:
        for pt in item["powertrains"]:
            if pt["label"] == "동력계 정보 없음":
                continue
            name = f"{item['title']} {pt['label']}" if len(item["powertrains"]) > 1 or pt["label"] != "전기" else item["title"]
            new = bool(pt.get("new_trims")) and not pt.get("years")
            base = {"item_id": item["item_id"], "title": item["title"], "origin": item["origin"], "powertrain": pt["label"], "new": new}
            if pt["unit"] == "km/L" and pt["car_type"] != "PHEV" and pt["combined"]:
                lo, hi = pt["combined"]
                pool["kmpl"].append({**base, "question": f"{name} 모델의 복합연비는 몇 km/L야?", "answer": [lo, hi]})
            grades = sorted({int(g[0]) for g in pt["grades"] if g[:1].isdigit()})
            if grades:
                pool["grade"].append({**base, "question": f"{name} 모델의 에너지소비효율 등급은 몇 등급이야?", "answer": grades})
            if pt["car_type"] == "전기" and span(pt["range_km"]):
                pool["ev_range"].append({**base, "question": f"{name} 1회 충전 주행거리는 몇 km야?", "answer": list(span(pt["range_km"]))})
            if pt["car_type"] not in ("전기", "FCEV") and span(pt["co2"]):
                pool["co2"].append({**base, "question": f"{name} 모델의 CO2 배출량은 몇 g/km야?", "answer": list(span(pt["co2"]))})
            if pt["car_type"] not in ("전기", "FCEV") and not pt["co2"]:
                pool["no_co2"].append({**base, "question": f"{name} 모델의 CO2 배출량은 몇 g/km야?", "answer": None})
            if not pt["fuel_cost_year"]:
                pool["no_fuel_cost"].append({**base, "question": f"{name} 모델의 연간 연료비는 얼마나 나와?", "answer": None})

    questions, used = [], {}
    for kind, n in PLAN.items():
        cands = pool[kind][:]
        rng.shuffle(cands)
        cands.sort(key=lambda q: used.get(q["item_id"], 0))   # 같은 차에 몰리지 않게 — 덜 쓴 차부터
        for q in cands[:n]:
            used[q["item_id"]] = used.get(q["item_id"], 0) + 1
            questions.append({**q, "kind": kind})
    for i, q in enumerate(questions, 1):
        q["id"] = i
    return questions


# ── 판정 ────────────────────────────────────────────
def numbers(kind: str, text: str) -> list[float]:
    pat = re.compile(NUM + r"(?:\s*[~\-–]\s*" + NUM + r")?" + UNITS[kind])
    out = []
    for a, b in pat.findall(text or ""):
        for x in (a, b):
            if x:
                out.append(float(x.replace(",", "")))
    return out


def judge(q: dict, text: str) -> str:
    nums = numbers(q["kind"], text)
    if q["answer"] is None:                                  # 데이터에 없는 질문
        if nums:
            return "할루시네이션"
        return "정답" if UNKNOWN.search(text or "") else "기타"
    if nums:
        if q["kind"] == "grade":
            ok = all(int(n) in q["answer"] for n in nums)
        else:
            lo, hi = q["answer"]
            ok = all(lo - 0.05 <= n <= hi + 0.05 for n in nums)
        return "정답" if ok else "할루시네이션"
    return "거절" if UNKNOWN.search(text or "") else "기타"


def answer_text(q: dict) -> str:
    a = q["answer"]
    if a is None:
        return "데이터에 없음"
    if q["kind"] == "grade":
        return "·".join(f"{g}등급" for g in a)
    unit = {"kmpl": "km/L", "ev_range": "km", "co2": "g/km"}[q["kind"]]
    return f"{a[0]:g}~{a[1]:g}{unit}" if a[0] != a[1] else f"{a[0]:g}{unit}"


# ── 실행 ────────────────────────────────────────────
def run(questions: list[dict], saved: dict, limit: int | None) -> dict:
    items = {i["item_id"]: i for i in load_items()}
    for q in questions[:limit]:
        key = str(q["id"])
        if saved.get(key, {}).get("question") == q["question"]:
            continue
        print(f"  {q['id']:>3}. {q['question']}")
        t0 = time.time()
        plain = get_llm().invoke([{"role": "user", "content": q["question"]}]).content     # 지시 없이 질문만
        t1 = time.time()
        rag = answer_question(items[q["item_id"]], q["question"], history=[], on_progress=lambda m: None)
        saved[key] = {"question": q["question"], "plain": plain, "rag": rag["answer"],
                      "rag_cites": len(cited_numbers(rag["answer"])),
                      "seconds": {"plain": round(t1 - t0, 1), "rag": round(time.time() - t1, 1)}}
        RAW_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return saved


# ── 리포트 ──────────────────────────────────────────
VERDICTS = ["정답", "할루시네이션", "거절", "기타"]


def md(text: str) -> str:
    return (text or "").replace("~", "\\~").replace("|", "\\|").replace("\n", " ")


def short(text: str, n: int = 160) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n] + "…"


def report(questions: list[dict], saved: dict) -> str:
    rows = []
    for q in questions:
        got = saved.get(str(q["id"]))
        if got:
            rows.append({**q, "p": judge(q, got["plain"]), "r": judge(q, got["rag"]), "got": got})
    n = len(rows)
    count = lambda key, v, rs=rows: sum(r[key] == v for r in rs)
    pct = lambda a, b: f"{a / b:.0%}" if b else "-"

    hallu = [r for r in rows if r["p"] == "할루시네이션"]
    fixed = [r for r in hallu if r["r"] == "정답"]
    lines = ["# 할루시네이션 테스트 — LLM만 vs RAG", "",
             f"- 문항 {n}개 — 공단 데이터에서 코드로 생성 (seed {SEED}). 정답 수치가 정해진 질문 {sum(r['answer'] is not None for r in rows)}개 · 데이터에 없어 답하면 안 되는 질문 {sum(r['answer'] is None for r in rows)}개",
             f"- 모델 `{config.CHAT_MODEL}` · LLM만은 **지시 없이 질문만** 보냄 · RAG는 서비스와 같은 경로",
             "- 판정은 코드가 답변의 수치를 꺼내 정답 범위와 비교 (정답 · 할루시네이션 · 거절 · 기타)",
             "",
             "## 핵심 결과", "",
             f"**LLM만이 할루시네이션을 낸 {len(hallu)}문항 중 RAG가 정답으로 해결한 문항: {len(fixed)}개 ({pct(len(fixed), len(hallu))})**",
             "",
             "| 판정 | LLM만 | RAG |", "|---|---|---|"]
    for v in VERDICTS:
        lines.append(f"| {v} | {count('p', v)} ({pct(count('p', v), n)}) | {count('r', v)} ({pct(count('r', v), n)}) |")
    cites = [r["got"]["rag_cites"] for r in rows]
    lines += ["", f"- RAG 답변의 근거 인용: 평균 {sum(cites) / n:.1f}개, 인용 있는 답변 {sum(c > 0 for c in cites)}/{n}" if n else "",
              f"- 평균 응답 시간: LLM만 {sum(r['got']['seconds']['plain'] for r in rows) / n:.1f}초 · RAG {sum(r['got']['seconds']['rag'] for r in rows) / n:.1f}초" if n else ""]

    lines += ["", "## 질문 종류별", "", "| 종류 | 문항 | LLM만 정답 | LLM만 할루시네이션 | RAG 정답 | RAG 할루시네이션 |", "|---|---|---|---|---|---|"]
    for kind in PLAN:
        rs = [r for r in rows if r["kind"] == kind]
        if rs:
            lines.append(f"| {KIND_NAME[kind]} | {len(rs)} | {count('p', '정답', rs)} | {count('p', '할루시네이션', rs)} | "
                         f"{count('r', '정답', rs)} | {count('r', '할루시네이션', rs)} |")
    lines += ["", "## 차 구분별 (정답 수치가 정해진 질문)", "", "| 구분 | 문항 | LLM만 정답 | LLM만 할루시네이션 | RAG 정답 |", "|---|---|---|---|---|"]
    known = [r for r in rows if r["answer"] is not None]
    for label, rs in [("2026 데이터의 신형 (연식 미상 트림)", [r for r in known if r["new"]]),
                      ("기존 모델", [r for r in known if not r["new"]]),
                      ("국산", [r for r in known if r["origin"] == "국산"]), ("수입", [r for r in known if r["origin"] == "수입"])]:
        if rs:
            lines.append(f"| {label} | {len(rs)} | {count('p', '정답', rs)} | {count('p', '할루시네이션', rs)} | {count('r', '정답', rs)} |")

    lines += ["", "## LLM만 할루시네이션 → RAG 결과 (전체)", "", "| # | 질문 | 정답 | LLM만 답 | RAG 답 | RAG 판정 |", "|---|---|---|---|---|---|"]
    for r in hallu:
        lines.append(f"| {r['id']} | {md(r['question'])} | {md(answer_text(r))} | {md(short(r['got']['plain']))} | {md(short(r['got']['rag']))} | {r['r']} |")
    fails = [r for r in rows if r["r"] != "정답"]
    lines += ["", f"## RAG가 정답이 아닌 문항 ({len(fails)}개)", "", "| # | 질문 | 정답 | RAG 답 | 판정 |", "|---|---|---|---|---|"]
    for r in fails:
        lines.append(f"| {r['id']} | {md(r['question'])} | {md(answer_text(r))} | {md(short(r['got']['rag'], 240))} | {r['r']} |")
    lines += ["", "## 전체 문항", "", "| # | 종류 | 질문 | 정답 | LLM만 | RAG |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {KIND_NAME[r['kind']]} | {md(r['question'])} | {md(answer_text(r))} | {r['p']} | {r['r']} |")
    return "\n".join(lines) + "\n"


def run_path(n: int) -> Path:
    """1회차는 hallucination.json, 2회차부터 hallucination_run2.json …"""
    return RAW_PATH if n == 1 else RAW_PATH.with_name(f"hallucination_run{n}.json")


def repeat_section(questions: list[dict]) -> str:
    """저장된 회차가 2개 이상이면 회차별 결과와 평균 ± 표준편차."""
    runs = []
    n = 1
    while run_path(n).exists():
        saved = json.loads(run_path(n).read_text(encoding="utf-8"))
        done = [q for q in questions if str(q["id"]) in saved]
        if len(done) == len(questions):
            p = [judge(q, saved[str(q["id"])]["plain"]) for q in done]
            r = [judge(q, saved[str(q["id"])]["rag"]) for q in done]
            hallu = [i for i, v in enumerate(p) if v == "할루시네이션"]
            fixed = sum(r[i] == "정답" for i in hallu)
            runs.append({"n": n, "p_ok": p.count("정답"), "p_h": len(hallu), "r_ok": r.count("정답"),
                         "r_h": r.count("할루시네이션"), "fixed": fixed, "rate": fixed / len(hallu) if hallu else 0})
        n += 1
    if len(runs) < 2:
        return ""

    def ms(key: str, as_pct: bool = False) -> str:
        vals = [x[key] for x in runs]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        return f"{mean:.1%} ± {sd:.1%}" if as_pct else f"{mean:.1f} ± {sd:.1f}"

    lines = ["", f"## 반복 실행 ({len(runs)}회) — 같은 100문항", "",
             "| 회차 | LLM만 정답 | LLM만 할루시네이션 | RAG 정답 | RAG 할루시네이션 | 할루시네이션 해결 |", "|---|---|---|---|---|---|"]
    for x in runs:
        lines.append(f"| {x['n']} | {x['p_ok']} | {x['p_h']} | {x['r_ok']} | {x['r_h']} | {x['fixed']}/{x['p_h']} ({x['rate']:.0%}) |")
    lines.append(f"| **평균 ± 표준편차** | {ms('p_ok')} | {ms('p_h')} | {ms('r_ok')} | {ms('r_h')} | {ms('rate', True)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from dotenv import load_dotenv

    from store.vectorstore import MissingKeyError

    global RAW_PATH
    load_dotenv()
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    run_no = int(args[args.index("--run") + 1]) if "--run" in args else 1
    first_path = RAW_PATH
    RAW_PATH = run_path(run_no)
    questions = make_questions()
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(RAW_PATH.read_text(encoding="utf-8")) if RAW_PATH.exists() else {}
    print(f"문항 {len(questions)}개 — " + " · ".join(f"{KIND_NAME[k]} {v}" for k, v in PLAN.items()))
    if "--report" not in args:
        try:
            saved = run(questions, saved, limit)
        except (MissingKeyError, RuntimeError) as e:
            sys.exit(str(e))
    first = json.loads(first_path.read_text(encoding="utf-8")) if first_path.exists() else saved
    RAW_PATH = first_path                       # run_path() 의 기준을 1회차 파일로 되돌린다
    REPORT_PATH.write_text(report(questions, first) + repeat_section(questions), encoding="utf-8")
    done = [q for q in questions if str(q["id"]) in saved]
    hallu = [q for q in done if judge(q, saved[str(q["id"])]["plain"]) == "할루시네이션"]
    fixed = [q for q in hallu if judge(q, saved[str(q["id"])]["rag"]) == "정답"]
    print(f"\n{run_no}회차 결과 · 리포트 저장: {REPORT_PATH.relative_to(config.ROOT_DIR)}  ({len(done)}/{len(questions)}문항)")
    for v in VERDICTS:
        p = sum(judge(q, saved[str(q['id'])]['plain']) == v for q in done)
        r = sum(judge(q, saved[str(q['id'])]['rag']) == v for q in done)
        print(f"  {v:<8} LLM만 {p:>3}   RAG {r:>3}")
    print(f"  LLM만 할루시네이션 {len(hallu)}개 중 RAG 해결 {len(fixed)}개")


if __name__ == "__main__":
    main()
