"""사실 판정 정확도 — 판정이 공단 데이터로 정해지는 주장 194개로 연비 사실 판정(F2010)을 채점한다.

    python -m evaluation.fact_check_test             # 194개 (중간에 끊겨도 다시 실행하면 이어서)
    python -m evaluation.fact_check_test --limit 4   # 앞 4개만 (동작 확인용)
    python -m evaluation.fact_check_test --report    # LLM 호출 없이 표만 다시 만든다
    결과: evaluation/results/fact_check.md · .json

주장 — 공단 데이터(items.json)에서 코드로 만든다. 판정 기준은 service/fact_check.py 의 정의와 같다. (seed 고정)
    "복합연비가 리터당 x km 넘는다던데?" · "한 번 충전에 x km 넘게 간대" · "에너지효율 N등급이래"

    사실 50              x 가 범위의 최솟값보다 작다 (모든 트림이 넘음) · 등급이 하나뿐인데 그 등급
    부분적으로 사실 50    x 가 범위 안 (일부 트림만 넘음) · 등급이 여럿인데 그중 하나
    사실 아님 50          x 가 범위의 최댓값보다 크다 (어느 트림도 못 넘음) · 데이터에 없는 등급
    확인되지 않음 44      CO2 · 연간 연료비가 "정보 없음"인 동력계의 CO2 · 연료비 주장
"""

import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import config
from data_prep.build_items import load_items
from service.fact_check import check_claim

HERE = Path(__file__).resolve().parent
RAW_PATH = HERE / "results" / "fact_check.json"
REPORT_PATH = HERE / "results" / "fact_check.md"
SEED = 7
LABELS = ["사실", "부분적으로 사실", "사실 아님", "확인되지 않음"]
# 판정별 · 주장 종류별 개수
PLAN = {
    "사실": {"kmpl": 25, "grade": 15, "ev": 10},
    "부분적으로 사실": {"kmpl": 25, "grade": 15, "ev": 10},
    "사실 아님": {"kmpl": 25, "grade": 15, "ev": 10},
    "확인되지 않음": {"co2": 14, "fuel": 30},          # 모호한 동력계를 빼면 "정보 없음" 후보가 이것뿐이다 (CO2 14 · 연료비 30)
}
KIND_NAME = {"kmpl": "복합연비", "grade": "효율등급", "ev": "1회 충전 주행거리", "co2": "CO2", "fuel": "연간 연료비"}


def span(text) -> tuple[float, float] | None:
    import re
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(text or ""))]
    return (min(nums), max(nums)) if nums else None


def claim_text(kind: str, name: str, x) -> str:
    return {
        "kmpl": f"{name} 복합연비가 리터당 {x:g}km 넘는다던데?",
        "ev": f"{name} 한 번 충전에 {x:g}km 넘게 간대",
        "grade": f"{name} 에너지효율 {x}등급이래",
        "co2": f"{name} CO2 배출량이 {x}g/km래",
        "fuel": f"{name} 연간 연료비가 {x}만 원 정도래",
    }[kind]


# ── 주장 만들기 ──────────────────────────────────────
def family(pt: dict) -> str:
    """이름이 헷갈리는 동력계끼리 한 묶음 — 하이브리드 · 플러그인 하이브리드는 같은 묶음으로 본다."""
    if pt["car_type"] in ("하이브리드", "PHEV") or "하이브리드" in pt["label"]:
        return "hybrid"
    for fuel in ("디젤", "LPG", "가솔린", "전기", "수소"):
        if fuel in pt["label"]:
            return fuel
    return pt["car_type"]


def make_claims() -> list[dict]:
    rng = random.Random(SEED)
    pool = {(label, kind): [] for label, kinds in PLAN.items() for kind in kinds}
    for item in load_items():
        for pt in item["powertrains"]:
            if pt["label"] == "동력계 정보 없음":
                continue
            # "하이브리드"처럼 배기량이 없는 이름이 같은 종류의 다른 동력계와 겹치면 주장이 모호하다 → 뺀다
            # (할루시네이션 테스트에서 "파나메라 하이브리드"가 2.9 플러그인 하이브리드와 섞여 오판이 났다)
            if not pt["label"][:1].isdigit() and any(o is not pt and family(o) == family(pt) for o in item["powertrains"]):
                continue
            name = f"{item['title']} {pt['label']}" if len(item["powertrains"]) > 1 or pt["label"] != "전기" else item["title"]
            base = {"item_id": item["item_id"], "title": item["title"], "powertrain": pt["label"]}
            add = lambda label, kind, x, fact: pool[(label, kind)].append(
                {**base, "label": label, "kind": kind, "claim": claim_text(kind, name, x), "fact": fact})

            # 복합연비 (내연기관 · 하이브리드, 범위가 있는 동력계)
            if pt["unit"] == "km/L" and pt["car_type"] != "PHEV" and pt["combined"]:
                lo, hi = pt["combined"]
                fact = f"복합 {lo:g}~{hi:g}km/L" if lo != hi else f"복합 {lo:g}km/L"
                if lo >= 6:
                    add("사실", "kmpl", math.floor(lo) - 1, fact)
                if hi - lo >= 1.0:
                    add("부분적으로 사실", "kmpl", round((lo + hi) / 2), fact) if lo < round((lo + hi) / 2) < hi else None
                add("사실 아님", "kmpl", math.ceil(hi) + 2, fact)
            # 1회 충전 주행거리 (전기)
            r = span(pt["range_km"]) if pt["car_type"] == "전기" else None
            if r:
                lo, hi = r
                fact = f"1회 충전 {lo:g}~{hi:g}km" if lo != hi else f"1회 충전 {lo:g}km"
                if lo >= 150:
                    add("사실", "ev", int(lo // 50 * 50) - 50 if lo % 50 == 0 else int(lo // 50 * 50), fact)
                mid = int((lo + hi) / 2 // 10 * 10)
                if hi - lo >= 30 and lo < mid < hi:
                    add("부분적으로 사실", "ev", mid, fact)
                add("사실 아님", "ev", int(hi // 50 * 50) + 100, fact)
            # 효율등급
            grades = sorted({int(g[0]) for g in pt["grades"] if g[:1].isdigit()})
            if grades:
                fact = "등급 " + "·".join(f"{g}등급" for g in grades)
                if len(grades) == 1:
                    add("사실", "grade", grades[0], fact)
                else:
                    add("부분적으로 사실", "grade", rng.choice(grades), fact)
                wrong = [g for g in range(1, 6) if g not in grades and abs(g - grades[0]) >= 2]
                if wrong:
                    add("사실 아님", "grade", rng.choice(wrong), fact)
            # 정보 없음 → 확인되지 않음
            if pt["car_type"] not in ("전기", "FCEV") and not pt["co2"]:
                add("확인되지 않음", "co2", rng.choice([95, 120, 145, 170, 190]), "CO2 정보 없음")
            if not pt["fuel_cost_year"]:
                add("확인되지 않음", "fuel", rng.choice([110, 140, 170, 200, 230]), "연간 연료비 정보 없음")

    claims, used = [], Counter()
    for label, kinds in PLAN.items():
        for kind, n in kinds.items():
            cands = pool[(label, kind)][:]
            rng.shuffle(cands)
            cands.sort(key=lambda c: used[c["item_id"]])          # 같은 차에 몰리지 않게
            if len(cands) < n:
                print(f"  주의: {label} · {KIND_NAME[kind]} 후보 {len(cands)}개 (목표 {n})")
            for c in cands[:n]:
                used[c["item_id"]] += 1
                claims.append(c)
    for i, c in enumerate(claims, 1):
        c["id"] = i
    return claims


# ── 실행 ────────────────────────────────────────────
def run(claims: list[dict], saved: dict, limit: int | None) -> dict:
    items = {i["item_id"]: i for i in load_items()}
    for c in claims[:limit]:
        key = str(c["id"])
        if saved.get(key, {}).get("claim") == c["claim"]:
            continue
        print(f"  {c['id']:>3}. [{c['label']}] {c['claim']}")
        t0 = time.time()
        out = check_claim(items[c["item_id"]], c["claim"], on_progress=lambda m: None)
        saved[key] = {"claim": c["claim"], "verdict": out["verdict"], "body": out["body"],
                      "cites": len(out["used"]), "seconds": round(time.time() - t0, 1)}
        RAW_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return saved


# ── 리포트 ──────────────────────────────────────────
def md(text: str) -> str:
    return " ".join((text or "").split()).replace("~", "\\~").replace("|", "\\|")


def report(claims: list[dict], saved: dict) -> str:
    rows = [{**c, "got": saved[str(c["id"])]} for c in claims if str(c["id"]) in saved]
    n = len(rows)
    ok = [r for r in rows if r["got"]["verdict"] == r["label"]]
    pct = lambda a, b: f"{a / b:.0%}" if b else "-"
    lines = ["# 사실 판정 정확도 (F2010)", "",
             f"- 주장 {n}개 — 공단 데이터에서 코드로 생성 (seed {SEED}). 판정 기준은 service/fact_check.py 의 정의와 같다",
             "- 사실: 모든 트림이 주장을 만족 · 부분적으로 사실: 일부 트림만 · 사실 아님: 어느 트림도 아님 · 확인되지 않음: 근거에 \"정보 없음\"",
             "", "## 핵심 결과", "", f"**정확도 {len(ok)}/{n} ({pct(len(ok), n)})**", "",
             "## 혼동 행렬 (행: 정답 판정, 열: 서비스 판정)", "",
             "| 정답 \\ 판정 | " + " | ".join(LABELS) + " | 정답률 |", "|---|" + "---|" * (len(LABELS) + 1)]
    for gold in LABELS:
        rs = [r for r in rows if r["label"] == gold]
        cells = [str(sum(r["got"]["verdict"] == pred for r in rs)) for pred in LABELS]
        cells[LABELS.index(gold)] = f"**{cells[LABELS.index(gold)]}**"
        lines.append(f"| {gold} | " + " | ".join(cells) + f" | {pct(sum(r['got']['verdict'] == gold for r in rs), len(rs))} |")
    lines += ["", "## 판정별 정밀도 · 재현율", "", "| 판정 | 정밀도 | 재현율 |", "|---|---|---|"]
    for lab in LABELS:
        pred = [r for r in rows if r["got"]["verdict"] == lab]
        gold = [r for r in rows if r["label"] == lab]
        tp = sum(r["label"] == lab for r in pred)
        lines.append(f"| {lab} | {pct(tp, len(pred))} | {pct(tp, len(gold))} |")
    lines += ["", "## 주장 종류별", "", "| 정답 판정 | 주장 종류 | 개수 | 정답 |", "|---|---|---|---|"]
    for lab, kinds in PLAN.items():
        for kind in kinds:
            rs = [r for r in rows if r["label"] == lab and r["kind"] == kind]
            if rs:
                lines.append(f"| {lab} | {KIND_NAME[kind]} | {len(rs)} | {sum(r['got']['verdict'] == lab for r in rs)} |")
    cites = [r["got"]["cites"] for r in rows]
    lines += ["", f"- 근거 인용: 판정 {sum(c > 0 for c in cites)}/{n}건이 근거를 인용 · 평균 판정 시간 {sum(r['got']['seconds'] for r in rows) / n:.1f}초" if n else ""]
    wrong = [r for r in rows if r["got"]["verdict"] != r["label"]]
    lines += ["", f"## 틀린 판정 ({len(wrong)}개)", "", "| # | 주장 | 데이터 | 정답 | 서비스 판정 | 판정 이유 (앞부분) |", "|---|---|---|---|---|---|"]
    for r in wrong:
        lines.append(f"| {r['id']} | {md(r['claim'])} | {md(r['fact'])} | {r['label']} | {r['got']['verdict']} | {md(r['got']['body'])[:180]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from dotenv import load_dotenv

    from store.vectorstore import MissingKeyError

    load_dotenv()
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    claims = make_claims()
    print(f"주장 {len(claims)}개 — " + " · ".join(f"{lab} {sum(c['label'] == lab for c in claims)}" for lab in LABELS))
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(RAW_PATH.read_text(encoding="utf-8")) if RAW_PATH.exists() else {}
    if "--report" not in args:
        try:
            saved = run(claims, saved, limit)
        except (MissingKeyError, RuntimeError) as e:
            sys.exit(str(e))
    REPORT_PATH.write_text(report(claims, saved), encoding="utf-8")
    done = [c for c in claims if str(c["id"]) in saved]
    ok = sum(saved[str(c["id"])]["verdict"] == c["label"] for c in done)
    print(f"\n결과 저장: {REPORT_PATH.relative_to(config.ROOT_DIR)}  ({len(done)}/{len(claims)}개) — 정확도 {ok}/{len(done)}")


if __name__ == "__main__":
    main()
