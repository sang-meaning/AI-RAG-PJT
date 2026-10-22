"""조건 기반 항목 탐색 — 자연어 조건으로 맞는 차만 골라 보여 준다. (F2011)

    find_cars("연비 좋은 하이브리드 SUV", on_progress) → {conditions, condition_text, candidates, results}

왜 의미 검색만 쓰지 않는가
    임베딩 검색은 "SUV", "하이브리드" 같은 단어의 의미는 잡지만 "연비 좋은", "15km/L 이상" 같은 숫자 비교는 못 한다.
    (4단계 실험: "연비 좋은 하이브리드 SUV" → 레인지로버 3종. 텍스트에 '하이브리드'가 많을 뿐 연비는 낮다)
    그래서 네 단계로 나눈다.

    ① 조건 읽기     LLM이 문장을 정해진 칸(JSON)으로 정리한다. 차체 · 국산/수입 · 브랜드 · 동력 · 연비 하한 · 주행거리 하한 · 등급 · 정렬
    ② 메타 필터     ①의 숫자 · 범주 조건은 LLM이 아니라 코드가 항목 메타데이터로 거른다. (틀릴 여지를 없앤다)
    ③ 순서 정하기   정렬 조건("연비 좋은")이 있으면 그 값으로, 없으면 나머지 조건 문장과의 의미 유사도로 정렬한다.
    ④ LLM 선별     상위 후보만 보여 주고 조건에 어긋나는 차를 빼게 한다. 이유는 후보 정보에 있는 수치로만 쓴다.
                   순서는 ③의 순서를 그대로 쓴다. (실험: 순서 유지 지시가 없으면 연비 2위 셀토스를 이유 없이 빼먹었다)

실행 (프로젝트 폴더에서, LLM 2회 + 필요하면 임베딩 1회):
    python -m service.search "연비 좋은 하이브리드 SUV"
    python -m service.search "한 번 충전에 500km 넘게 가는 국산 전기차"
"""

import sys

import config
from data_prep.build_items import load_items
from rag.llm import ask, parse_json_list, parse_json_object
from store.vectorstore import get_store

BODY_TYPES = ["SUV", "세단", "해치백", "MPV", "픽업", "쿠페", "왜건", "컨버터블", "트럭", "밴"]
POWERTRAINS = ["가솔린", "디젤", "LPG", "하이브리드", "플러그인 하이브리드", "전기", "수소"]
SORTS = {"kmpl": "복합연비 높은 순", "ev_range": "1회 충전 주행거리 긴 순", "grade": "효율등급 좋은 순"}

CONDITION_SYSTEM = """너는 자동차 검색 조건을 정리하는 도우미다.
사용자가 찾는 차의 조건을 아래 칸에 맞춰 JSON 객체 하나로만 출력한다. 설명이나 코드 블록을 쓰지 않는다.

{{
  "body_type": [],        // 차체. 다음 중에서만: {body_types}
  "origin": null,         // "국산" 또는 "수입"
  "brand": [],            // 브랜드. 다음 중에서만: {brands}
  "powertrain": [],       // 동력. 다음 중에서만: {powertrains}
  "min_kmpl": null,       // 내연기관 · 하이브리드 복합연비 하한(km/L). 예) "리터당 15km 이상" → 15
  "min_ev_range": null,   // 전기차 1회 충전 주행거리 하한(km). 예) "500km 넘게" → 500
  "max_grade": null,      // 효율등급 상한(1~5). 예) "1등급" → 1, "2등급 이상" → 2
  "year_min": null,       // 연식 하한. 예) "2022년식 이후" → 2022
  "sort": null,           // "kmpl"(연비 좋은 순) · "ev_range"(주행거리 긴 순) · "grade"(등급 좋은 순)
  "keywords": ""          // 위 칸에 담지 못한 나머지 조건을 짧게. 예) "가족용 7인승"
}}

규칙
- 문장에 없는 조건은 넣지 않는다. 빈 배열이나 null 로 둔다.
- "연비 좋은", "효율 좋은"처럼 숫자가 없으면 min_kmpl 은 null 로 두고 sort 를 "kmpl" 로 한다.
- "전기차"는 powertrain ["전기"], "미니밴"은 body_type ["MPV"], "경차"는 keywords 에 둔다."""

SELECT_SYSTEM = """너는 자동차 구매 상담원이다. 사용자의 조건과 후보 차 목록이 주어진다.
후보 중 조건에 맞는 차만 골라 JSON 배열로만 출력한다. 설명이나 코드 블록을 쓰지 않는다.

규칙
- 후보는 이미 조건에 맞는 순서(연비 · 주행거리 · 등급 순 또는 의미가 가까운 순)로 정렬되어 있다.
  조건에 어긋나는 차만 빼고, 순서를 바꾸지 말고 앞에서부터 최대 {max_results}대를 고른다. 맞는 차가 없으면 [] 를 출력한다.
- 각 원소는 {{"item_id": "후보에 적힌 ID 그대로", "reason": "고른 이유 한 문장"}} 이다.
- 이유에는 후보 정보에 적힌 수치만 쓴다. 후보 정보에 없는 사실(가격, 승차 인원 등)을 지어내지 않는다.
- 후보 정보로 판단할 수 없는 조건은 이유에 "○○는 데이터에서 확인되지 않음"이라고 밝힌다.

출력 예) [{{"item_id": "kia_niro", "reason": "1.6 하이브리드 복합 최대 20.8km/L, 1등급"}}]"""

SELECT_USER = """[사용자 조건]
{query}

[후보 차]
{candidates}"""


# ── ① 조건 읽기 ──────────────────────────────────────
def _brands(items: list[dict]) -> list[str]:
    return sorted({item["brand"] for item in items})


def _number(value) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def parse_conditions(query: str, items: list[dict]) -> dict:
    """LLM 답을 받아 허용된 값만 남긴다. LLM이 목록에 없는 값을 써도 필터가 엉뚱해지지 않게."""
    brands = _brands(items)
    raw = parse_json_object(ask(
        CONDITION_SYSTEM.format(body_types=", ".join(BODY_TYPES), brands=", ".join(brands),
                                powertrains=", ".join(POWERTRAINS)),
        query,
    ))
    pick = lambda key, allowed: [v for v in raw.get(key) or [] if v in allowed] if isinstance(raw.get(key), list) else []
    grade = _number(raw.get("max_grade"))
    year = _number(raw.get("year_min"))
    return {
        "body_type": pick("body_type", BODY_TYPES),
        "origin": raw.get("origin") if raw.get("origin") in ("국산", "수입") else None,
        "brand": pick("brand", brands),
        "powertrain": pick("powertrain", POWERTRAINS),
        "min_kmpl": _number(raw.get("min_kmpl")),
        "min_ev_range": _number(raw.get("min_ev_range")),
        "max_grade": int(grade) if grade and 1 <= grade <= 5 else None,
        "year_min": int(year) if year and 1990 <= year <= 2100 else None,
        "sort": raw.get("sort") if raw.get("sort") in SORTS else None,
        "keywords": str(raw.get("keywords") or "").strip(),
    }


def describe(cond: dict) -> str:
    """화면에 보여 줄 '적용한 조건' 한 줄. 사용자가 조건이 잘 읽혔는지 확인할 수 있게."""
    parts = []
    parts += cond["body_type"] + ([cond["origin"]] if cond["origin"] else []) + cond["brand"] + cond["powertrain"]
    if cond["min_kmpl"]:
        parts.append(f"복합연비 {cond['min_kmpl']:g}km/L 이상")
    if cond["min_ev_range"]:
        parts.append(f"1회 충전 {cond['min_ev_range']:g}km 이상")
    if cond["max_grade"]:
        parts.append(f"{cond['max_grade']}등급 이상")
    if cond["year_min"]:
        parts.append(f"{cond['year_min']}년식 이후")
    if cond["sort"]:
        parts.append(SORTS[cond["sort"]])
    if cond["keywords"]:
        parts.append(f"“{cond['keywords']}”")
    return " · ".join(parts) or "조건 없음"


# ── ② 메타 필터 ──────────────────────────────────────
def _matches_powertrain(pt: dict, wanted: str) -> bool:
    car_type, label = pt["car_type"], pt["label"]
    return {
        "전기": car_type == "전기",
        "수소": car_type == "FCEV",
        "하이브리드": car_type in ("하이브리드", "PHEV"),
        "플러그인 하이브리드": car_type == "PHEV",
        "디젤": "디젤" in label,
        "가솔린": "가솔린" in label,
        "LPG": "LPG" in label,
    }.get(wanted, False)


def _target_powertrains(item: dict, cond: dict) -> list[dict]:
    """조건의 동력에 해당하는 동력계만. 동력 조건이 없으면 전부. 연비 · 등급 비교는 이 동력계로만 한다."""
    if not cond["powertrain"]:
        return item["powertrains"]
    return [p for p in item["powertrains"] if any(_matches_powertrain(p, w) for w in cond["powertrain"])]


def metrics(item: dict, cond: dict) -> dict:
    pts = _target_powertrains(item, cond)
    kmpl = [p["combined"][1] for p in pts if p["unit"] == "km/L" and p["combined"][1]]
    ranges = [t["range_km"] for p in pts for t in p["trims"] if t["range_km"] and p["car_type"] == "전기"]
    grades = [int(g[0]) for p in pts for g in p["grades"] if g[:1].isdigit()]
    return {"pts": pts, "kmpl": max(kmpl) if kmpl else None, "ev_range": max(ranges) if ranges else None,
            "grade": min(grades) if grades else None}


def filter_items(items: list[dict], cond: dict) -> list[tuple[dict, dict]]:
    out = []
    for item in items:
        meta = item["meta"]
        if cond["body_type"] and item["body_type"] not in cond["body_type"]:
            continue
        if cond["origin"] and item["origin"] != cond["origin"]:
            continue
        if cond["brand"] and item["brand"] not in cond["brand"]:
            continue
        if cond["year_min"] and meta["year_max"] and meta["year_max"] < cond["year_min"]:
            continue                              # 연식을 모르는 신형(year_max 0)은 남긴다
        m = metrics(item, cond)
        if not m["pts"]:
            continue
        if cond["min_kmpl"] and (m["kmpl"] is None or m["kmpl"] < cond["min_kmpl"]):
            continue
        if cond["min_ev_range"] and (m["ev_range"] is None or m["ev_range"] < cond["min_ev_range"]):
            continue
        if cond["max_grade"] and (m["grade"] is None or m["grade"] > cond["max_grade"]):
            continue
        out.append((item, m))
    return out


# ── ③ 순서 정하기 ─────────────────────────────────────
def rank(matched: list[tuple[dict, dict]], cond: dict, query: str) -> list[tuple[dict, dict]]:
    if cond["sort"] == "kmpl":
        return sorted(matched, key=lambda x: -(x[1]["kmpl"] or 0))
    if cond["sort"] == "ev_range":
        return sorted(matched, key=lambda x: -(x[1]["ev_range"] or 0))
    if cond["sort"] == "grade":
        return sorted(matched, key=lambda x: (x[1]["grade"] or 9, -(x[1]["kmpl"] or 0)))
    if len(matched) <= config.SEARCH_CANDIDATES:
        return matched
    # 정렬 조건이 없으면 남은 후보 안에서 의미 유사도로 고른다. (메타 컬렉션을 후보 ID로 좁혀 검색)
    by_id = {item["item_id"]: (item, m) for item, m in matched}
    docs = get_store(config.META_COLLECTION).similarity_search(
        cond["keywords"] or query, k=config.SEARCH_CANDIDATES, filter={"item_id": {"$in": list(by_id)}})
    return [by_id[d.metadata["item_id"]] for d in docs if d.metadata["item_id"] in by_id]


def stat_line(item: dict, m: dict) -> str:
    """카드에 보여 줄 대표 수치 한 줄 — 공단 데이터 값 그대로."""
    parts = []
    if m["kmpl"]:
        parts.append(f"복합 최대 {m['kmpl']:g}km/L")
    if m["ev_range"]:
        parts.append(f"1회 충전 최대 {m['ev_range']:g}km")
    if m["grade"]:
        parts.append(f"최고 {m['grade']}등급")
    return " · ".join(parts)


# ── ④ LLM 선별 ───────────────────────────────────────
def select(query: str, ranked: list[tuple[dict, dict]]) -> list[dict]:
    top = ranked[: config.SEARCH_CANDIDATES]
    listing = "\n\n".join(f"ID: {item['item_id']}\n{item['text']}" for item, _ in top)   # 항목 텍스트는 최대 1.4천 자 — 자르지 않는다
    picked = parse_json_list(ask(
        SELECT_SYSTEM.format(max_results=config.SEARCH_MAX_RESULTS),
        SELECT_USER.format(query=query, candidates=listing),
    ))
    by_id = {item["item_id"]: (item, m) for item, m in top}
    order = {item_id: n for n, item_id in enumerate(by_id)}
    picked = sorted((p for p in picked if isinstance(p, dict) and p.get("item_id") in by_id),
                    key=lambda p: order[p["item_id"]])      # LLM은 고르기만, 순서는 ③의 순서
    results, seen = [], set()
    for p in picked:
        if p["item_id"] in seen:
            continue                                  # 후보에 없는 ID를 지어내면 위에서 이미 버렸다
        seen.add(p["item_id"])
        item, m = by_id[p["item_id"]]
        results.append({"item_id": item["item_id"], "title": item["title"],
                        "label": f"{item['origin']} {item['body_type']}",
                        "reason": str(p.get("reason", "")).strip(), "stat": stat_line(item, m)})
    return results[: config.SEARCH_MAX_RESULTS]


def find_cars(query: str, on_progress=print) -> dict:
    items = load_items()
    on_progress("조건을 정리하는 중…")
    cond = parse_conditions(query, items)
    matched = filter_items(items, cond)
    on_progress(f"조건에 맞는 차 {len(matched)}대 — 후보를 고르는 중…")
    results = select(query, rank(matched, cond, query)) if matched else []
    return {"conditions": cond, "condition_text": describe(cond), "candidates": len(matched), "results": results}


def main() -> None:
    from dotenv import load_dotenv

    from store.vectorstore import MissingKeyError

    load_dotenv()
    if len(sys.argv) < 2:
        sys.exit('사용법: python -m service.search "연비 좋은 하이브리드 SUV"')
    try:
        out = find_cars(sys.argv[1], on_progress=lambda m: print(f"  … {m}"))
    except (MissingKeyError, RuntimeError) as e:
        sys.exit(str(e))
    print(f"\n적용한 조건: {out['condition_text']}  (메타 필터 통과 {out['candidates']}대)")
    for r in out["results"]:
        print(f"  - {r['title']} ({r['label']}) · {r['stat']}\n    {r['reason']}")
    if not out["results"]:
        print("  조건에 맞는 차를 찾지 못했습니다.")


if __name__ == "__main__":
    main()
