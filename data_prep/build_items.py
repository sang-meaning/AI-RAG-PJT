"""항목 만들기 — 트림 단위 원본을 모델 단위 항목으로 묶고, 항목 1건을 검색 텍스트 1개로 만든다. (F2001)

준비:
    python -m data_prep.collect_careff      # data/raw/careff.json 이 있어야 한다

실행 (프로젝트 폴더에서):
    python -m data_prep.build_items

입력:
    data/raw/careff.json      공단 표시연비 원본 (트림 3,732건)
    data_prep/items.csv       항목 목록 — 직접 구성 (모델 이름 · 차체 · 위키 제목 · 트림을 고르는 정규식)

결과:
    data/items/items.json     항목 1건 = {메타데이터, 동력계별 요약, 트림 목록, 검색 텍스트}

묶는 규칙
    항목(모델)    items.csv 한 줄. comp_nm(제조사)과 pattern(모델명 정규식)이 모두 맞는 트림을 모은다.
    동력계        같은 모델 안에서 연료 · 배기량 · 터보 여부가 같은 트림끼리 묶는다. 예) "1.6 하이브리드"
    검색 텍스트    사용자가 무엇으로 차를 찾을지(차체, 연료, 연비, 등급, 연식)를 기준으로 속성을 넣는다.
                  빠진 속성으로는 검색이 걸리지 않는다. (명세서 2.2 항목 텍스트 설계)

한 트림이 두 항목에 동시에 걸리면 정규식이 잘못된 것이므로 멈춘다.
"""

import csv
import json
import re
import sys
from collections import Counter, defaultdict

import config

ITEMS_CSV = config.ROOT_DIR / "data_prep" / "items.csv"
ITEMS_JSON = config.ITEMS_DIR / "items.json"

# 동력계 이름과 정렬 순서 — 위에 있을수록 텍스트에서 먼저 나온다.
FUEL_LABEL = {"휘발유": "가솔린", "경유": "디젤", "LPG": "LPG"}
TYPE_ORDER = ["전기", "FCEV", "하이브리드", "PHEV", "내연기관"]
TURBO = re.compile(r"T-?GDI|터보|turbo|\d\.\dT\b", re.IGNORECASE)


# ── 값 다듬기 ─────────────────────────────────────────
def num(value: str) -> float | None:
    """'11.2' → 11.2, 'NULL' · '' → None"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def unit_of(car_type: str) -> str:
    """연비 단위. 전기차는 전비(km/kWh), 수소차는 km/kg 이다."""
    return {"전기": "km/kWh", "FCEV": "km/kg"}.get(car_type, "km/L")


def powertrain_of(row: dict) -> str:
    """트림 1건의 동력계 이름. 예) '1.6 가솔린 터보', '1.6 하이브리드', '전기'"""
    car_type = row["CAR_TYPE"]
    if car_type == "전기":
        return "전기"
    if car_type == "FCEV":
        return "수소전기"
    cc = num(row["ENGINE_DISPLACEMENT"])
    size = f"{round(cc / 1000, 1):.1f} " if cc else ""
    if car_type == "하이브리드":
        return f"{size}하이브리드"
    if car_type == "PHEV":
        return f"{size}플러그인 하이브리드"
    turbo = " 터보" if TURBO.search(row["MODEL_NM"]) else ""
    return f"{size}{FUEL_LABEL.get(row['FUEL_NM'], row['FUEL_NM'])}{turbo}"


def span(values: list, fmt: str = "{:g}") -> str:
    """[18.5, 21.1, 19.5] → '18.5~21.1', 값이 하나면 '18.5'"""
    values = [v for v in values if v is not None]
    if not values:
        return ""
    lo, hi = min(values), max(values)
    return fmt.format(lo) if lo == hi else f"{fmt.format(lo)}~{fmt.format(hi)}"


def year_span(years: list[int]) -> str:
    return f"{min(years)}년식" if min(years) == max(years) else f"{min(years)}~{max(years)}년식"


# ── 묶기 ─────────────────────────────────────────────
def load_raw() -> tuple[dict, list[dict]]:
    if not config.CAREFF_RAW_PATH.exists():
        sys.exit("data/raw/careff.json 이 없습니다. 먼저 python -m data_prep.collect_careff 를 실행하세요.")
    with open(config.CAREFF_RAW_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    return raw["meta"], raw["items"]


def load_item_specs() -> list[dict]:
    with open(ITEMS_CSV, encoding="utf-8-sig") as f:
        specs = list(csv.DictReader(f))
    for spec in specs:
        spec["_comp"] = re.compile(spec["comp_nm"])
        spec["_pattern"] = re.compile(spec["pattern"])
    return specs


def match_trims(specs: list[dict], rows: list[dict]) -> tuple[dict, Counter]:
    """트림을 항목에 나눠 담는다. (항목별 트림 목록, 어느 항목에도 안 걸린 트림의 제조사별 건수)"""
    by_item = defaultdict(list)
    unmatched = Counter()
    for row in rows:
        name = row["MODEL_NM"].strip()
        hits = [s["item_id"] for s in specs if s["_comp"].search(row["COMP_NM"]) and s["_pattern"].search(name)]
        if len(hits) > 1:
            sys.exit(f"트림 '{name}' 이 여러 항목 {hits} 에 걸립니다. items.csv 의 pattern 을 고치세요.")
        if hits:
            by_item[hits[0]].append(row)
        else:
            unmatched[row["COMP_NM"].strip()] += 1
    return by_item, unmatched


def summarize_powertrain(label: str, rows: list[dict]) -> dict:
    """같은 동력계 트림들을 하나의 요약으로 만든다. 연식만 다르고 수치가 같은 트림은 한 줄로 합친다."""
    car_type = rows[0]["CAR_TYPE"]
    trims = {}
    for row in rows:
        key = (row["MODEL_NM"].strip(), row["DISPLAY_EFF"], row["URBAN_EFF"], row["HIGHWAY_EFF"],
               row["CO2_OUTPUT"], row["GRADE"], row["RANGE_PER_CHARGE"])
        if key not in trims:
            trims[key] = {
                "name": row["MODEL_NM"].strip(),
                "years": [],
                "fuel": row["FUEL_NM"],
                "displacement_cc": num(row["ENGINE_DISPLACEMENT"]),
                "gear": row["GEAR_TYPE"],
                "combined": num(row["DISPLAY_EFF"]),
                "urban": num(row["URBAN_EFF"]),
                "highway": num(row["HIGHWAY_EFF"]),
                "grade": row["GRADE"],
                "co2": num(row["CO2_OUTPUT"]),
                "range_km": num(row["RANGE_PER_CHARGE"]),
                "fuel_cost_year": num(row["ESTIMATED_FUEL_COST"]),
            }
        trims[key]["years"].append(int(row["YEAR"]))

    trim_list = sorted(trims.values(), key=lambda t: (-(t["combined"] or 0), t["name"]))
    for t in trim_list:
        t["years"] = sorted(set(t["years"]))

    years = [y for t in trim_list for y in t["years"]]
    return {
        "label": label,
        "car_type": car_type,
        "unit": unit_of(car_type),
        "years": [min(years), max(years)],
        "combined": [min(t["combined"] for t in trim_list), max(t["combined"] for t in trim_list)],
        "grades": sorted({t["grade"] for t in trim_list}),
        "co2": span([t["co2"] for t in trim_list], "{:.0f}"),
        "range_km": span([t["range_km"] for t in trim_list], "{:.0f}"),
        "fuel_cost_year": span([t["fuel_cost_year"] / 10000 if t["fuel_cost_year"] else None for t in trim_list], "{:.0f}"),
        "trims": trim_list,
    }


def powertrain_line(pt: dict) -> str:
    """동력계 요약 한 줄. 예) '1.6 하이브리드 (2020~2023년식): 복합연비 18.5~21.1km/L, 1등급, CO2 74~85g/km, …'"""
    parts = [f"복합 {span(pt['combined'])}{pt['unit']}"]
    parts.append("등급 " + "·".join(pt["grades"]))
    if pt["co2"]:
        parts.append(f"CO2 {pt['co2']}g/km")
    if pt["range_km"]:
        parts.append(f"1회 충전 주행거리 {pt['range_km']}km")
    if pt["fuel_cost_year"]:
        parts.append(f"예상 연간 연료비 {pt['fuel_cost_year']}만 원")
    return f"- {pt['label']} ({year_span(pt['years'])}, 트림 {len(pt['trims'])}개): " + ", ".join(parts)


def build_item(spec: dict, rows: list[dict], registered: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[powertrain_of(row)].append(row)
    powertrains = [summarize_powertrain(label, g) for label, g in groups.items()]
    powertrains.sort(key=lambda p: (TYPE_ORDER.index(p["car_type"]), -p["combined"][1]))

    years = [y for p in powertrains for y in p["years"]]
    kmpl = [p["combined"][1] for p in powertrains if p["unit"] == "km/L"]
    grades = [int(g[0]) for p in powertrains for g in p["grades"] if g[0].isdigit()]
    ranges = [t["range_km"] for p in powertrains for t in p["trims"] if t["range_km"]]
    labels = [p["label"] for p in powertrains]
    trim_count = sum(len(p["trims"]) for p in powertrains)

    # 검색 텍스트 — 항목 1건 = 텍스트 1개 = 청크 1개 (F2001 · F2002)
    lines = [
        f"{spec['brand']} {spec['model']} — {spec['origin']} {spec['body_type']}",
        f"수록 연식: {year_span(years)} · 트림 {trim_count}개",
        f"동력계: {', '.join(labels)}",
        "동력계별 공인 표시연비:",
        *[powertrain_line(p) for p in powertrains],
        f"출처: {config.SOURCES['kea_careff']['name']} ({registered} 등록 데이터)",
    ]

    return {
        "item_id": spec["item_id"],
        "brand": spec["brand"],
        "model": spec["model"],
        "title": f"{spec['brand']} {spec['model']}",
        "origin": spec["origin"],
        "body_type": spec["body_type"],
        "kowiki_title": spec["kowiki_title"],
        # Vector DB 메타데이터로 그대로 쓸 값 — Chroma 는 None 을 받지 않으므로 없으면 0 으로 둔다.
        "meta": {
            "item_id": spec["item_id"],
            "title": f"{spec['brand']} {spec['model']}",
            "brand": spec["brand"],
            "origin": spec["origin"],
            "body_type": spec["body_type"],
            "kowiki_title": spec["kowiki_title"],
            "year_min": min(years),
            "year_max": max(years),
            "powertrains": ", ".join(labels),
            "has_ev": any(p["car_type"] == "전기" for p in powertrains),
            "has_hybrid": any(p["car_type"] in ("하이브리드", "PHEV") for p in powertrains),
            "best_kmpl": max(kmpl) if kmpl else 0.0,         # 내연기관 · 하이브리드 중 가장 높은 복합연비
            "best_grade": min(grades) if grades else 0,      # 1이 가장 좋다. 등급이 없으면 0
            "ev_range_max": max(ranges) if ranges else 0.0,
            "trim_count": trim_count,
            "source": "kea_careff",
        },
        "powertrains": powertrains,
        "text": "\n".join(lines),
    }


def load_items() -> list[dict]:
    """다른 모듈(색인 · 화면)에서 항목 목록을 읽을 때 쓴다."""
    if not ITEMS_JSON.exists():
        raise FileNotFoundError("data/items/items.json 이 없습니다. python -m data_prep.build_items 를 실행하세요.")
    with open(ITEMS_JSON, encoding="utf-8") as f:
        return json.load(f)["items"]


def main() -> None:
    meta, rows = load_raw()
    specs = load_item_specs()
    by_item, unmatched = match_trims(specs, rows)

    registered = ", ".join(meta["registered_dates"])
    items = [build_item(spec, by_item[spec["item_id"]], registered) for spec in specs if by_item[spec["item_id"]]]
    empty = [spec["item_id"] for spec in specs if not by_item[spec["item_id"]]]

    config.ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "meta": {
            "source": config.SOURCES["kea_careff"],
            "registered": registered,
            "item_count": len(items),
            "trim_rows_used": sum(len(v) for v in by_item.values()),
            "trim_rows_total": len(rows),
        },
        "items": items,
    }
    with open(ITEMS_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lengths = sorted(len(item["text"]) for item in items)
    print(f"저장: {ITEMS_JSON.relative_to(config.ROOT_DIR)}")
    print(f"  항목 {len(items)}건 · 사용한 트림 {out['meta']['trim_rows_used']}/{len(rows)}건")
    print(f"  검색 텍스트 길이 — 최소 {lengths[0]} · 중간 {lengths[len(lengths) // 2]} · 최대 {lengths[-1]}자")
    if empty:
        print(f"  주의: 트림이 하나도 없는 항목 {empty}")
    print(f"  항목에 들어가지 않은 트림 (제조사별 상위): {dict(unmatched.most_common(6))}")

    sample = next(item for item in items if item["item_id"] == "hyundai_avante")
    print("\n── 예시: 항목 1건의 검색 텍스트 ──\n" + sample["text"])


if __name__ == "__main__":
    main()
