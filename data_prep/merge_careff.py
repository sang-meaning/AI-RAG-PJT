"""두 공단 데이터 합치기 — 2024 API(필드가 많음) + 2026 파일(최신)을 트림 하나의 형식으로 맞춘다.

준비:
    python -m data_prep.collect_careff          # data/raw/careff.json (2024-11-29 등록, API)
    data/raw/careff_file_20260424.csv           # 공공데이터포털에서 받은 파일 (2026-04-24 기준)

실행 (프로젝트 폴더에서):
    python -m data_prep.merge_careff

결과:
    data/raw/careff_merged.json   {"meta": {출처 · 건수 · 규칙}, "trims": [트림 1건씩, 같은 형식]}

두 데이터는 같은 기관(한국에너지공단)의 같은 제도 데이터다. 겹치는 트림 2,960종은 값이 97% 같다.
    API (2024-11)   필드 16개 — 연식 · 연료 · 동력 유형 · 배기량 · 변속기 · CO2 · 연간 연료비까지 있다. 대신 2024년에 멈춰 있다.
    파일 (2026-04)  필드 9개 — 최신 모델이 있다. 대신 연식 · 연료 · CO2 · 연간 연료비가 없다.

합치는 규칙 (트림 = 모델명 + 제조사)
    ① 두 곳에 다 있는 트림   API 값을 쓴다. (연식별로 나뉜 행과 CO2 등 필드가 그대로 남는다)
                            파일에만 있는 '유형'(일반형 · 다목적형 …)과 PHEV 전기 모드 전비를 덧붙인다.
    ② API에만 있는 트림      그대로 둔다. (2026 파일에서 빠진 단종 트림 — 중고차 비교에 필요하다)
    ③ 파일에만 있는 트림      있는 값만 쓴다. 연료 · 동력 유형은 등급 · 주행거리 · 이름에 명확한 표시가 있을 때만 붙인다.
                            ("HEV", "디젤", "LPI", "GDI" 같은 글자). 표시가 없으면 비워 둔다 — 틀리게 채우는 것보다 낫다.
                            연식은 이름에 "25MY" 같은 표기가 있을 때만 붙인다.

추측 규칙이 얼마나 믿을 만한지는 ①의 트림(정답을 아는 트림)에 같은 규칙을 적용해 확인하고 meta 에 남긴다.
"""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

import config

# ── 이름에서 읽어 내는 표시 (파일에만 있는 트림용) ─────────────────
HYBRID = re.compile(r"HEV|하이브리드|[Hh]ybrid")
DIESEL = re.compile(r"디젤|[Dd]iesel|TDI|CRDi|BlueHDi|\b\d{3}\s?d\b|xDrive\d{2}d|\bD\d{3}\b|\d\.\dD\b")
LPG = re.compile(r"LPI|LPG|LPe|LPDi|LPLi")
GASOLINE = re.compile(r"가솔린|GDI|TSI|TFSI|MPI|휘발유")
DISPLACEMENT = re.compile(r"(?<![\d.])([1-6]\.\d)(?![\d.]*\s?(?:km|kWh|톤|t\b))")
MODEL_YEAR = re.compile(r"(?<!\d)(\d{2})\s?MY|MY\s?(\d{2})(?!\d)")


def _num(value) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _phev_pair(value: str) -> tuple[float | None, float | None]:
    """파일의 PHEV 값 '2.3 / 8.4' → (전기 모드 km/kWh, 연료 모드 km/L). 한 값이면 (None, 값)"""
    parts = [p.strip() for p in str(value).split("/")]
    if len(parts) == 2:
        return _num(parts[0]), _num(parts[1])
    return None, _num(value)


def infer_powertrain(name: str, grade: str, range_km: float | None) -> tuple[str | None, str | None]:
    """(동력 유형, 연료). 명확한 표시가 없으면 None 을 돌려준다."""
    if grade == "FCEV" or re.search(r"FCEV|수소", name):
        return "FCEV", "수소"
    if grade == "PHEV" or re.search(r"PHEV|플러그인", name):
        return "PHEV", "전기+휘발유"
    if range_km:
        return "전기", "전기"
    if HYBRID.search(name):
        return "하이브리드", "경유" if DIESEL.search(name) else "휘발유"
    # 연료만 아는 경우 — 마일드 하이브리드(48V)인지는 이름으로 알 수 없어 동력 유형은 비워 둔다.
    if DIESEL.search(name):
        return None, "경유"
    if LPG.search(name):
        return None, "LPG"
    if GASOLINE.search(name):
        return None, "휘발유"
    return None, None


def year_from_name(name: str) -> int | None:
    m = MODEL_YEAR.search(name)
    return 2000 + int(m.group(1) or m.group(2)) if m else None


def displacement_from_name(name: str) -> float | None:
    m = DISPLACEMENT.search(name)
    return float(m.group(1)) * 1000 if m else None


# ── 한 형식으로 맞추기 ────────────────────────────────
def from_api(row: dict) -> dict:
    return {
        "name": row["MODEL_NM"].strip(),
        "maker": row["COMP_NM"].strip(),
        "car_kind": row["CAR_KIND"],
        "body_class": None,
        "car_type": row["CAR_TYPE"],
        "fuel": row["FUEL_NM"],
        "displacement_cc": _num(row["ENGINE_DISPLACEMENT"]),
        "gear": row["GEAR_TYPE"],
        "combined": _num(row["DISPLAY_EFF"]),
        "urban": _num(row["URBAN_EFF"]),
        "highway": _num(row["HIGHWAY_EFF"]),
        "ev_combined": None,
        "grade": row["GRADE"],
        "co2": _num(row["CO2_OUTPUT"]),
        "range_km": _num(row["RANGE_PER_CHARGE"]),
        "fuel_cost_year": _num(row["ESTIMATED_FUEL_COST"]),
        "year": int(row["YEAR"]) if str(row["YEAR"]).isdigit() else None,
        "source": "api",
    }


def from_file(row: dict) -> dict:
    name = row["모델명"].strip()
    ev, combined = _phev_pair(row["복합_연비"])
    _, urban = _phev_pair(row["도심_연비"])
    _, highway = _phev_pair(row["고속도로_연비"])
    range_km = _num(row["1회충전주행거리"])
    car_type, fuel = infer_powertrain(name, row["등급"], range_km)
    return {
        "name": name,
        "maker": row["제조(수입사)"].strip(),
        "car_kind": row["차종"],
        "body_class": row["유형"] or None,
        "car_type": car_type,
        "fuel": fuel,
        "displacement_cc": displacement_from_name(name) if car_type not in ("전기", "FCEV") else None,
        "gear": None,
        "combined": combined,
        "urban": urban,
        "highway": highway,
        "ev_combined": ev,
        "grade": row["등급"],
        "co2": None,
        "range_km": range_km,
        "fuel_cost_year": None,
        "year": year_from_name(name),
        "source": "file",
    }


def load_api() -> tuple[dict, list[dict]]:
    if not config.CAREFF_RAW_PATH.exists():
        sys.exit("data/raw/careff.json 이 없습니다. 먼저 python -m data_prep.collect_careff 를 실행하세요.")
    with open(config.CAREFF_RAW_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    return raw["meta"], [from_api(r) for r in raw["items"]]


def load_file() -> list[dict]:
    if not config.CAREFF_FILE_PATH.exists():
        sys.exit(f"{config.CAREFF_FILE_PATH.relative_to(config.ROOT_DIR)} 이 없습니다. 공공데이터포털에서 받아 두세요.")
    with open(config.CAREFF_FILE_PATH, encoding="utf-8-sig") as f:
        return [from_file(r) for r in csv.DictReader(f)]


def merge(api: list[dict], file: list[dict]) -> tuple[list[dict], dict]:
    key = lambda t: (t["name"], t["maker"])
    api_by, file_by = defaultdict(list), defaultdict(list)
    for t in api:
        api_by[key(t)].append(t)
    for t in file:
        file_by[key(t)].append(t)

    trims, stats = [], Counter()
    check = Counter()            # 추측 규칙 점검 — 정답(API)을 아는 트림에 같은 규칙을 적용해 본다
    for k, rows in api_by.items():
        if k not in file_by:
            trims.extend(rows)                                         # ② API에만 있는 트림
            stats["api_only"] += 1
            continue
        frows = file_by[k]                                             # ① 두 곳에 다 있는 트림
        stats["both"] += 1
        body = frows[0]["body_class"]
        ev_by_fuel_mode = {f["combined"]: f["ev_combined"] for f in frows if f["ev_combined"]}
        if not ({r["combined"] for r in rows} & {f["combined"] for f in frows}):
            stats["value_changed"] += 1                                # 재인증 등으로 값이 바뀐 트림 — API 값을 유지
        for r in rows:
            trims.append({**r, "body_class": body, "ev_combined": ev_by_fuel_mode.get(r["combined"]),
                          "source": "api+file"})

        guess_type, guess_fuel = frows[0]["car_type"], frows[0]["fuel"]
        truth = rows[0]
        if guess_fuel is None:
            check["unlabeled"] += 1
        elif guess_fuel == truth["fuel"] and (guess_type is None or guess_type == truth["car_type"]):
            check["correct"] += 1
        else:
            check["wrong"] += 1

    for k, rows in file_by.items():
        if k not in api_by:                                            # ③ 파일에만 있는 트림
            trims.extend(rows)
            stats["file_only"] += 1
            stats["file_only_labeled"] += rows[0]["fuel"] is not None

    labeled = check["correct"] + check["wrong"]
    stats["check_precision"] = round(check["correct"] / labeled, 3) if labeled else 0
    stats["check_coverage"] = round(labeled / sum(check.values()), 3) if check else 0
    return trims, dict(stats)


def main() -> None:
    api_meta, api = load_api()
    file = load_file()
    trims, stats = merge(api, file)

    meta = {
        "sources": {
            "api": {**config.SOURCES["kea_careff_api"], "registered": api_meta["registered_dates"],
                    "rows": len(api)},
            "file": {**config.SOURCES["kea_careff_file"], "data_date": config.CAREFF_FILE_DATE,
                     "rows": len(file)},
        },
        "merged_at": datetime.now().isoformat(timespec="seconds"),
        "trim_rows": len(trims),
        "stats": stats,
        "rules": "겹치는 트림은 API 값(연식·CO2 등 포함) 유지, 파일에만 있는 트림은 명확한 표시가 있을 때만 연료·동력 유형을 붙임",
    }
    config.CAREFF_MERGED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.CAREFF_MERGED_PATH, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "trims": trims}, f, ensure_ascii=False, indent=1)

    print(f"저장: {config.CAREFF_MERGED_PATH.relative_to(config.ROOT_DIR)} · 트림 행 {len(trims)}건")
    print(f"  두 곳에 다 있음 {stats['both']}종 (값이 바뀐 트림 {stats.get('value_changed', 0)}종 — API 값 유지)")
    print(f"  API에만 있음 {stats['api_only']}종 · 파일에만 있음 {stats['file_only']}종"
          f" (연료를 붙인 트림 {stats['file_only_labeled']}종)")
    print(f"  추측 규칙 점검 — 정답을 아는 트림에서 정확도 {stats['check_precision']:.1%}, "
          f"연료를 붙인 비율 {stats['check_coverage']:.1%}")


if __name__ == "__main__":
    main()
