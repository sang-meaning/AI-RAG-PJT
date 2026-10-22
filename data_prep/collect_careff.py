"""공공데이터 수집 — 자동차 표시연비 목록 전체를 받아 원본 그대로 저장한다.

준비:
    .env 에  DATA_GO_KR_KEY=발급받은_키

실행 (프로젝트 폴더에서):
    python -m data_prep.collect_careff             # 이미 받아 둔 파일이 있으면 건너뛴다
    python -m data_prep.collect_careff --force     # 다시 받는다

결과:
    data/raw/careff.json
        {"meta": {출처 · 이용 조건 · 수집 시각 · 건수}, "items": [트림 1건씩]}

원본을 따로 두는 이유 — 다음 단계에서 트림을 모델 단위로 묶는 규칙을 바꿀 때마다
API를 다시 부르지 않기 위해서다. 묶는 일은 build_items.py 가 한다.
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import requests
from dotenv import load_dotenv

import config

load_dotenv()


def fetch_page(key: str, page_no: int) -> dict:
    """한 페이지(최대 100건)를 받아 응답의 body 를 돌려준다.

    실패하면 config.REQUEST_RETRIES 번까지 간격을 늘려 가며 다시 시도한다. (NF2006)
    오류 메시지에는 키가 들어간 URL을 절대 찍지 않는다. (NF2004)
    """
    params = {
        "serviceKey": key,
        "pageNo": page_no,
        "numOfRows": config.CAREFF_PAGE_SIZE,
        "apiType": "JSON",
    }
    wait = config.REQUEST_RETRY_WAIT
    last_error = ""

    for attempt in range(1, config.REQUEST_RETRIES + 1):
        try:
            res = requests.get(config.CAREFF_URL, params=params, timeout=config.REQUEST_TIMEOUT)
            res.raise_for_status()
            try:
                data = res.json()
            except ValueError:
                # 키가 틀리거나 활용신청이 안 됐으면 JSON 대신 XML 오류문이 온다.
                raise RuntimeError(f"JSON이 아닌 응답: {res.text[:150]}") from None

            header = data["response"]["header"]
            if header["resultCode"] != "00":
                raise RuntimeError(f"API 오류 {header['resultCode']} {header['resultMsg']}")
            return data["response"]["body"]

        except requests.HTTPError as e:
            last_error = f"HTTP {e.response.status_code}"
        except requests.RequestException as e:
            last_error = type(e).__name__          # Timeout, ConnectionError … (URL은 찍지 않는다)
        except (RuntimeError, KeyError) as e:
            last_error = str(e)

        if attempt < config.REQUEST_RETRIES:
            print(f"    {page_no}페이지 실패 ({last_error}) — {wait:.0f}초 뒤 다시 시도 {attempt}/{config.REQUEST_RETRIES - 1}")
            time.sleep(wait)
            wait *= 2

    raise RuntimeError(f"{page_no}페이지를 받지 못했습니다: {last_error}")


def to_item_list(body: dict) -> list[dict]:
    """body 안의 항목을 목록으로 꺼낸다. (1건이면 dict, 0건이면 빈 문자열로 오는 경우가 있다)"""
    items = body.get("items") or {}
    item = items.get("item", []) if isinstance(items, dict) else []
    return item if isinstance(item, list) else [item]


def collect(key: str) -> tuple[list[dict], int]:
    """전체 페이지를 돌며 모든 트림을 모은다. (모은 목록, API가 알려 준 전체 건수)를 돌려준다."""
    first = fetch_page(key, 1)
    total = int(first["totalCount"])
    pages = math.ceil(total / config.CAREFF_PAGE_SIZE)
    print(f"전체 {total}건 · {pages}페이지")

    by_page = {1: to_item_list(first)}
    failed = []
    for page_no in range(2, pages + 1):
        time.sleep(config.REQUEST_INTERVAL)
        try:
            by_page[page_no] = to_item_list(fetch_page(key, page_no))
            print(f"  [{page_no:>2}/{pages}] 누적 {sum(len(v) for v in by_page.values())}건")
        except RuntimeError as e:
            print(f"  [{page_no:>2}/{pages}] {e} — 마지막에 한 번 더 시도합니다")
            failed.append(page_no)

    # 중간에 실패한 페이지는 마지막에 한 번 더 받는다. 그래도 실패하면 저장하지 않는다.
    for page_no in failed:
        time.sleep(config.REQUEST_INTERVAL)
        by_page[page_no] = to_item_list(fetch_page(key, page_no))
        print(f"  [{page_no:>2}/{pages}] 재시도 성공")

    items = [row for page_no in sorted(by_page) for row in by_page[page_no]]
    return items, total


def main() -> None:
    parser = argparse.ArgumentParser(description="자동차 표시연비 목록 전체 수집")
    parser.add_argument("--force", action="store_true", help="이미 받은 파일이 있어도 다시 받는다")
    args = parser.parse_args()

    out_path = config.CAREFF_RAW_PATH
    if out_path.exists() and not args.force:
        print(f"이미 받아 둔 파일이 있습니다: {out_path.relative_to(config.ROOT_DIR)}")
        print("다시 받으려면 --force 를 붙이세요.")
        return

    key = os.environ.get("DATA_GO_KR_KEY")
    if not key:
        sys.exit("DATA_GO_KR_KEY가 없습니다. .env를 확인하세요.")

    try:
        items, total = collect(key)
    except RuntimeError as e:
        sys.exit(f"수집 실패 — {e}\n잠시 뒤 다시 실행해 주세요. (파일은 저장하지 않았습니다)")

    if len(items) != total:
        print(f"주의: 받은 건수({len(items)})가 전체 건수({total})와 다릅니다.")

    source = config.SOURCES["kea_careff_api"]
    meta = {
        **source,
        "api_url": config.CAREFF_URL,
        "collected_at": datetime.now().isoformat(timespec="seconds"),
        "total_count": total,
        "item_count": len(items),
        # 데이터가 공단에 등록된 날짜 — 답변의 "몇 년 몇 월 기준" 안내에 쓴다.
        "registered_dates": sorted({row.get("DATA_REG_DT", "")[:10] for row in items}),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": items}, f, ensure_ascii=False, indent=1)

    makers = {row["COMP_NM"] for row in items}
    years = sorted({row["YEAR"] for row in items})
    print(f"\n저장: {out_path.relative_to(config.ROOT_DIR)}")
    print(f"  트림 {len(items)}건 · 제조사 {len(makers)}곳 · 연식 {years[0]}~{years[-1]} · 등록일 {meta['registered_dates']}")


if __name__ == "__main__":
    main()
