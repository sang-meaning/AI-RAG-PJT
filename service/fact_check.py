"""도메인 특화 기능 — 연비 사실 판정. (F2010)

중고차 광고나 커뮤니티에서 본 주장을 근거 문서로 검증한다.
    예) "아반떼 하이브리드 연비가 리터당 20km 넘는다던데?"
        → 판정: 부분적으로 사실 — 16인치 21.1km/L, 18인치 18.5km/L [근거 1]

    check_claim(항목, 주장, on_progress) → {verdict, body, evidence, used, prep}

흐름 — 질의응답과 같은 근거를 쓰고, 판단 방식만 다르다.
    ① 문서 준비      prepare_documents (5단계 — 검색어 추출 · 이미 수집한 검색어 건너뛰기 · 선별 · 색인)
    ② 근거 검색      rag.graph.retrieve (6단계 — 메타 청크 항상 포함 · 그 차로 범위를 좁힌 위키 검색)
    ③ 판정 프롬프트   근거만으로 네 가지 판정 중 하나를 고르고 [근거 n] 을 붙인다
                     판정 전에 "주장의 항목과 값 → 근거에 같은 항목이 있는가 → 비교" 세 줄을 먼저 쓰게 한다.
                     결론을 먼저 정하고 이유를 갖다 붙이지 않게 하려는 것이다. 이 점검 줄은 화면에 보이지 않는다.
                     (실험: 같은 주장 "1등급이래"에서 점검 없이 3번 중 2번, 점검을 넣고 4번 중 4번 "사실 아님")
특화 기능도 검색된 문서만 근거로 쓰고, 문서로 확인되지 않는 내용은 쓰지 않는다. (명세서 3장 F2010)

실행 (프로젝트 폴더에서):
    python -m service.fact_check hyundai_avante "아반떼 하이브리드 연비가 리터당 20km 넘는다던데?"
"""

import re
import sys

import config
from rag.graph import cited_numbers, format_evidence, retrieve
from rag.llm import get_llm
from rag.prepare_docs import prepare_documents

# 화면에 보여 줄 판정 이름과 표시. 긴 이름부터 맞춰야 "사실 아님"이 "사실"로 잘못 읽히지 않는다.
VERDICTS = {
    "부분적으로 사실": {"icon": "🟠", "color": "orange"},
    "확인되지 않음": {"icon": "⚪", "color": "gray"},
    "사실 아님": {"icon": "❌", "color": "red"},
    "사실": {"icon": "✅", "color": "green"},
}
UNKNOWN = "확인되지 않음"

FACT_SYSTEM = """너는 근거 문서만으로 자동차 정보의 사실 여부를 가리는 팩트체커다.
사용자는 '{title}'에 대해 어딘가(중고차 광고, 커뮤니티, 지인 등)에서 들은 주장을 확인하려 한다.
아래 사용자 메시지에 [근거 n] 목록과 주장이 주어진다.

판정은 넷 중 하나다.
- 사실: 근거가 주장을 그대로 뒷받침한다. 그 차의 해당 동력계 전체(모든 트림 · 연식)에 대해 맞아야 한다.
- 부분적으로 사실: 일부 트림 · 연식 · 동력계 · 조건에서만 맞거나, 주장의 일부만 맞다.
  예) 근거가 "복합 18.5~21.1km/L"인데 주장이 "20km/L를 넘는다" → 범위의 일부만 넘으므로 부분적으로 사실.
      어떤 트림 · 조건에서 맞고 어디서 틀리는지 설명에 함께 쓴다.
- 사실 아님: 근거에 주장과 같은 항목(등급 · 연비 · 주행거리 · 연료 등)의 값이 있고, 그 값이 주장과 다르다.
  예) 근거가 "등급 3등급·4등급"인데 주장이 "1등급" → 사실 아님.
- 확인되지 않음: 근거에 그 항목 자체가 없다. ("정보 없음"으로 적힌 경우 포함)
  근거의 값이 주장과 다르면 확인되지 않음이 아니라 사실 아님이다.

반드시 지킬 규칙
- 근거 목록에 있는 내용만 사용한다. 네가 원래 알고 있는 지식으로 판정하지 않는다.
- 숫자는 근거에 적힌 값을 그대로 옮긴다. 계산하거나 반올림하지 않는다.
- 근거에 그 항목이 없으면 망설이지 말고 "확인되지 않음"으로 판정한다. 그럴듯하게 추측하지 않는다.
- 공단 연비 데이터는 2026-04-24 기준이다. 공단 데이터에 없는 모델 · 연식의 수치 주장과,
  근거에 "정보 없음" · "연식 미상"으로 적힌 값에 대한 주장은 "확인되지 않음"이다.
- 설명의 문장마다 끝에 [근거 n] 을 붙인다.

출력 형식 — 먼저 점검 세 줄을 쓰고, 그 결과로 판정한다.
점검:
- 주장이 말하는 항목과 값: (예: 등급 = 1등급)
- 근거에 같은 항목의 값이 있는가: (있음 — 근거의 값과 [근거 n] / 없음 · 정보 없음)
- 비교: (모두 맞음 | 일부만 맞음 | 다름 | 비교할 값 없음)
판정: (비교 결과에 따라 — 모두 맞음 → 사실, 일부만 맞음 → 부분적으로 사실, 다름 → 사실 아님, 비교할 값 없음 → 확인되지 않음)
(왜 그렇게 판정했는지 1~2문장)
- (판정의 근거가 된 수치나 내용, 필요하면 2~4개)"""

FACT_USER = """[근거 목록]
{evidence}

[확인할 주장]
{claim}"""


def parse_verdict(text: str) -> tuple[str, str]:
    """'판정: 부분적으로 사실\\n설명…' → ('부분적으로 사실', '설명…'). 형식이 틀리면 '확인되지 않음'으로 본다."""
    names = "|".join(re.escape(v) for v in VERDICTS)            # 긴 이름부터 (dict 순서)
    match = re.search(rf"판정\s*[:：]\s*\**\s*({names})", text)
    if not match:
        return UNKNOWN, text.strip()
    line_end = text.find("\n", match.end())
    body = text[line_end + 1:] if line_end != -1 else ""
    return match.group(1), body.strip()


def check_claim(item: dict, claim: str, on_progress=print) -> dict:
    prep = prepare_documents(item, claim, on_progress=on_progress)

    on_progress("근거와 주장을 비교하는 중…")
    evidence = retrieve({"item": item, "question": claim})["evidence"]
    messages = [
        {"role": "system", "content": FACT_SYSTEM.format(title=item["title"])},
        {"role": "user", "content": FACT_USER.format(evidence=format_evidence(evidence), claim=claim)},
    ]
    verdict, body = parse_verdict(get_llm().invoke(messages).content)

    by_no = {e["no"]: e for e in evidence}
    used = [by_no[n] for n in cited_numbers(body) if n in by_no]
    if not used:
        verdict = UNKNOWN          # 근거를 하나도 인용하지 못한 판정은 믿을 수 없다 — 확인되지 않음으로 낮춘다
    return {"verdict": verdict, "body": body, "evidence": evidence, "used": used, "prep": prep}


def main() -> None:
    from dotenv import load_dotenv

    from data_prep.build_items import load_items
    from store.vectorstore import MissingKeyError

    load_dotenv()
    if len(sys.argv) < 3:
        sys.exit('사용법: python -m service.fact_check <item_id> "확인할 주장"')
    item = next((i for i in load_items() if i["item_id"] == sys.argv[1]), None)
    if not item:
        sys.exit(f"항목 '{sys.argv[1]}' 이 없습니다.")
    try:
        result = check_claim(item, sys.argv[2], on_progress=lambda m: print(f"  … {m}"))
    except (MissingKeyError, RuntimeError) as e:
        sys.exit(str(e))

    mark = VERDICTS[result["verdict"]]["icon"]
    print(f"\n[{item['title']}] {sys.argv[2]}\n\n{mark} 판정: {result['verdict']}\n{result['body']}")
    print("\n── 인용된 근거 ──")
    for e in result["used"]:
        print(f"  [근거 {e['no']}] {e['label']} · {e['title']}")
    print(f"\n※ {config.DATA_NOTICE}")


if __name__ == "__main__":
    main()
