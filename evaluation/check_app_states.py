"""비정상 상황 화면 확인 — 키 누락 · 색인 없음 · 인용 없음에서 안내가 나오는지 Streamlit 화면을 직접 실행해 확인한다. (F2008 · F2012 · NF2004)

    python -m evaluation.check_app_states

Streamlit 의 AppTest 로 app.py 를 브라우저 없이 실행하고, 화면에 그려진 안내 문구와 예외(트레이스백) 여부를 출력한다.
LLM · 임베딩을 부르지 않는다. (.env 와 색인을 건드리지 않고, 이 실행 안에서만 상황을 만든다)

    ① GMS_KEY 없음       .env 를 읽지 않게 하고 키를 지운 상태 → st.error 안내, 트레이스백 없음
    ② 메타데이터 색인 0건  색인 건수를 0 으로 돌려주게 한 상태 → st.warning 안내
    ③ 인용 없는 답변       답변에 [근거 n] 이 하나도 없게 한 상태 → st.info 안내
"""

import os
import sys

import dotenv
from streamlit.testing.v1 import AppTest

import config
import rag.graph
import store.index_docs
import store.vectorstore

APP = str(config.ROOT_DIR / "app.py")
EXPECT = {
    "key": "GMS_KEY가 없습니다",
    "index": "색인이 비어 있습니다",
    "no_cite": "답변에 인용된 근거가 없습니다",
}


def report(title: str, at: AppTest, expect: str) -> bool:
    shown = [(kind, el.value) for kind in ("error", "warning", "info") for el in getattr(at, kind)]
    ok = any(expect in value for _, value in shown) and not at.exception
    print(f"\n[{'통과' if ok else '실패'}] {title}")
    for kind, value in shown:
        print(f"  st.{kind}: {value}")
    print(f"  예외(트레이스백): {'있음' if at.exception else '없음'}")
    return ok


def main() -> None:
    real_count = store.vectorstore.count
    dotenv.load_dotenv = lambda *a, **k: False           # ① 에서 .env 를 읽지 않게 한다 (파일은 그대로)
    results = []

    # ① 키 누락
    saved_key = os.environ.pop("GMS_KEY", None)
    at = AppTest.from_file(APP, default_timeout=60).run()
    results.append(report("GMS_KEY 없음", at, EXPECT["key"]))

    # ② 색인 없음
    os.environ["GMS_KEY"] = saved_key or "test"
    store.vectorstore.count = lambda name: 0
    at = AppTest.from_file(APP, default_timeout=60).run()
    results.append(report("메타데이터 색인 0건", at, EXPECT["index"]))

    # ③ 인용 없는 답변 — 답변 생성만 바꿔 끼운다 (LLM 호출 없음)
    store.vectorstore.count = lambda name: 209
    store.index_docs.indexed_titles = lambda item_id: set()
    rag.graph.answer_question = lambda item, q, history=None, on_progress=print: {
        "answer": "천만에요. 더 궁금한 점이 있으면 물어보세요.", "evidence": [], "used": [],
        "prep": {"skipped": True, "indexed": [], "queries": []}}
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["selected_item"] = "hyundai_avante"
    at.run()
    at.chat_input[0].set_value("고마워!").run()
    results.append(report("답변에 인용된 근거 없음 (\"고마워!\")", at, EXPECT["no_cite"]))

    store.vectorstore.count = real_count
    print(f"\n{sum(results)}/{len(results)} 통과")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
