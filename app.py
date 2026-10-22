"""CarLab — 근거 기반 자동차 정보 서비스 화면 (UI 영역)

준비 (한 번):
    python -m data_prep.collect_careff
    python -m data_prep.build_items
    python -m store.index_meta

실행:
    streamlit run app.py

화면 구성
    사이드바   차 선택 · 선택한 차 정보 · 색인 건수 · 수집된 위키 문서 · 이 차의 대화 지우기
    본문       채팅 — 질문 → 진행 상태 → 답변 → 답변에 사용한 근거

명세 대응
    F2009  목록에서 차를 고르고 채팅으로 묻는다. 대화 기록은 차마다 따로 저장한다.
    F2008  답변에 실제로 인용된 근거만 제목 · 출처 종류 · 원문 링크와 함께 보여 준다. 인용이 없으면 알린다.
    F2012  문서 수집 · 답변 생성 중 진행 상태를 보여 주고, 키 누락 · 색인 없음 · 오류를 안내한다.
    NF2004 화면에는 안내 문구만 보인다. 키 · 프롬프트 전문 · 트레이스백은 보이지 않는다.
"""

import os

import streamlit as st
from dotenv import load_dotenv

import config
from data_prep.build_items import load_items
from rag.graph import answer_question
from store.index_docs import indexed_titles
from store.vectorstore import MissingKeyError, count

load_dotenv()

st.set_page_config(page_title="CarLab", page_icon="🚗", layout="wide")

EXAMPLES = [
    "하이브리드 복합연비는 얼마야?",
    "몇 세대까지 나왔고, 세대마다 무엇이 바뀌었어?",
    "17인치 타이어를 고르면 연비가 얼마나 낮아져?",
]


# ── 데이터 ───────────────────────────────────────────
@st.cache_data
def get_items() -> dict:
    """item_id → 항목. 국산 먼저, 브랜드 · 모델 이름 순으로 정렬해 둔다."""
    items = sorted(load_items(), key=lambda i: (i["origin"] != "국산", i["brand"], i["model"]))
    return {item["item_id"]: item for item in items}


def item_label(item_id: str) -> str:
    item = get_items()[item_id]
    return f"{item['title']}  ·  {item['origin']} {item['body_type']}"


def chat_of(item_id: str) -> list[dict]:
    """차마다 따로 저장하는 대화 기록. 한 칸 = {"role", "content", "used"(답변일 때 인용된 근거)}"""
    return st.session_state.chats.setdefault(item_id, [])


# ── 그리기 ───────────────────────────────────────────
def show_evidence(used: list[dict]) -> None:
    """답변에 실제로 인용된 근거만 보여 준다. 번호는 답변 본문의 [근거 n] 과 같다. (F2008)"""
    if not used:
        st.info("답변에 인용된 근거가 없습니다. 제공된 문서에서 확인되지 않은 내용일 수 있습니다.")
        return
    with st.expander(f"답변에 사용한 근거 {len(used)}건"):
        for e in sorted(used, key=lambda e: e["no"]):
            st.markdown(f"**[근거 {e['no']}]** {e['title']} · {e['label']} · [원문]({e['url']})")


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_evidence(message.get("used", []))


def show_sidebar(selected: str | None) -> None:
    st.caption(f"차량 메타데이터 색인: {count(config.META_COLLECTION)}건")
    if not selected:
        return
    item = get_items()[selected]
    meta = item["meta"]
    st.markdown(f"**{item['title']}** · {item['origin']} {item['body_type']}")
    st.caption(f"수록 연식 {meta['year_min']}~{meta['year_max']} · 트림 {meta['trim_count']}개")
    st.caption(f"동력계: {meta['powertrains']}")

    titles = sorted(indexed_titles(selected))
    st.caption(f"수집된 위키 문서 {len(titles)}건")
    if titles:
        st.caption(" · ".join(titles))

    if st.button("이 차의 대화 지우기", width="stretch"):
        st.session_state.chats[selected] = []
        st.rerun()


# ── 질문 처리 ─────────────────────────────────────────
def ask(item: dict, question: str) -> None:
    chat = chat_of(item["item_id"])
    history = [{"role": m["role"], "content": m["content"]} for m in chat]   # 지금 질문을 넣기 전까지의 대화
    chat.append({"role": "user", "content": question})
    show_message(chat[-1])

    with st.chat_message("assistant"):
        # 첫 질문은 문서 수집 · 색인 때문에 1~2분 걸릴 수 있다. 진행 표시는 필수다. (F2012)
        status = st.status("검색어를 고르는 중…", expanded=True)
        try:
            result = answer_question(item, question, history=history, on_progress=status.write)
        except MissingKeyError:
            status.update(label="중단됨", state="error")
            st.error("GMS_KEY가 없습니다. .env를 확인하세요.")
            return
        except Exception:
            # 오류 상세(트레이스백)는 화면에 보이지 않는다. 안내 문구만 보인다. (NF2004)
            status.update(label="중단됨", state="error")
            st.error("답변을 받지 못했습니다. 키와 네트워크를 확인한 뒤 다시 시도해 주세요.")
            return

        prep = result["prep"]
        if prep["skipped"]:
            label = f"이미 수집된 위키 문서 {len(indexed_titles(item['item_id']))}건 사용"
        else:
            label = f"위키 문서 {len(prep['indexed'])}건 새로 수집 · 근거 {len(result['evidence'])}건 검색"
        status.update(label=label, state="complete", expanded=False)

        st.markdown(result["answer"])
        used = [{k: e[k] for k in ("no", "title", "label", "url")} for e in result["used"]]
        show_evidence(used)

    chat.append({"role": "assistant", "content": result["answer"], "used": used})


# ── 화면 ─────────────────────────────────────────────
if "chats" not in st.session_state:
    st.session_state.chats = {}

with st.sidebar:
    st.header("🚗 차량 선택")
    # key 로 선택값을 기억한다. index 를 매번 계산하면 고른 값이 한 번 무시되는 함정이 생긴다. (수업 도전 과제)
    selected = st.selectbox(
        "질문할 차",
        options=list(get_items()),
        format_func=item_label,
        index=None,
        placeholder="차 이름을 입력하세요 (예: 아반떼)",
        key="selected_item",
    )
    ready = bool(os.environ.get("GMS_KEY"))
    if ready:
        show_sidebar(selected)

st.title("🚗 CarLab")
st.caption("공인 표시연비 데이터와 한국어 위키백과를 근거로 답하는 자동차 정보 서비스")

# 비정상 상황 안내 (F2012)
if not ready:
    st.error("GMS_KEY가 없습니다. `.env`에 키를 넣고 다시 실행하세요.")
    st.stop()
if count(config.META_COLLECTION) == 0:
    st.warning("차량 메타데이터 색인이 비어 있습니다. 터미널에서 `python -m store.index_meta` 를 먼저 실행하세요.")
    st.stop()
if not selected:
    st.info("왼쪽에서 질문할 차를 고르세요.")
    st.markdown("**이런 질문을 할 수 있어요**\n" + "\n".join(f"- {q}" for q in EXAMPLES))
    st.caption(f"※ {config.DATA_NOTICE}")
    st.stop()

item = get_items()[selected]
st.subheader(item["title"])
for message in chat_of(selected):
    show_message(message)

question = st.chat_input(f"{item['title']}에 대해 궁금한 점을 물어보세요")
if question:
    ask(item, question)

st.caption(f"※ {config.DATA_NOTICE}")
