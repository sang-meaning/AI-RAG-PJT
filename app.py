"""CarLab — 근거 기반 자동차 정보 서비스 화면 (UI 영역)

준비 (한 번):
    python -m data_prep.collect_careff
    python -m data_prep.build_items
    python -m store.index_meta

실행:
    streamlit run app.py

화면 구성
    사이드바   차 선택 · 선택한 차 정보 · 색인 건수 · 수집된 위키 문서 · 이 차의 대화 지우기
    본문       모드(질문하기 / 사실 판정) · 채팅 — 질문 → 진행 상태 → 답변(또는 판정) → 답변에 사용한 근거

명세 대응
    F2009  목록에서 차를 고르고 채팅으로 묻는다. 대화 기록은 차마다 따로 저장한다.
    F2010  사실 판정 모드 — 들은 주장을 근거로 사실 / 부분적으로 사실 / 사실 아님 / 확인되지 않음 판정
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
from service.fact_check import VERDICTS, check_claim
from store.index_docs import indexed_titles
from store.vectorstore import MissingKeyError, count

load_dotenv()

st.set_page_config(page_title="CarLab", page_icon="🚗", layout="wide")

EXAMPLES = [
    "하이브리드 복합연비는 얼마야?",
    "몇 세대까지 나왔고, 세대마다 무엇이 바뀌었어?",
    "17인치 타이어를 고르면 연비가 얼마나 낮아져?",
]
FACT_EXAMPLES = [
    "하이브리드 연비가 리터당 20km 넘는다던데?",
    "디젤 모델은 1등급이라던데 맞아?",
    "2026년형부터 연비가 훨씬 좋아졌대",
]
MODE_ASK, MODE_FACT = "💬 질문하기", "🔎 사실 판정"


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
def md(text: str) -> str:
    """'2020~2023년식 … 18.5~21.1km/L' 처럼 물결표가 두 번 나오면 마크다운이 그 사이를 취소선으로 그린다.
    화면에 그리기 전에 물결표를 일반 문자로 바꾼다. (저장한 원문은 그대로 둔다)"""
    return text.replace("~", "\\~")


def show_evidence(used: list[dict]) -> None:
    """답변에 실제로 인용된 근거만 보여 준다. 번호는 답변 본문의 [근거 n] 과 같다. (F2008)"""
    if not used:
        st.info("답변에 인용된 근거가 없습니다. 제공된 문서에서 확인되지 않은 내용일 수 있습니다.")
        return
    with st.expander(f"답변에 사용한 근거 {len(used)}건"):
        for e in sorted(used, key=lambda e: e["no"]):
            st.markdown(f"**[근거 {e['no']}]** {e['title']} · {e['label']} · [원문]({e['url']})")


def show_verdict(verdict: str) -> None:
    style = VERDICTS[verdict]
    st.markdown(f":{style['color']}-background[**{style['icon']} 판정: {verdict}**]")


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("mode") == "fact" and message["role"] == "user":
            st.markdown(f"**사실 판정 요청** · {md(message['content'])}")
            return
        if message.get("verdict"):
            show_verdict(message["verdict"])
            st.markdown(md(message["body"]))
        else:
            st.markdown(md(message["content"]))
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
def status_label(item: dict, result: dict) -> str:
    prep = result["prep"]
    if prep["skipped"]:
        return f"이미 수집된 위키 문서 {len(indexed_titles(item['item_id']))}건 사용"
    return f"위키 문서 {len(prep['indexed'])}건 새로 수집 · 근거 {len(result['evidence'])}건 검색"


def ask(item: dict, text: str, mode: str) -> None:
    """질문하기(F2009) 또는 사실 판정(F2010). 두 모드 모두 같은 근거 검색을 쓰고, 근거와 함께 보여 준다."""
    fact = mode == MODE_FACT
    chat = chat_of(item["item_id"])
    history = [{"role": m["role"], "content": m["content"]} for m in chat]   # 지금 질문을 넣기 전까지의 대화
    chat.append({"role": "user", "content": text, "mode": "fact" if fact else "ask"})
    show_message(chat[-1])

    with st.chat_message("assistant"):
        # 첫 질문은 문서 수집 · 색인 때문에 1~2분 걸릴 수 있다. 진행 표시는 필수다. (F2012)
        status = st.status("검색어를 고르는 중…", expanded=True)
        try:
            if fact:
                result = check_claim(item, text, on_progress=status.write)
            else:
                result = answer_question(item, text, history=history, on_progress=status.write)
        except MissingKeyError:
            status.update(label="중단됨", state="error")
            st.error("GMS_KEY가 없습니다. .env를 확인하세요.")
            return
        except Exception:
            # 오류 상세(트레이스백)는 화면에 보이지 않는다. 안내 문구만 보인다. (NF2004)
            status.update(label="중단됨", state="error")
            st.error("답변을 받지 못했습니다. 키와 네트워크를 확인한 뒤 다시 시도해 주세요.")
            return
        status.update(label=status_label(item, result), state="complete", expanded=False)

        used = [{k: e[k] for k in ("no", "title", "label", "url")} for e in result["used"]]
        if fact:
            show_verdict(result["verdict"])
            st.markdown(md(result["body"]))
            message = {"role": "assistant", "verdict": result["verdict"], "body": result["body"],
                       "content": f"판정: {result['verdict']}\n{result['body']}", "used": used}
        else:
            st.markdown(md(result["answer"]))
            message = {"role": "assistant", "content": result["answer"], "used": used}
        show_evidence(used)

    chat.append(message)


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
mode = st.radio("모드", [MODE_ASK, MODE_FACT], horizontal=True, key="mode", label_visibility="collapsed")
if mode == MODE_FACT:
    st.caption("광고 · 커뮤니티에서 들은 주장을 근거 문서로 확인합니다. 예) " + " / ".join(FACT_EXAMPLES))

chat = chat_of(selected)
for message in chat:
    show_message(message)

# 모드는 '다음에 입력할 문장'을 어떻게 처리할지만 정한다. 이미 한 질문은 다시 처리하지 않는다.
# 질문하기로 물은 직후 사실 판정으로 바꿨다면, 다시 입력하지 않아도 되도록 그 질문을 판정하는 버튼을 준다.
last_ask = chat[-2]["content"] if len(chat) >= 2 and chat[-2].get("mode") == "ask" else None
rejudge = None
if mode == MODE_FACT and last_ask:
    short = last_ask if len(last_ask) <= 30 else last_ask[:30] + "…"
    if st.button(f"↪ 직전 질문 '{short}' 을(를) 사실 판정하기"):
        rejudge = last_ask

placeholder = (f"{item['title']}에 대해 확인하고 싶은 주장을 입력하세요" if mode == MODE_FACT
               else f"{item['title']}에 대해 궁금한 점을 물어보세요")
text = st.chat_input(placeholder) or rejudge
if text:
    ask(item, text, mode)
    if rejudge:
        st.rerun()          # 판정을 마친 질문의 버튼이 남아 있지 않도록 화면을 다시 그린다

st.caption(f"※ {config.DATA_NOTICE}")
