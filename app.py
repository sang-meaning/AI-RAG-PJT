"""CarLab — 근거 기반 자동차 정보 서비스 화면 (UI 영역)

준비 (한 번):
    python -m data_prep.collect_careff      # 2024 API 수집
    python -m data_prep.merge_careff        # 2026 파일과 합치기
    python -m data_prep.build_items         # 모델 단위 항목
    python -m store.index_meta              # 메타데이터 색인

실행:
    streamlit run app.py

화면 구성
    사이드바   차 선택 · 🔎 이런 차 찾아줘(조건 탐색) · 선택한 차 정보 · 색인 건수 · 수집된 위키 문서 · 지금 대화 지우기
    본문       모드(💬 질문하기 / 🔎 사실 판정) — 두 모드는 대화를 따로 저장한다
               질문하기   질문 → 진행 상태 → 답변 → 근거 → [🔎 사실 판정하러 가기]
               사실 판정  주장 → 진행 상태 → 판정 배지 · 이유 → 근거

명세 대응
    F2009  목록에서 차를 고르고 채팅으로 묻는다. 대화 기록은 차마다, 모드마다 따로 저장한다.
    F2011  조건 기반 탐색 — "연비 좋은 하이브리드 SUV"처럼 조건으로 차를 찾고, 카드를 누르면 그 차의 질문하기로 넘어간다.
    F2010  사실 판정 — 들은 주장을 근거로 사실 / 부분적으로 사실 / 사실 아님 / 확인되지 않음 판정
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
from service.search import find_cars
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
MODE_KEY = {MODE_ASK: "ask", MODE_FACT: "fact"}
FINDER_EXAMPLES = ["연비 좋은 하이브리드 SUV", "한 번 충전에 500km 넘게 가는 국산 전기차", "1등급 세단"]


# ── 데이터 ───────────────────────────────────────────
@st.cache_data
def get_items() -> dict:
    """item_id → 항목. 국산 먼저, 브랜드 · 모델 이름 순으로 정렬해 둔다."""
    items = sorted(load_items(), key=lambda i: (i["origin"] != "국산", i["brand"], i["model"]))
    return {item["item_id"]: item for item in items}


def item_label(item_id: str) -> str:
    item = get_items()[item_id]
    return f"{item['title']}  ·  {item['origin']} {item['body_type']}"


def chat_of(item_id: str, mode: str) -> list[dict]:
    """차마다 · 모드마다 따로 저장하는 대화 기록.
    st.session_state.chats = {item_id: {"ask": [...], "fact": [...]}}
    한 칸 = {"role", "content", ...} — 답변이면 "used"(인용된 근거), 판정이면 "verdict" · "body" 가 더 있다."""
    per_item = st.session_state.chats.setdefault(item_id, {"ask": [], "fact": []})
    return per_item[MODE_KEY[mode]]


# ── 모드 이동 ─────────────────────────────────────────
def go_fact_check(item_id: str, question: str) -> None:
    """[🔎 사실 판정하러 가기] 버튼의 콜백. 사실 판정 화면으로 넘기고, 그 질문을 판정할 주장으로 넘겨준다.

    위젯(모드 라디오)의 값은 위젯을 그린 뒤에는 바꿀 수 없다. 콜백은 다음 실행 전에 돌기 때문에 여기서 바꾼다.
    이미 판정한 문장이면 다시 판정하지 않고 화면만 넘긴다. (같은 LLM 호출을 반복하지 않기 위해)
    """
    st.session_state.mode = MODE_FACT
    judged = {m["content"] for m in chat_of(item_id, MODE_FACT) if m["role"] == "user"}
    if question not in judged:
        st.session_state.pending_fact = (item_id, question)


def pick_car(item_id: str) -> None:
    """조건 탐색 카드의 [이 차에 대해 묻기] 콜백. 차 선택 상자와 모드를 바꾼다. (위젯 값은 콜백에서만 바꿀 수 있다)"""
    st.session_state.selected_item = item_id
    st.session_state.mode = MODE_ASK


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


def show_fact_button(item_id: str, question: str, index: int) -> None:
    """질문하기 답변 아래의 버튼. 키는 대화 안의 위치로 만든다 — 같은 질문을 두 번 해도 버튼이 겹치지 않는다."""
    st.button(
        "🔎 사실 판정하러 가기",
        key=f"to_fact_{item_id}_{index}",
        on_click=go_fact_check,
        args=(item_id, question),
        help="이 질문을 주장으로 보고, 근거 문서로 사실 여부를 판정합니다.",
    )


def show_message(item_id: str, message: dict, index: int) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            prefix = "**사실 판정 요청** · " if message.get("mode") == "fact" else ""
            st.markdown(prefix + md(message["content"]))
            if message.get("from_ask"):
                st.caption("💬 질문하기에서 가져온 문장입니다.")
            return

        if message.get("verdict"):
            show_verdict(message["verdict"])
            st.markdown(md(message["body"]))
            show_evidence(message.get("used", []))
        else:
            st.markdown(md(message["content"]))
            show_evidence(message.get("used", []))
            show_fact_button(item_id, message["question"], index)


def show_sidebar(selected: str | None, mode: str) -> None:
    st.caption(f"차량 메타데이터 색인: {count(config.META_COLLECTION)}건")
    if not selected:
        return
    item = get_items()[selected]
    meta = item["meta"]
    st.markdown(f"**{item['title']}** · {item['origin']} {item['body_type']}")
    years = f"수록 연식 {meta['year_min']}~{meta['year_max']}" if meta["year_min"] else "연식 정보 없음"
    new = f" (2026 데이터 추가 {meta['new_trims_2026']}개)" if meta.get("new_trims_2026") else ""
    st.caption(f"{years} · 트림 {meta['trim_count']}개{new}")
    st.caption(f"동력계: {meta['powertrains']}")

    titles = sorted(indexed_titles(selected))
    st.caption(f"수집된 위키 문서 {len(titles)}건")
    if titles:
        st.caption(" · ".join(titles))

    # 지금 보고 있는 모드의 대화만 지운다.
    # st.rerun() 으로 다시 그리면 모드 라디오를 그리기 전에 실행이 끊겨 모드 값이 사라진다. 콜백으로 지운다.
    st.button(f"{mode} 대화 지우기", width="stretch",
              on_click=lambda: chat_of(selected, mode).clear())


def show_finder() -> None:
    """사이드바의 조건 탐색 (F2011). 결과는 session_state.finder 에 두어 다른 버튼을 눌러도 남아 있게 한다."""
    found = st.session_state.get("finder")
    with st.expander("🔎 이런 차 찾아줘", expanded=bool(found)):
        # 폼으로 감싸면 Enter 로도 찾고, 글자를 칠 때마다 화면이 다시 그려지지 않는다.
        with st.form("finder_form", border=False):
            query = st.text_input("찾는 조건", placeholder=FINDER_EXAMPLES[0],
                                  help="예) " + " / ".join(FINDER_EXAMPLES))
            submitted = st.form_submit_button("찾기", width="stretch")
        if submitted and query.strip():
            status = st.status("차를 찾는 중…", expanded=True)
            try:
                found = find_cars(query.strip(), on_progress=status.write) | {"query": query.strip()}
            except Exception:
                status.update(label="중단됨", state="error")
                st.error("탐색 결과를 받지 못했습니다. 키와 네트워크를 확인한 뒤 다시 시도해 주세요.")
                return
            status.update(label=f"조건에 맞는 차 {found['candidates']}대 중 {len(found['results'])}대 추천",
                          state="complete", expanded=False)
            st.session_state.finder = found
        if not found:
            return

        st.caption(f"“{found['query']}” → 적용한 조건: {found['condition_text']}")
        if not found["results"]:
            st.info("조건에 맞는 차를 찾지 못했습니다. 조건을 줄여 다시 찾아보세요.")
        for r in found["results"]:
            with st.container(border=True):
                st.markdown(f"**{r['title']}** · {r['label']}")
                if r["stat"]:
                    st.caption(r["stat"] + " (공단 연비 데이터)")
                st.markdown(md(r["reason"]))
                st.button("이 차에 대해 묻기", key=f"pick_{r['item_id']}", width="stretch",
                          on_click=pick_car, args=(r["item_id"],))


# ── 질문 처리 ─────────────────────────────────────────
def status_label(item: dict, result: dict) -> str:
    prep = result["prep"]
    if prep["skipped"]:
        return f"이미 수집된 위키 문서 {len(indexed_titles(item['item_id']))}건 사용"
    return f"위키 문서 {len(prep['indexed'])}건 새로 수집 · 근거 {len(result['evidence'])}건 검색"


def ask(item: dict, text: str, mode: str, from_ask: bool = False) -> None:
    """질문하기(F2009) 또는 사실 판정(F2010). 두 모드는 같은 근거 검색을 쓰고, 대화는 따로 저장한다."""
    fact = mode == MODE_FACT
    chat = chat_of(item["item_id"], mode)
    history = [{"role": m["role"], "content": m["content"]} for m in chat]   # 지금 질문을 넣기 전까지의 대화
    question = {"role": "user", "content": text, "mode": MODE_KEY[mode], "from_ask": from_ask}
    show_message(item["item_id"], question, len(chat))
    # 질문은 답을 다 받은 뒤 답과 함께 저장한다. 도중에 모드를 바꾸거나 새로 입력하면 Streamlit 이 실행을 끊는데,
    # 질문을 먼저 저장해 두면 답 없는 질문만 기록에 남는다. 끊기면 그 질문은 취소된 것으로 본다.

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
            show_evidence(used)
            message = {"role": "assistant", "verdict": result["verdict"], "body": result["body"],
                       "content": f"판정: {result['verdict']}\n{result['body']}", "used": used}
        else:
            st.markdown(md(result["answer"]))
            show_evidence(used)
            show_fact_button(item["item_id"], text, len(chat) + 1)      # 저장되면 답변이 놓일 자리
            message = {"role": "assistant", "content": result["answer"], "used": used, "question": text}

    chat.extend([question, message])


# ── 화면 ─────────────────────────────────────────────
if "chats" not in st.session_state:
    st.session_state.chats = {}
# 모드 라디오가 그려지지 않는 실행(차를 아직 안 골랐을 때 등)이 있어도 고른 모드가 사라지지 않게 값을 다시 넣어 둔다.
st.session_state.mode = st.session_state.get("mode", MODE_ASK)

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
    if ready and count(config.META_COLLECTION):
        show_finder()
    if ready:
        show_sidebar(selected, st.session_state.mode)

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
    st.info("왼쪽에서 질문할 차를 고르세요. 어떤 차가 맞을지 모르겠다면 **🔎 이런 차 찾아줘**에 조건을 적어 보세요.")
    st.markdown("**이런 질문을 할 수 있어요**\n" + "\n".join(f"- {q}" for q in EXAMPLES))
    st.caption(f"※ {config.DATA_NOTICE}")
    st.stop()

item = get_items()[selected]
st.subheader(item["title"])
mode = st.radio("모드", [MODE_ASK, MODE_FACT], horizontal=True, key="mode", label_visibility="collapsed")
if mode == MODE_FACT:
    st.caption("광고 · 커뮤니티에서 들은 주장을 근거 문서로 확인합니다. 예) " + " / ".join(FACT_EXAMPLES))

for index, message in enumerate(chat_of(selected, mode)):
    show_message(selected, message, index)

# 질문하기에서 [🔎 사실 판정하러 가기]를 누르고 넘어왔다면, 그 질문을 입력한 것으로 보고 바로 판정한다.
pending = st.session_state.pop("pending_fact", None)
if mode == MODE_FACT and pending and pending[0] == selected:
    ask(item, pending[1], MODE_FACT, from_ask=True)

placeholder = (f"{item['title']}에 대해 확인하고 싶은 주장을 입력하세요" if mode == MODE_FACT
               else f"{item['title']}에 대해 궁금한 점을 물어보세요")
text = st.chat_input(placeholder)
if text:
    ask(item, text, mode)

st.caption(f"※ {config.DATA_NOTICE}")
