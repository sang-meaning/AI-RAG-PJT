"""LLM 호출 — 클라이언트 만들기, 한 번 묻기, JSON 배열 응답 꺼내기.

    get_llm()                  GMS 채팅 모델 클라이언트 (키가 없으면 MissingKeyError)
    ask(system, user)          system + user 메시지로 한 번 묻고 답 문자열을 돌려준다
    parse_json_array(text)     LLM 답에서 JSON 배열을 꺼낸다. 앞뒤 설명이나 ```json 블록이 붙어도 읽는다

프롬프트 1 · 2는 "JSON 배열만 출력해"라고 시키지만, LLM은 가끔 설명을 덧붙이거나 코드 블록으로 감싼다.
그래서 첫 번째 [ ... ] 를 찾아 읽고, 그래도 안 되면 빈 목록을 돌려준다. (파싱 가능한 형식 — F2003)
"""

import json
import os
import re
from functools import lru_cache

from langchain_openai import ChatOpenAI

import config
from store.vectorstore import MissingKeyError


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    key = os.environ.get("GMS_KEY")
    if not key:
        raise MissingKeyError("GMS_KEY가 없습니다. .env를 확인하세요.")
    return ChatOpenAI(model=config.CHAT_MODEL, api_key=key, base_url=config.GMS_BASE_URL)


def ask(system: str, user: str) -> str:
    """배역 설명서(system)와 요청(user)을 함께 보내 답을 받는다."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return get_llm().invoke(messages).content


def parse_json_object(text: str) -> dict:
    """LLM 답에서 첫 번째 JSON 객체 { ... } 를 꺼낸다. 못 읽으면 빈 dict."""
    start = (text or "").find("{")
    end = (text or "").rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def parse_json_list(text: str) -> list:
    """LLM 답에서 첫 번째 JSON 배열을 꺼낸다. 원소가 객체여도 그대로 돌려준다. 못 읽으면 빈 목록."""
    start = (text or "").find("[")
    end = (text or "").rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    return value if isinstance(value, list) else []


def parse_json_array(text: str) -> list[str]:
    """'["현대 아반떼", "하이브리드 자동차"]' → ['현대 아반떼', '하이브리드 자동차']"""
    match = re.search(r"\[.*?\]", text or "", flags=re.DOTALL)
    if not match:
        return []
    try:
        values = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [str(v).strip() for v in values if isinstance(v, (str, int, float)) and str(v).strip()]
