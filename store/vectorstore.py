"""Vector Store 영역 — 임베딩 모델과 컬렉션 두 개를 만들어 돌려준다. (F2002 · F2005)

    get_embeddings()          GMS 임베딩 클라이언트 (키가 없으면 MissingKeyError)
    get_store(이름)            Chroma 컬렉션. config.META_COLLECTION / config.DOCS_COLLECTION
    count(이름)                컬렉션에 들어 있는 청크 수 — 화면 왼쪽 "색인 n건" 표시에 쓴다 (F2002 · F2012)

컬렉션을 둘로 나누는 이유 (명세서 2.3)
    car_meta   항목 1건 = 청크 1개. 선택한 차의 청크는 검색 없이 ID로 바로 꺼낸다. (F2006)
    car_docs   위키 등 외부 문서를 잘게 나눈 청크. item_id 로 범위를 좁혀 의미 검색한다.

같은 객체를 매번 새로 만들지 않도록 lru_cache 로 한 번만 만든다.
(Streamlit 의 @st.cache_resource 와 같은 역할 — 전화기를 한 번 개통해 계속 쓰기)
"""

import os
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

import config


class MissingKeyError(RuntimeError):
    """GMS_KEY 가 없을 때. 화면에서는 이 오류를 잡아 안내 문구만 보여 준다. (F2012 · NF2004)"""


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    key = os.environ.get("GMS_KEY")
    if not key:
        raise MissingKeyError("GMS_KEY가 없습니다. .env를 확인하세요.")
    return OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        api_key=key,
        base_url=config.GMS_BASE_URL,
        # 기본값(True)은 글자를 토큰 번호로 바꿔 보내고, 그러려고 토크나이저 파일을 내려받는다.
        # 우리 텍스트는 짧으니 문자열 그대로 보낸다.
        check_embedding_ctx_length=False,
    )


@lru_cache(maxsize=4)
def get_store(name: str) -> Chroma:
    """이름에 해당하는 컬렉션을 연다. 없으면 만든다. 내용은 data/chroma 에 저장된다."""
    return Chroma(
        collection_name=name,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DIR),
    )


def count(name: str) -> int:
    """컬렉션의 청크 수. 키가 없거나 아직 색인 전이면 0 을 돌려준다."""
    try:
        return get_store(name)._collection.count()
    except MissingKeyError:
        return 0
