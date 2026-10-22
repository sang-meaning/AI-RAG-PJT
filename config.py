"""프로젝트 설정 — 바꿔 가며 비교할 값은 모두 여기에 둔다.

키는 여기에 쓰지 않는다. 키는 .env 에서 읽는다. (NF2003)
    GMS_KEY · WIKI_CONTACT · DATA_GO_KR_KEY

청크 크기 · 중복 길이 · Top-k 처럼 근거 품질에 영향을 주는 값은
코드가 아니라 이 파일에서 바꾼다. (F2005 · F2006 · 명세서 2.5 검색 설정 설계)
"""

from pathlib import Path

# ── 경로 ─────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"          # 외부 API 원본 응답 (가공 전 그대로)
ITEMS_DIR = DATA_DIR / "items"      # 항목 메타데이터 (모델 단위로 묶은 결과)
CHROMA_DIR = DATA_DIR / "chroma"    # Vector DB (다시 만들 수 있으므로 형상관리 제외)
CACHE_DIR = DATA_DIR / "cache"      # 위키 수집 캐시 (NF2002, 형상관리 제외)
WIKI_SEARCH_CACHE = CACHE_DIR / "wiki_search.json"   # 검색어 → 후보 목록
WIKI_PAGE_CACHE_DIR = CACHE_DIR / "wiki_pages"       # 문서 본문 (문서 하나당 파일 하나)

# ── LLM · 임베딩 (SSAFY GMS — OpenAI와 같은 모양의 API) ──
GMS_BASE_URL = "https://gms.ssafy.io/gmsapi/api.openai.com/v1/"
CHAT_MODEL = "gpt-5.4-nano"                    # 수업 실습과 같은 모델
EMBEDDING_MODEL = "text-embedding-3-small"

# ── Vector DB 컬렉션 (F2002 · F2005) ───────────────────
META_COLLECTION = "car_meta"        # 항목 메타데이터 — 항목 1건 = 청크 1개, 청크 ID = 항목 ID
DOCS_COLLECTION = "car_docs"        # 외부 문서(위키 등) 청크 — 청크 ID = "항목ID:문서ID:순번"

# ── 문서 준비 (RAG 2 — 프롬프트 1 · 2) ───────────────────
MAX_QUERIES = 3                     # 프롬프트 1이 뽑는 검색어 최대 수
MAX_SELECTED_DOCS = 3               # 프롬프트 2가 고르는 문서 최대 수 (선택한 차 자체 문서는 따로 항상 포함)
WIKI_MAX_TEXT_LEN = 30000           # 고른 문서 하나에서 색인할 최대 글자 수 (아주 긴 문서의 임베딩 비용 제한)
COLLECTED_REGISTRY = DATA_DIR / "cache" / "collected.json"   # 항목별로 이미 수집한 검색어 (NF2002)

# ── 청킹 · 검색 (명세서 2.5 — 바꿔 가며 근거가 어떻게 달라지는지 비교한다) ──
CHUNK_SIZE = 1000                   # 청크 크기(글자)
CHUNK_OVERLAP = 200                 # 청크끼리 겹치는 길이(글자) — 문장이 경계에서 잘려도 앞뒤 맥락이 남는다
TOP_K = 5                           # 외부 문서에서 가져올 근거 수 (메타 청크 1개는 별도로 항상 들어간다 — F2006)
SEARCH_TYPE = "similarity"          # "similarity"(유사도) 또는 "mmr"(다양성 고려 — 심화 F2014)
MMR_FETCH_K = 20                    # MMR: 후보를 넉넉히 가져올 수
MMR_LAMBDA = 0.5                    # MMR: 1에 가까울수록 유사도, 0에 가까울수록 다양성을 중시
QUERY_WITH_TITLE = True             # 위키 청크를 검색할 때 질문 앞에 차 이름을 붙인다 ("배터리 용량은?" → "현대 아이오닉 9 배터리 용량은?")
# 설정 실험 결과 (evaluation/results/tune_retrieval.md, 위키 질문 12개):
#   차 이름 붙이기  적중 10/12 → 12/12, 자기 문서 비율 73% → 88% — 채택
#   Top-k 3 은 적중 하락, 8 은 적중 그대로 · 근거만 51% 증가 → 5 / MMR 은 모든 조합에서 같거나 낮음 → 유사도
#   청크 1500 은 적중 같고 근거 39% 증가 → 1000 / 중복 0~300 은 적중 차이 거의 없음 → 200 (문장 경계 안전장치)

# ── 조건 기반 항목 탐색 (F2011) ─────────────────────────
SEARCH_CANDIDATES = 10              # 메타 필터 · 정렬 뒤 LLM에게 보여 줄 후보 수
SEARCH_MAX_RESULTS = 5              # 화면에 보여 줄 최대 카드 수

# ── 답변 생성 (프롬프트 3) ───────────────────────────────
MAX_HISTORY_MESSAGES = 6            # 함께 보낼 이전 대화 수 (user · assistant 각각 1개로 센다)
# 화면 · 답변 아래에 항상 붙이는 안내. 데이터 시점과 표시연비의 성격을 알린다. (F2012)
DATA_NOTICE = ("연비·등급은 한국에너지공단 2026-04-24 기준 데이터이며, 연식·CO2·연간 연료비는 2024-11 이전 등록 차량만 있습니다. "
               "표시연비는 신차 인증값으로, 실제 연비는 주행 조건과 차량 상태에 따라 다를 수 있습니다.")

# ── 공공데이터포털 — 한국에너지공단 자동차 표시연비 목록 조회 서비스 ──
CAREFF_URL = "https://apis.data.go.kr/B553530/CAREFF/CAREFF_LIST"
CAREFF_PAGE_SIZE = 100              # 이 API는 한 번에 최대 100건만 돌려준다. (1000을 요청해도 100건)
CAREFF_RAW_PATH = RAW_DIR / "careff.json"            # API 원본 (2024-11-29 등록)

# ── 공공데이터포털 — 한국에너지공단 자동차 표시연비 정보 (파일데이터, 연 1회 갱신) ──
# API보다 최신이지만 필드가 적다(연식 · 연료 · CO2 · 연간 연료비 없음). 두 데이터를 합쳐 쓴다. (data_prep/merge_careff.py)
CAREFF_FILE_PATH = RAW_DIR / "careff_file_20260424.csv"
CAREFF_FILE_DATE = "2026-04-24"
CAREFF_MERGED_PATH = RAW_DIR / "careff_merged.json"  # 두 데이터를 같은 형식으로 합친 결과 → build_items 가 읽는다

# ── 한국어 위키백과 (MediaWiki API) ─────────────────────
WIKI_API_URL = "https://ko.wikipedia.org/w/api.php"
WIKI_PAGE_URL = "https://ko.wikipedia.org/wiki/"
WIKI_APP_NAME = "CarLab/0.1"        # User-Agent 앞부분. 연락처(WIKI_CONTACT)는 .env 에서 붙인다. (영문만)
WIKI_SEARCH_LIMIT = 5               # 검색어 하나당 가져올 후보 문서 수 (프롬프트 2가 이 중에서 고른다)
WIKI_MIN_TEXT_LEN = 200             # 본문이 이보다 짧으면 색인할 가치가 없다고 보고 버린다
# 본문에서 이 제목 이후는 근거로 쓸 내용이 없다. (각주 · 링크 목록)
WIKI_CUT_SECTIONS = ["각주", "주석", "참고 문헌", "참고문헌", "같이 보기", "외부 링크", "출처"]

# ── 외부 API 호출 예절 (NF2006) ─────────────────────────
REQUEST_TIMEOUT = 30                # 응답 대기 시간(초). 공공데이터포털은 가끔 몇십 초씩 늦다.
REQUEST_RETRIES = 3                 # 실패하면 다시 시도할 횟수
REQUEST_RETRY_WAIT = 2.0            # 다시 시도하기 전 기다리는 시간(초). 시도마다 배로 늘린다.
REQUEST_INTERVAL = 0.3              # 연속 호출 사이 쉬는 시간(초)

# ── 출처와 이용 조건 (NF2007) ───────────────────────────
# 화면 · README · 근거 표시에서 같은 문구를 쓰도록 여기 한 곳에 둔다.
SOURCES = {
    # 항목 메타데이터 전체(두 데이터를 합친 것)를 가리키는 이름 — 근거 목록 · 항목 텍스트에 쓴다
    "kea_careff": {
        "label": "공단 연비 데이터",       # 근거 목록에 붙는 출처 종류 (F2007 — 항목 메타데이터)
        "name": "한국에너지공단 자동차 표시연비 (2026-04 파일 · 2024-11 API)",
        "provider": "한국에너지공단",
        "url": "https://www.data.go.kr/data/15083023/fileData.do",
        "license": "공공데이터포털 이용허락범위 제한 없음",
    },
    "kea_careff_api": {
        "label": "공단 연비 데이터",
        "name": "한국에너지공단 자동차 표시연비 목록 조회 서비스 (오픈 API)",
        "provider": "한국에너지공단",
        "url": "https://www.data.go.kr/data/15139827/openapi.do",
        "license": "공공데이터포털 이용허락범위 제한 없음",
    },
    "kea_careff_file": {
        "label": "공단 연비 데이터",
        "name": "한국에너지공단 자동차 표시연비 정보 (파일데이터, 2026-04-24 기준)",
        "provider": "한국에너지공단",
        "url": "https://www.data.go.kr/data/15083023/fileData.do",
        "license": "공공데이터포털 이용허락범위 제한 없음",
    },
    "kowiki": {
        "label": "위키백과",              # 근거 목록에 붙는 출처 종류 (F2007 — 외부 문서)
        "name": "한국어 위키백과",
        "provider": "위키미디어 재단",
        "url": "https://ko.wikipedia.org/",
        "license": "CC BY-SA 4.0 (출처 표시 · 동일조건 변경허락)",
    },
}
