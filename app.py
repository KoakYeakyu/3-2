# -*- coding: utf-8 -*-
"""
멜론 2026 TOP1000 - 검색 문장 ↔ 곡 설명 유사도 추천 + 누적 피드백

필요한 파일: melon2026_top1000_playlist_labeled.xlsx  (시트 '인기곡_TOP_1000', 열: rank, title, artist, description, genre ...)
선택 파일 : results/genre_final.csv  (train_genre_classifier.py 실행 결과. 있으면 라벨 없는 곡의 장르를 파인튜닝 모델 예측으로 채움)
설치:  pip install sentence-transformers gradio pandas numpy openpyxl
실행:  python mood_search_cumulative.py   (코랩이면 마지막 줄의 launch(share=True) 사용)

동작 원리
1) 곡마다 description(곡 설명)을 임베딩한다.
2) 검색할 때마다 [추천 곡 수(1~5)] 만큼 추천 목록을 만들고, 다음 검색 전까지 그대로 고정한다.
3) 👍/👎 는 목록을 바꾸지 않고 '평가 열'에 표시만 한다. 피드백은 계속 누적된다.
4) 장르 드롭다운으로 추천 후보를 장르별로 거를 수 있다. (라벨 없는 곡은 파인튜닝한 장르 분류 모델의 예측을 사용, 표에 "(예측)" 표시)
5) 다음 검색부터 누적된 피드백이 검색 벡터에 반영된다.
       q' = ALPHA*q0(새 검색 문장) + BETA*mean(좋아요 곡 설명) - GAMMA*mean(싫어요 곡 설명)
"""

import os

import numpy as np
import pandas as pd
import gradio as gr
from sentence_transformers import SentenceTransformer

# ----------------------------- 설정 -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "songs.csv")   # xlsx 도 가능
GENRE_CSV = os.path.join(BASE_DIR, "results", "genre_final.csv")            # 파인튜닝 스크립트가 만든 장르 표 (없어도 동작)
SHEET_NAME = "인기곡_TOP_1000"                    # 엑셀일 때 읽을 시트 이름 (None 이면 첫 번째 시트)
MODEL_NAME = "jhgan/ko-sroberta-multitask"
MIN_K, MAX_K, DEFAULT_K = 1, 5, 3   # 추천 곡 수 범위
EXCLUDE_RATED = True                # True: 이미 평가한 곡은 이후 검색 결과에서 제외
MIN_SIM = 0.0                       # 설명 유사도가 이 값보다 낮은 곡은 후보에서 제외
EMB_PATH = os.path.join(BASE_DIR, "data", "song_embeddings.npy")  # 임베딩 캐시 (첫 실행 때 자동 생성)
INCLUDE_TITLE = False               # True 면 "가수의 '제목'. 설명" 형태로 임베딩
ALPHA = 1.0                         # 새 검색 문장 가중치
BETA = 0.8                          # 좋아요 가중치
GAMMA = 0.6                         # 싫어요 가중치

# ----------------------------- 데이터/임베딩 -----------------------------


def load_data(path, sheet=None):
    """csv/xlsx 를 읽는다. 엑셀은 위쪽 제목·설명 행을 건너뛰고 'rank','title' 이 있는 행을 헤더로 쓴다."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, sheet_name=sheet or 0, header=None)
        header_row = None
        for i in range(min(len(raw), 20)):  # 앞쪽 20행 안에서 헤더 행 찾기
            vals = [str(v).strip().lower() for v in raw.iloc[i].tolist()]
            if "rank" in vals and "title" in vals:
                header_row = i
                break
        if header_row is None:
            raise ValueError("rank, title, artist, description 열이 있는 헤더 행을 찾지 못했어요.")
        data = raw.iloc[header_row + 1:].copy()
        data.columns = [str(c).strip().lower() for c in raw.iloc[header_row]]
    else:
        data = pd.read_csv(path)
        data.columns = [str(c).strip().lower() for c in data.columns]

    for col in ["rank", "title", "artist", "description"]:
        if col not in data.columns:
            raise ValueError(f"'{col}' 열이 없어요. 현재 열: {list(data.columns)}")
    keep = ["rank", "title", "artist", "description"] + (["genre"] if "genre" in data.columns else [])
    data = data[keep].dropna(subset=["title"])
    data["rank"] = pd.to_numeric(data["rank"], errors="coerce")
    data = data.dropna(subset=["rank"]).copy()
    data["rank"] = data["rank"].astype(int)
    for col in [c for c in keep if c != "rank"]:
        data[col] = data[col].fillna("").astype(str).str.strip()
    return data.reset_index(drop=True)


df = load_data(DATA_PATH, SHEET_NAME)


def attach_genre(data):
    """장르 열을 만든다: 규칙 라벨 -> (있으면) 파인튜닝 모델 예측으로 빈 곳 채움 -> 그래도 없으면 '미분류'."""
    data["genre_final"] = data["genre"] if "genre" in data.columns else ""
    data["genre_source"] = np.where(data["genre_final"] != "", "규칙 라벨", "")
    if os.path.exists(GENRE_CSV):
        g = pd.read_csv(GENRE_CSV, encoding="utf-8-sig").fillna("").set_index("rank")
        pred = data["rank"].map(g["genre_final"])
        src = data["rank"].map(g["genre_source"])
        use = pred.notna() & (pred != "")
        data.loc[use, "genre_final"] = pred[use]
        data.loc[use, "genre_source"] = src[use]
    empty = data["genre_final"] == ""
    data.loc[empty, "genre_final"] = "미분류"
    data.loc[empty, "genre_source"] = ""
    return data


df = attach_genre(df)
GENRES = ["전체"] + sorted(g for g in df["genre_final"].unique() if g != "미분류") + (["미분류"] if (df["genre_final"] == "미분류").any() else [])


def build_text(row):
    """임베딩할 곡 설명 문장을 만든다."""
    desc = row["description"]
    if not desc:  # 설명이 비어 있으면 제목/가수 사용
        return f"{row['artist']}의 노래 '{row['title']}'"
    if "," in desc and len(desc) < 20:  # 짧은 단어 나열이면 문장처럼 감싸기
        desc = f"{desc} 분위기의 노래"
    if INCLUDE_TITLE:
        return f"{row['artist']}의 '{row['title']}'. {desc}"
    return desc


df["text"] = df.apply(build_text, axis=1)

model = SentenceTransformer(MODEL_NAME)
if os.path.exists(EMB_PATH) and np.load(EMB_PATH).shape[0] == len(df):
    song_emb = np.load(EMB_PATH)  # 캐시 사용 -> 실행이 빨라짐
else:
    song_emb = model.encode(df["text"].tolist(), normalize_embeddings=True, show_progress_bar=True)  # (곡 수, 768)
    np.save(EMB_PATH, song_emb)


# ----------------------------- 상태 -----------------------------
def new_state():
    return {
        "liked": [],       # 누적 좋아요 곡 index
        "disliked": [],    # 누적 싫어요 곡 index
        "query": "",
        "q0": None,        # 가장 최근 검색 문장 벡터
        "shown": [],       # 현재 화면에 고정된 추천 곡 index (다음 검색 전까지 유지)
        "shown_sim": {},   # 검색 시점의 설명 유사도
        "shown_score": {}, # 검색 시점의 최종 점수
    }


def moved_query(state):
    """새 검색 문장 벡터에 누적 피드백을 반영해 이동한 검색 벡터를 만든다."""
    q = ALPHA * state["q0"]
    if state["liked"]:
        q = q + BETA * song_emb[state["liked"]].mean(axis=0)
    if state["disliked"]:
        q = q - GAMMA * song_emb[state["disliked"]].mean(axis=0)
    return q / np.linalg.norm(q)


# ----------------------------- 화면 구성 -----------------------------
def make_table(state):
    """고정된 추천 목록을 표로 만든다. 평가 열만 피드백에 따라 바뀐다."""
    def mark(i):
        if i in state["liked"]:
            return "👍"
        if i in state["disliked"]:
            return "👎"
        return "-"

    shown = state["shown"]
    return pd.DataFrame({
        "순번": list(range(1, len(shown) + 1)),
        "멜론순위": [int(df.loc[i, "rank"]) for i in shown],
        "제목": [df.loc[i, "title"] for i in shown],
        "가수": [df.loc[i, "artist"] for i in shown],
        "장르": [df.loc[i, "genre_final"] + (" (예측)" if df.loc[i, "genre_source"] == "모델 예측" else "") for i in shown],
        "곡 설명": [df.loc[i, "description"] or "(설명 없음)" for i in shown],
        "설명 유사도": [round(state["shown_sim"][i], 3) for i in shown],
        "추천 점수": [round(state["shown_score"][i], 3) for i in shown],
        "내 평가": [mark(i) for i in shown],
    })


def make_status(state, note=""):
    liked = ", ".join(df.loc[i, "title"] for i in state["liked"]) or "없음"
    disliked = ", ".join(df.loc[i, "title"] for i in state["disliked"]) or "없음"
    text = (
        f"**마지막 검색 문장:** {state['query']}\n\n"
        f"**누적 피드백**\n\n"
        f"👍 좋아요 {len(state['liked'])}곡: {liked}\n\n"
        f"👎 싫어요 {len(state['disliked'])}곡: {disliked}\n\n"
        f"_평가는 다음 검색부터 추천에 반영돼요. 위 목록은 다음 검색 전까지 그대로 유지됩니다._"
    )
    return (note + "\n\n" + text) if note else text


def pick_choices(state):
    return [(f"{df.loc[i, 'title']} - {df.loc[i, 'artist']}", i) for i in state["shown"]]


# ----------------------------- 이벤트 핸들러 -----------------------------
def do_search(query, k, genre, state):
    state = state or new_state()
    query = (query or "").strip()
    if not query:
        if not state["shown"]:
            return pd.DataFrame(), gr.update(choices=[], value=None), "검색 문장을 입력해주세요.", state
        return (make_table(state), gr.update(value=None),
                make_status(state, "⚠️ 검색 문장을 입력해주세요."), state)

    k = int(min(max(int(k), MIN_K), MAX_K))
    state["query"] = query
    state["q0"] = model.encode(query, normalize_embeddings=True)

    base_sim = song_emb @ state["q0"]            # 새 검색 문장 ↔ 곡 설명
    final = song_emb @ moved_query(state)        # 누적 피드백 반영 점수
    rated = set(state["liked"]) | set(state["disliked"])

    order = [
        int(i) for i in np.argsort(-final)
        if base_sim[int(i)] >= MIN_SIM and not (EXCLUDE_RATED and int(i) in rated)
        and (genre in (None, "전체") or df.loc[int(i), "genre_final"] == genre)
    ][:k]

    state["shown"] = order
    state["shown_sim"] = {i: float(base_sim[i]) for i in order}
    state["shown_score"] = {i: float(final[i]) for i in order}

    note = "" if order else "⚠️ 조건에 맞는 곡이 없어요. 장르를 '전체'로 바꾸거나 MIN_SIM 값을 낮추거나 다른 문장으로 검색해보세요."
    return make_table(state), gr.update(choices=pick_choices(state), value=None), make_status(state, note), state


def do_feedback(choice, kind, state):
    if state is None or not state["shown"]:
        return pd.DataFrame(), gr.update(choices=[], value=None), "먼저 검색을 해주세요.", state
    if choice is None:
        return (make_table(state), gr.update(value=None),
                make_status(state, "⚠️ 평가할 곡을 먼저 선택해주세요."), state)

    idx = int(choice)
    # 이전 평가는 지우고 새 평가로 교체 (kind == "clear" 면 평가 취소)
    for key in ("liked", "disliked"):
        if idx in state[key]:
            state[key].remove(idx)
    if kind == "like":
        state["liked"].append(idx)
    elif kind == "dislike":
        state["disliked"].append(idx)

    # 추천 목록(shown)은 그대로 두고 '내 평가' 열과 누적 현황만 갱신
    return make_table(state), gr.update(value=None), make_status(state), state


def do_reset_feedback(state):
    if state is None:
        return pd.DataFrame(), gr.update(choices=[], value=None), "먼저 검색을 해주세요.", state
    state["liked"], state["disliked"] = [], []
    if not state["shown"]:
        return pd.DataFrame(), gr.update(choices=[], value=None), make_status(state), state
    return make_table(state), gr.update(value=None), make_status(state, "누적 피드백을 모두 지웠어요."), state


# ----------------------------- Gradio UI -----------------------------
with gr.Blocks(title="멜론 2026 분위기 검색") as demo:
    gr.Markdown(
        "# 🎵 멜론 2026 TOP1000 분위기 검색\n"
        "검색 문장과 **곡 설명**의 의미 유사도로 노래를 추천해요. "
        "추천 목록은 다음 검색 전까지 그대로 유지되고, 👍/👎는 계속 누적되어 다음 검색부터 반영돼요."
    )
    state = gr.State(None)

    with gr.Row():
        query_box = gr.Textbox(
            label="어떤 노래를 찾으세요?",
            placeholder="예: 비 오는 날 퇴근길에 듣기 좋은 노래",
            scale=4,
        )
        k_slider = gr.Slider(MIN_K, MAX_K, value=DEFAULT_K, step=1, label="추천 곡 수", scale=2)
        genre_box = gr.Dropdown(GENRES, value="전체", label="장르", scale=2)
        search_btn = gr.Button("검색", variant="primary", scale=1)

    result_table = gr.Dataframe(label="추천 결과", interactive=False, wrap=True)
    pick = gr.Radio(label="평가할 곡 선택", choices=[])

    with gr.Row():
        like_btn = gr.Button("👍 좋아요")
        dislike_btn = gr.Button("👎 싫어요")
        clear_btn = gr.Button("평가 취소")
        reset_btn = gr.Button("누적 피드백 전체 초기화")

    status_md = gr.Markdown()

    outputs = [result_table, pick, status_md, state]
    search_btn.click(do_search, [query_box, k_slider, genre_box, state], outputs)
    query_box.submit(do_search, [query_box, k_slider, genre_box, state], outputs)
    like_btn.click(lambda c, s: do_feedback(c, "like", s), [pick, state], outputs)
    dislike_btn.click(lambda c, s: do_feedback(c, "dislike", s), [pick, state], outputs)
    clear_btn.click(lambda c, s: do_feedback(c, "clear", s), [pick, state], outputs)
    reset_btn.click(do_reset_feedback, [state], outputs)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)  # 코랩: demo.launch(share=True)
