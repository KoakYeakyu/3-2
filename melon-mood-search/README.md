# 🎵 멜론 2026 TOP1000 분위기 검색

검색 문장과 곡 설명(description)의 의미 유사도로 노래를 추천하고, 👍/👎 피드백을 누적해 다음 검색에 반영하는 웹사이트입니다. (Gradio)

## 폴더 구조
```
melon-mood-search/
├─ app.py                      # 실행 파일 (웹사이트)
├─ requirements.txt            # 설치 목록
├─ data/
│  ├─ songs.csv                # 1000곡 데이터 (rank,title,artist,description,genre)
│  ├─ melon2026_top1000_playlist_labeled.xlsx   # 원본 엑셀
│  └─ song_embeddings.npy      # 첫 실행 때 자동 생성되는 임베딩 캐시
├─ results/genre_final.csv     # (선택) 장르 분류 파인튜닝 결과. 없어도 동작
└─ .vscode/launch.json
```

## VSCode에서 실행하기
1. VSCode에서 `File > Open Folder`로 `melon-mood-search` 폴더 열기
2. 터미널 열기 (`Ctrl + ` `) 후 가상환경 만들기
   - Windows: `python -m venv .venv` → `.venv\Scripts\activate`
   - Mac: `python3 -m venv .venv` → `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python app.py`
5. 브라우저에서 http://127.0.0.1:7860 접속

첫 실행은 모델 다운로드(약 400MB)와 임베딩 계산 때문에 몇 분 걸리고, 이후엔 캐시 덕분에 빨라요.
`data/songs.csv`의 description을 수정했다면 `data/song_embeddings.npy`를 지우고 다시 실행하세요.

## 다른 사람에게 공개하려면
- 임시 공개 링크: `app.py` 마지막 줄을 `demo.launch(share=True)`로 변경
- 상시 배포: Hugging Face Spaces(Gradio) 에 `app.py`, `requirements.txt`, `data/` 업로드
