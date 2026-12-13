# 유사도 벡터 다시 만들기 (2026-12)

`data/vec.b64.txt`·`data/nb.b64.txt`는 세 가지를 섞어 128차원으로 줄인 것입니다.

| 비중 | 재료 |
|---|---|
| 40% | 기존 말뭉치 벡터 (Kiwi 85% + spaCy floret 15%) — 같은 문맥에 쓰이는 말 |
| 10% | multilingual-e5-small로 읽은 단어 자체 (`query: 단어`) |
| 50% | multilingual-e5-small로 읽은 표준국어대사전 뜻풀이 (`passage: 단어: 뜻`) — 동형어가 여럿이면 말뭉치 이웃의 뜻과 가까운 뜻에 가중 |

작업 폴더(저장소 밖, 예: `Downloads/hw-models/`)에서:
```bash
# 1) 모델: https://huggingface.co/intfloat/multilingual-e5-small/tree/main/onnx 의 model.onnx, tokenizer.json → e5-small/
pip install tokenizers onnxruntime numpy
python embed.py e5-small ../hidden-word/data/vocab.txt e5s_vocab.npy          # 약 50분
# 2) 표준국어대사전 parquet (hac541309/stdict_kor) → 동형어별 뜻풀이
python senses.py stdict.parquet ../hidden-word/data/vocab.txt senses.tsv
python embsenses.py                                                          # 약 50분
# 3) 옛 말뭉치 벡터: git show cdd2760:data/vec.b64.txt > vec_old.b64.txt  그다음 섞어서 쓰기
python build.py eval .4 .1 .5      # 테스트 쌍 점수만 보기
python build.py write .4 .1 .5     # data/ 덮어쓰기
# 4) 추가 단어 다시 계산 (tools/nb_cache.json 지우고)
python ../hidden-word/tools/build_extra.py
```
벡터를 바꾸면 `index.html`의 `DV`를 올리세요(옛 캐시와 섞이지 않게).
옛 말뭉치 벡터 원본은 커밋 cdd2760의 `data/vec.b64.txt`입니다.
