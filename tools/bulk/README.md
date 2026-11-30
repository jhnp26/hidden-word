# 국어사전·나무위키 추가 단어 (`data/bulk/`)

힌트로 들어온 말이 기본 사전(`data/vocab.txt`)·직접 추가한 말(`tools/extra_words.txt`)·별칭에 없으면
`data/bulk/000.txt ~ 3ff.txt`(1,024조각) 중 그 말이 속한 조각 하나만 불러와서 계산합니다.

- 표준국어대사전 표제어 약 24만 개 → 뜻풀이(첫 세 뜻)·동의어·전문 분야에서 기준 단어를 뽑음
- 나무위키 문서 제목 약 38만 개(2021-03-01 덤프, 하위 문서 `/` 제외, 괄호 앞 이름 기준) → 첫 문단에서 기준 단어를 뽑음
- 같은 말이 둘 다 있으면 국어사전이 우선. 둘 다 정답(히든 워드)으로는 쓰지 않음.

## 파일 형식
한 줄 = `단어 \t 출처 \t 기준단어들`
- 출처: `d` 국어사전, `n` 나무위키
- 기준단어들: 4글자씩 = 기본 사전 번호(36진수 3자리) + 비중(36진수 1자리, 1~35). 최대 12개.
- 조각 번호 = FNV-1a(단어) % 1024 (UTF-16 코드 단위, `index.html`의 `fnv`)

## 뜻 벡터 (index.html `bulkVec` = bulkcore.py `vec`, 같은 계산)
1. 기준 단어 단위벡터에서 전체 평균 방향 m(자주 쓰는 명사 15,509개 평균)을 빼고 비중대로 합침 → 정규화
2. m + 0.99 × (1) → 정규화 (실제 단어처럼 평균 방향 성분을 맞춤)
3. 단어마다 고정된 무작위 방향(mulberry32(FNV('hw:'+단어)), 박스-뮬러)을 직교로 섞어 코사인을 α로 낮춤
   - α = 국어사전 0.8, 나무위키 0.75, 기준 단어가 1·2·3개면 ×0.6·0.75·0.88
4. 관계적 구조용 이웃 30개는 브라우저에서 기본 사전 전체와 비교해 구함

## 다시 만들기
원본 데이터(용량이 커서 저장소에는 넣지 않음):
- 표준국어대사전: https://huggingface.co/datasets/hac541309/stdict_kor (parquet 72MB)
- 나무위키: https://huggingface.co/datasets/heegyu/namuwiki-extracted (parquet 2.36GB)

```bash
python tools/bulk/dict_extract.py stdict.parquet work/dict.tsv        # 30초
python tools/bulk/namu_extract.py namuwiki.parquet work/namu.tsv      # 2분
python tools/bulk/anchors.py . work                                   # 수 분 → work/anchors.tsv
python tools/bulk/shards.py . work                                    # → data/bulk/*.txt
python tools/bulk/evalbulk.py . work 0.8,0.75                         # 점수 분포 확인(선택)
```
`pq.py`는 pyarrow 없이 parquet(gzip·snappy)을 읽는 최소 구현입니다. `anchors.py`·`shards.py`·`evalbulk.py`는 numpy가 필요합니다.
기본 사전 번호를 기준으로 저장하므로 `data/vocab.txt`가 바뀌면 다시 만들어야 합니다.

## 라이선스
- 표준국어대사전: 국립국어원, CC BY-SA
- 나무위키: CC BY-NC-SA 2.0 KR — 이 폴더의 파생 데이터도 같은 조건(비상업·동일조건)으로 배포합니다.
