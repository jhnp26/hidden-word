# 히든 워드 (데블스 플랜: 데드 어게인 5일차 메인 매치 팬메이드)

TV 한 대로 2~8명이 함께하는 '히든 워드' 웹게임입니다. 서버·API 키·인터넷 연결 없이 브라우저만으로 돌아갑니다.

## 파일 구성
- `index.html` — 게임 전체 (화면, 규칙, 점수, 오프라인 AI 유사도)
- `data/vocab.txt` — 힌트로 쓸 수 있는 명사 41,509개
- `data/vec.b64.txt` — 단어 의미 벡터 (128차원 int8, base64)
- `data/nb.b64.txt` — 단어마다 가장 가까운 이웃 30개 (관계적 구조 계산용)
- `data/rel.json` — 관계 사전 2,115단어 (동의어·상위어·반의어·같은 범주)

`index.html`을 파일로 바로 열면 브라우저가 data 폴더를 못 읽을 수 있어요. 아래처럼 웹에 올리거나 로컬 서버로 여세요.

## GitHub Pages로 배포 (Claude Code에서)
1. 이 폴더를 Claude Code 작업 폴더에 풀어 놓습니다.
2. Claude Code에 이렇게 말하면 됩니다:
   > 이 폴더를 hidden-word라는 공개 GitHub 저장소로 올리고 GitHub Pages(main 브랜치, 루트)를 켜줘
3. 1~2분 뒤 `https://<내 아이디>.github.io/hidden-word/` 로 접속.

직접 할 때:
```bash
git init && git add . && git commit -m "히든 워드"
gh repo create hidden-word --public --source=. --push
gh api -X POST repos/{owner}/hidden-word/pages -f "source[branch]=main" -f "source[path]=/"
```

## 로컬에서 테스트
```bash
python3 -m http.server 8000   # 그다음 http://localhost:8000
```

## AI 유사도 방식
- 방송처럼 Word2Vec 계열 단어 벡터 사용: Kiwi 언어 모델(CoNg) 벡터 85% + spaCy ko_core_news_lg(floret) 벡터 15%.
- 의미적 거리·문맥적 공생 → 벡터 코사인 / 관계적 구조 → 가까운 이웃 30개 겹침.
- 점수 = 자주 쓰는 명사 15,509개 중 히든 워드와 가까운 순위를 %로 변환 + 실제 거리 안전장치.
- 사전에 없는 합성어는 사전 단어로 쪼개 계산 (예: 밤바다 → 밤+바다).
- 글자 닮음: 음절·자모가 많이 겹치면 75~99% (바다-바닥 97, 감자-감기 92).
- 방송 기준(히든 워드 "행복" 예시): 의미적 거리(기쁨·행복함·만족), 문맥적 공생(인생·성공·결혼), 관계적 구조(감정·사랑·불행)는 높게.
- 관계 사전(data/rel.json, 2,115단어): 동의어·상위어/하위어·반의어 95% 이상, 같은 종류(축구-농구, 사과-배)는 80% 아래로 제한.

## 데이터 출처·라이선스
- 단어 목록·의미 벡터: [Kiwi / kiwipiepy_model](https://github.com/bab2min/Kiwi) (Apache-2.0)
- 보조 벡터: [spaCy ko_core_news_lg](https://github.com/explosion/spacy-models)의 Explosion Vectors (CC0)
- 팬메이드 비상업 프로젝트이며 넷플릭스·제작진과 무관합니다.
