"""옛 벡터 vs 새 벡터: 히든 워드-힌트 쌍의 순위(자주 쓰는 명사 15,509개 중)와 코사인 비교.
python evalpairs.py <new.npy> [old]"""
import sys, base64, numpy as np
HW = 'C:/Users/User/Downloads/hidden-word/data/'
V = open(HW + 'vocab.txt', encoding='utf-8').read().split('\n'); I = {w: i for i, w in enumerate(V)}
R = 15509
T = {'사과': '과일 배 빨강 나무 뉴턴 아이폰 사과문 컴퓨터 자동차 바다 딸기 포도 사죄',
     '학교': '학생 선생님 교실 공부 방학 급식 병원 축구 하늘 우주 학원 졸업',
     '바다': '파도 해변 물고기 섬 소금 여름 산 책상 연필 음악 고래 항구',
     '의사': '병원 간호사 환자 약 수술 주사 변호사 사과 자동차 노래 청진기 진료',
     '겨울': '눈 추위 크리스마스 여름 썰매 장갑 봄 책 컴퓨터 사과 눈사람 스키',
     '자동차': '운전 도로 바퀴 기름 택시 버스 비행기 과일 노래 구름 주차 엔진',
     '음악': '노래 가수 악기 피아노 소리 리듬 그림 수학 감자 음표 콘서트 바다',
     '강아지': '고양이 개 산책 꼬리 멍멍이 사료 주인 책상 비행기 우유 애완동물 강'}

def load_old():
    x = np.frombuffer(base64.b64decode(open(HW + 'vec.b64.txt').read().strip()), dtype=np.int8).astype(np.float32).reshape(len(V), 128)
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def report(X, tag):
    print('==', tag)
    for h, ws in T.items():
        c = X[:R] @ X[I[h]]
        c = np.where([(w in h or h in w) for w in V[:R]], -9, c)
        srt = np.sort(c)[::-1]
        out = []
        for w in ws.split():
            if w not in I: out.append(f'{w} -'); continue
            cw = float(X[I[w]] @ X[I[h]]); rk = int((srt > cw).sum()) + 1
            out.append(f'{w} {rk}/{cw:.2f}')
        top = [V[j] for j in np.argsort(-c)[:12]]
        print(h, '|', ' '.join(out)); print('   top:', ' '.join(top))

X = np.load(sys.argv[1]); report(X, sys.argv[1])
if len(sys.argv) > 2: report(load_old(), 'old')
