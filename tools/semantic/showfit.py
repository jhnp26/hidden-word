"""방송(데드 어게인 5일차) 실제 힌트 유사도에 맞는 섞기 비율 찾기.  python showfit.py
방송 수치 출처: 나무위키 '데블스 플랜: 데드 어게인/5일차' 연습 게임·1·2라운드 표."""
import sys, io, itertools, numpy as np
sys.path.insert(0, __file__.replace('\\', '/').rsplit('/', 1)[0])
import build as B
SHOW = """나무:삼투압 48.5,딱딱함 54,바람 78.5,물 78.5,질책 2.5,도토리 78.5,버섯 82,소나무 96.5
질문:호기심 84.5,꾸중 32.5,오답 63,궁금증 92.5,물음표 84.5,물음 99.8
복수:원한 97.5
도장:태권도 97,유도 95.5
도로:자동차 96.5,버스 96.5,길 99.5
목욕탕:각질 78.5,청결 85.5,샤워 97.2,목욕 99.5
대기:열 95.5,성급함 42.5,상태 85.5,층 91.5,자 47.2,순서 95.5
손님:주인 96.5,식당 82.5,소유주 65.5,주인님 77.4,준비 69,선물 78.5,점포 82.5,인사 78,고객 99.8
사고:자동차 91.5,차 96.8,인공지능 68.5,지능 92.5,테슬라 52.5,뇌 95.5
회사:사 90.5,일 96.5
서점:소설 96.8,수필 80,문학 91.5,독서 92.5,책 97.5
영화관:데이트 92.5,티켓 96.5
이별:여행 68.5,아름다움 48.5,지구 8.5,눈물 94.5,상처 92.5,사망 82.5,영원 62.5,노래 84.5,슬픔 97.2
머리카락:미용실 96.5
대화:말 91.5,이야기 99.5
우비:소설 5,우산 96.5
나침반:북 96.5
수도:도시 96.5,공사 91.5,관리 63.5,서울 99.1"""
P = []
for l in SHOW.split('\n'):
    h, rest = l.split(':')
    for x in rest.split(','):
        w, v = x.strip().split(' ')
        if h in B.I and w in B.I: P.append((h, w, float(v)))

def ranks(X):
    out = []
    for h, w, v in P:
        c = X[:B.R] @ X[B.I[h]]
        if B.I[h] < B.R: c[B.I[h]] = -9
        out.append(int((c > float(X[B.I[w]] @ X[B.I[h]])).sum()) + 1)
    return np.array(out)

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return np.corrcoef(ra, rb)[0, 1]

if __name__ == '__main__':
    D, has = B.defvec()
    v = np.array([p[2] for p in P]); res = []
    for a, b in itertools.product([.2, .3, .4, .5, .6, .7, .8], [0, .1, .2, .3]):
        c = round(1 - a - b, 2)
        if c < 0: continue
        r = ranks(B.combo(a, b, c, D)); hi = v >= 95
        res.append((spearman(-np.log(r), v), np.median(r[hi]), a, b, c))
    for s, m, a, b, c in sorted(res, reverse=True)[:10]:
        print(f'a={a} b={b} c={c}  spearman={s:.3f}  95+단어 순위 중간값={m:.0f}')
    s, m, a, b, c = max(res)
    r = ranks(B.combo(a, b, c, D))
    print(' '.join(f'{h}-{w}:{rk}' for (h, w, _), rk in zip(P, r) if _ >= 95))
