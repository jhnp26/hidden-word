"""새 유사도 벡터 만들기: 옛 말뭉치 벡터(Kiwi+spaCy) + e5 단어 벡터 + e5 뜻풀이 벡터(동형어 중 말뭉치 쓰임과 맞는 뜻 위주).
python build.py eval [a b c]   -> 테스트 쌍 순위 출력
python build.py write a b c    -> data/vec.b64.txt, data/nb.b64.txt 덮어쓰기 (128차원 int8, 이웃 30개)"""
import sys, io, base64, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
M = 'C:/Users/User/Downloads/hw-models/'; HW = 'C:/Users/User/Downloads/hidden-word/data/'
V = open(HW + 'vocab.txt', encoding='utf-8').read().split('\n'); I = {w: i for i, w in enumerate(V)}; N = len(V); R = 15509

def unit(x): return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
def center(x): return unit(x - x.mean(0))

O = unit(np.frombuffer(base64.b64decode(open(M + 'vec_old.b64.txt').read().strip()), dtype=np.int8).astype(np.float32).reshape(N, 128))
E = center(np.load(M + 'e5s_vocab.npy'))

def defvec(tau=0.03, k=15):
    rows = [l.split('\t') for l in open(M + 'senses.tsv', encoding='utf-8').read().split('\n') if l]
    S = center(np.load(M + 'e5s_senses.npy'))
    D = E.copy(); has = np.zeros(N, bool)
    by = {}
    for j, r in enumerate(rows): by.setdefault(I[r[0]], []).append((j, float(r[2])))
    # 말뭉치 이웃(옛 벡터) k개의 e5 단어 벡터 평균 = 이 단어가 실제로 쓰이는 뜻의 방향
    for i, ss in by.items():
        c = O @ O[i]; c[i] = -9; nb = np.argpartition(-c, k)[:k]
        ctx = unit(E[nb].mean(0))
        js = [j for j, _ in ss]; a = S[js] @ ctx + 0.01 * np.array([p for _, p in ss])
        w = np.exp((a - a.max()) / tau); w /= w.sum()
        D[i] = unit((w[:, None] * S[js]).sum(0)); has[i] = True
    return D, has

def combo(a, b, c, D):
    return unit(np.hstack([np.sqrt(a) * O, np.sqrt(b) * E, np.sqrt(c) * D]))

T = {'사과': '과일 배 빨강 나무 뉴턴 아이폰 사과문 컴퓨터 자동차 바다 딸기 포도 사죄 용서',
     '학교': '학생 교실 공부 방학 급식 병원 축구 하늘 우주 학원 졸업 칠판',
     '바다': '파도 해변 물고기 섬 소금 여름 산 책상 연필 음악 고래 항구',
     '의사': '병원 간호사 환자 약 수술 주사 변호사 사과 자동차 노래 청진기 진료',
     '겨울': '눈 추위 크리스마스 여름 썰매 장갑 봄 책 컴퓨터 사과 눈사람 스키',
     '자동차': '운전 도로 바퀴 기름 택시 버스 비행기 과일 노래 구름 주차 엔진',
     '음악': '노래 가수 악기 피아노 소리 리듬 그림 수학 감자 음표 콘서트 바다',
     '강아지': '고양이 개 산책 꼬리 사료 주인 책상 비행기 우유 애완동물 강',
     '시간': '시계 분 초 하루 세월 과거 미래 돈 바나나 의자',
     '사랑': '연인 결혼 마음 이별 키스 미움 하트 냉장고 계산기 도로'}
PTS = [[1, 99.5], [5, 98], [20, 95], [60, 91], [200, 85], [700, 70], [2500, 45], [8000, 15], [15509, 1]]
def pct(r):
    L = np.log10(r)
    for (r0, y0), (r1, y1) in zip(PTS, PTS[1:]):
        if r <= r1: return y0 + (y1 - y0) * (L - np.log10(r0)) / (np.log10(r1) - np.log10(r0))
    return .5

def report(X, tag):
    print('==', tag); tot = []
    for h, ws in T.items():
        c = X[:R] @ X[I[h]]; c = np.where([(w in h or h in w) for w in V[:R]], -9, c); srt = np.sort(c)[::-1]
        out = []
        for w in ws.split():
            if w not in I: continue
            rk = int((srt > float(X[I[w]] @ X[I[h]])).sum()) + 1; out.append(f'{w} {pct(rk):.0f}')
        print(h, '|', ' '.join(out)); print('   top:', ' '.join(V[j] for j in np.argsort(-c)[:12]))

if __name__ == '__main__':
    mode = sys.argv[1]
    D, has = defvec()
    if mode == 'eval':
        ws = [tuple(map(float, sys.argv[i:i + 3])) for i in range(2, len(sys.argv), 3)] or [(.5, .2, .3), (.4, .1, .5), (.3, .2, .5)]
        for a, b, c in ws: report(combo(a, b, c, D), f'a={a} b={b} c={c}')
    else:
        a, b, c = map(float, sys.argv[2:5]); X = combo(a, b, c, D)
        mu = X.mean(0); U, s, Vt = np.linalg.svd(X - mu, full_matrices=False); P = unit((X - mu) @ Vt[:128].T)
        report(P, 'PCA128')
        q = np.clip(np.round(P * 127), -127, 127).astype(np.int8)
        Q = unit(q.astype(np.float32)); nb = np.zeros((N, 30), np.uint16)
        for s0 in range(0, N, 2048):
            c = Q[s0:s0 + 2048] @ Q.T
            for t in range(c.shape[0]): c[t, s0 + t] = -9
            idx = np.argpartition(-c, 30, axis=1)[:, :30]
            for t in range(c.shape[0]): nb[s0 + t] = idx[t][np.argsort(-c[t, idx[t]])]
        open(HW + 'vec.b64.txt', 'w').write(base64.b64encode(q.tobytes()).decode())
        open(HW + 'nb.b64.txt', 'w').write(base64.b64encode(nb.tobytes()).decode())
        print('written', q.shape, nb.shape)
