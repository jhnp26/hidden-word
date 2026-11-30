"""extra_words.txt(+ no_answer.txt) → data/extra.json

기존 data/vocab.txt·vec.b64.txt·nb.b64.txt는 건드리지 않고,
사전에 없던 단어를 '뜻이 가까운 기존 단어들'의 벡터 가중평균으로 만들어 extra.json에 담는다.
  - 앞에 적은 기준 단어일수록 비중이 크다 (1.0, 0.85, 0.72, ...)
  - 기준 단어로 다른 추가 단어도 쓸 수 있다 (2단계로 계산)
  - 이웃 30개는 기존 사전 전체에서 다시 구한다
no_answer.txt: 사전에는 있지만 정답(히든 워드)으로는 쓰면 안 되는 외래어 목록

실행: python tools/build_extra.py   (표준 라이브러리만 사용)
"""
import base64, json, os, sys
sys.stdout.reconfigure(encoding='utf-8')
from array import array
from operator import mul

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'data')
T = os.path.join(ROOT, 'tools')
DIM, K = 128, 30

vocab = open(os.path.join(D, 'vocab.txt'), encoding='utf-8').read().split('\n')
N = len(vocab)
idx = {w: i for i, w in enumerate(vocab)}
raw = base64.b64decode(open(os.path.join(D, 'vec.b64.txt')).read().strip())
X = array('b', raw)
vecs = [tuple(X[i * DIM:(i + 1) * DIM]) for i in range(N)]

entries = []
for line in open(os.path.join(T, 'extra_words.txt'), encoding='utf-8'):
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    w, a = line.split('|')
    if w in idx or any(w == e[0] for e in entries):
        continue
    entries.append((w, a.split()))
names = {w for w, _ in entries}

def combine(anchors, lookup):
    acc = [0.0] * DIM; tot = 0.0
    for k, a in enumerate(anchors):
        v = lookup(a)
        if v is None:
            continue
        wt = 0.85 ** k
        for d in range(DIM):
            acc[d] += wt * v[d]
        tot += wt
    if tot == 0:
        return None
    n = sum(x * x for x in acc) ** 0.5
    return tuple(max(-127, min(127, round(127 * x / n))) for x in acc)

# 1단계: 기존 사전 단어만으로
clean = {}
for w, a in entries:
    v = combine(a, lambda x: vecs[idx[x]] if x in idx else None)
    if v:
        clean[w] = v
# 2단계: 추가 단어끼리도 참조
look = lambda x: vecs[idx[x]] if x in idx else clean.get(x)
for w, a in entries:
    v = combine(a, look)
    if v:
        clean[w] = v
words = [w for w, _ in entries if w in clean]
dropped = [w for w, _ in entries if w not in clean]

# 기준 단어들의 평균 그대로 쓰면 첫 기준 단어와 거의 동의어(99%)가 된다.
# 실제 사전의 고유명사(커피-스타벅스 0.54, 축구-손흥민 0.33)처럼 첫 기준 단어와의
# 코사인이 TARGET 정도가 되게, 단어마다 고정된 무작위 방향을 섞어 '자기만의 뜻'을 준다.
TARGET = 0.5
import math, random
def finalize(w, anchors):
    c = [x / 127 for x in clean[w]]
    a1 = next((look(x) for x in anchors if look(x) is not None), None)
    an = math.sqrt(sum(x * x for x in a1))
    cos0 = sum(p * q for p, q in zip(c, a1)) / an
    if cos0 <= TARGET:
        return clean[w]
    al = TARGET / cos0; be = math.sqrt(1 - al * al)
    rnd = random.Random('hidden-word:' + w)
    r = [rnd.gauss(0, 1) for _ in range(DIM)]
    pr = sum(p * q for p, q in zip(r, c)); r = [p - pr * q for p, q in zip(r, c)]
    rn = math.sqrt(sum(x * x for x in r)); r = [x / rn for x in r]
    v = [al * p + be * q for p, q in zip(c, r)]
    vn = math.sqrt(sum(x * x for x in v))
    return tuple(max(-127, min(127, round(127 * x / vn))) for x in v)
anchors_of = dict(entries)
new = {w: finalize(w, anchors_of[w]) for w in words}

# 이웃 30개: 뜻(기준 단어 평균) 기준으로 기존 사전 전체에서. 같은 정의면 캐시 재사용
cache_path = os.path.join(T, 'nb_cache.json')
cache = json.load(open(cache_path, encoding='utf-8')) if os.path.exists(cache_path) else {}
nb = array('H')
for n_, w in enumerate(words):
    key = w + '|' + ' '.join(anchors_of[w]) + '|' + str(N)
    if key not in cache:
        v = clean[w]
        sims = [sum(map(mul, v, u)) for u in vecs]
        cache[key] = sorted(range(N), key=sims.__getitem__, reverse=True)[:K]
        if len(cache) % 50 == 0:
            print(f'  이웃 계산 중… {n_}/{len(words)}', flush=True)
    nb.extend(cache[key])
json.dump(cache, open(cache_path, 'w', encoding='utf-8'), ensure_ascii=False)

vec_bytes = array('b', [x for w in words for x in new[w]]).tobytes()
na_path = os.path.join(T, 'no_answer.txt')
no_answer = []
if os.path.exists(na_path):
    no_answer = sorted({l.strip() for l in open(na_path, encoding='utf-8')
                        if l.strip() and not l.startswith('#') and l.strip() in idx})
alias = json.load(open(os.path.join(T, 'alias.json'), encoding='utf-8')) if os.path.exists(os.path.join(T, 'alias.json')) else {}

out = {
    'words': words,
    'vec': base64.b64encode(vec_bytes).decode(),
    'nb': base64.b64encode(nb.tobytes()).decode(),  # little-endian uint16
    'noAnswer': no_answer,
    'alias': alias,
}
json.dump(out, open(os.path.join(D, 'extra.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print(f'추가 단어 {len(words)}개, 정답 제외 외래어 {len(no_answer)}개, 별칭 {len(alias)}개 → data/extra.json')
if dropped:
    print('기준 단어가 없어 빠진 단어:', ' '.join(dropped))
