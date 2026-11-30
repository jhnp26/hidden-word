"""dict.tsv + namu.tsv -> anchors.tsv (key \t src \t enc_anchors)"""
import sys, re, math, json, os, collections, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
import bulkcore as bc

REPO, W = sys.argv[1], sys.argv[2]
vocab = open(os.path.join(REPO, 'data', 'vocab.txt'), encoding='utf-8').read().split('\n')
idx = {w: i for i, w in enumerate(vocab)}
norm = lambda s: re.sub(r'[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]', '', s.lower())

# 이미 있는 말(기본 사전·직접 추가한 말·별칭)은 건너뜀
skip = set(vocab)
for l in open(os.path.join(REPO, 'tools', 'extra_words.txt'), encoding='utf-8'):
    l = l.strip()
    if l and not l.startswith('#'): skip.add(norm(l.split('|')[0]))
skip |= {norm(k) for k in json.load(open(os.path.join(REPO, 'tools', 'alias.json'), encoding='utf-8'))}

STOP = set('''말 이르 이르다 하나 따위 것 수 등 때 일 가지 정도 이 을 를 의 한 가 은 는 도 만 와 과 로 에 뜻 경우 부분 이름 종류 중 후 전 위
아래 앞 뒤 속 안 밖 곳 데 바 점 측 편 쪽 번 개 명 년 월 시 분 초 이후 이전 당시 현재 처음 자신 그 이것 그것 무엇 여러 모든 다른 각 및 또는
또 더 매우 가장 같은 통틀어 나타냄 이용 사용 관련 대한 위한 통해 때문 자기 제 저 우리 너 나 그녀 그들 사실 정말 진짜 이상 이하 대부분 일부 경우
기준 다음 이번 해당 본 동 상 하 내 외 간 대 소 차 회 장 권 호 화 식 적 성 자 인 원 용 물 판 형 계 급 선 선수 문서 항목 참고 참조 설명 내용 문단
약간 이때 이제 방금 각각 구분 도합 이쪽 저쪽 그쪽 이명 요즘 최근 나름 대충 여기 저기 거기 하루하루 영어 일본어 중국어 한자 독일어 프랑스어 러시아어 스페인어 이탈리아어 라틴어 그리스어 원어 영문 약칭 정식 명칭 본명 이력 수상 등재 주요 기록 목록 둘러보기 틀 위해 인해 시작 위치 모습 존재 거의 자체 가능 실제 이유 물론 지금 총 최초 그대로 의미 일반 대신 마지막 정도 상황 부분 경우 작품 작중 등장 대표 이야기 주로 가장 함께 매우 이후 직접 역시 다시 처음 원래 바로 나중 항상 모두 하지만 그러나 또한 특히 결국 이미 아직 단지 오히려'''.split())
# 물/판/선수/작품/등장 등은 너무 흔해서 뺐지만 '물'은 사전 정의에서 중요할 수 있어 아래 ONE에서 다시 허용
ONE = set('집 꽃 물 불 밤 산 강 길 빵 옷 눈 손 발 돌 왕 술 밥 떡 책 별 땅 숲 섬 춤 털 뼈 피 꿈 맛 닭 쥐 곰 벌 굴 콩 팥 쌀 칼 총 활 탑 철 옥 약 빛 색 땀 힘 몸 귀 코 입 팔 낮 봄 숨 잠 값 돈 글 벽 창 잎 뿔 쇠 흙 늪 샘 소 배 해 달 비 바다'.split())
STOP -= {'물'}
JOSA = sorted(('에서부터 으로부터 에게서 한테서 이라고 이라는 이에요 입니다 에서 에게 한테 께서 으로써 으로서 으로 로써 로서 이랑 하고 처럼 '
               '보다 까지 부터 마다 조차 밖에 이나 이든 이고 이다 이며 이자 이야 예요 이었다 였다 이던 였던 이었던 들이 들은 들을 들의 들도 '
               '들과 들에 들로 들 을 를 이 가 은 는 의 에 로 와 과 도 만 랑 야 께 인').split(), key=len, reverse=True)
PRED = re.compile(r'^(.+?)(하다|하고|하여|하며|하는|하던|하게|하지|한다|했다|해서|해야|해|한|할|함|되다|되어|되는|되고|되며|된|될|됨|'
                  r'시키다|시키는|시킨|스럽다|스러운|스럽게|롭다|로운|롭게|답다|다운|적인|적으로|적|화된|화하는|화)$')
TOK = re.compile(r'[0-9A-Za-z가-힣]+')
NBASE = len(vocab)


def ok(i, t):
    if i is None or i >= NBASE: return None
    w = vocab[i]
    if w in STOP: return None
    if len(w) == 1 and w not in ONE: return None
    return i


JL = sorted({len(j) for j in JOSA}, reverse=True); JS = set(JOSA)
_memo = {}


def word_id(t):
    r = _memo.get(t, -1)
    if r != -1: return r
    r = _word_id(t); _memo[t] = r
    return r


def _word_id(t):
    i = ok(idx.get(t), t)
    if i is not None: return i
    if t in STOP: return None
    for L in JL:
        if len(t) > L and t[-L:] in JS:
            u = t[:-L]
            i = ok(idx.get(u), t)
            if i is not None: return i
            for L2 in JL:
                if len(u) > L2 + 1 and u[-L2:] in JS:
                    i = ok(idx.get(u[:-L2]), t)
                    if i is not None: return i
    m = PRED.match(t)
    if m:
        i = ok(idx.get(m.group(1)), t)
        if i is not None: return i
    return None


def tokens(text):
    out = []
    for t in TOK.findall(text):
        i = word_id(t.lower() if t.isascii() else t)
        if i is not None: out.append(i)
    return out


def finish(items):
    agg = collections.defaultdict(float)
    for i, w in items: agg[i] += w
    top = sorted(agg.items(), key=lambda x: -x[1])[:bc.TOPA]
    if not top: return None
    mx = top[0][1]
    res = [(i, max(1, round(35 * w / mx))) for i, w in top if 35 * w / mx >= 0.5]
    return res


import numpy as np
_, _, _, _, UV, _ = bc.load(REPO)
IDFP = float(os.environ.get('IDFP', '0.6'))


def centroid(items):
    c = np.zeros(bc.DIM)
    for i, w in items: c += w * UV[i]
    n = math.sqrt(c @ c)
    return c / n if n else c


def parts(key):
    """사전 합성어: 앞·뒤로 기본 사전 단어가 붙어 있으면 (낚시+꾼, 가오리+백숙)"""
    pre = suf = None
    for L in range(len(key) - 1, 1, -1):
        if ok(idx.get(key[:L]), key) is not None: pre = idx[key[:L]]; break
    for L in range(len(key) - 1, 1, -1):
        if ok(idx.get(key[-L:]), key) is not None: suf = idx[key[-L:]]; break
    return pre, suf


t0 = time.time()
# ── 표준국어대사전 ──
drows = [l.rstrip('\n').split('\t') for l in open(os.path.join(W, 'dict.tsv'), encoding='utf-8')]
dsc = {r[0]: float(r[3]) for r in drows}
dtok = {}
df = collections.Counter()
for r in drows:
    senses = r[6].split(' ‖ ')[:3]
    tk = [tokens(s) for s in senses]
    dtok[r[0]] = tk
    df.update({i for t in tk for i in t})
ND = len(drows)
didf = lambda i: (math.log((ND + 1) / (df[i] + 1)) + 0.5) ** IDFP
print('dict tokenized', round(time.time() - t0), 's', flush=True)

out = {}
syn_later = []
nsyn_drop = 0
for r in drows:
    key = r[0]
    if key in skip: continue
    items = []
    for k, tk in enumerate(dtok[key]):
        for p, i in enumerate(tk):
            items.append((i, didf(i) * (0.55 ** k) / (1 + 0.12 * p)))
    mx = max([w for _, w in items] or [1.0])
    if len(key) >= 3:
        pre, suf = parts(key)
        if pre is not None: items.append((pre, 0.7 * mx))
        if suf is not None and suf != pre: items.append((suf, 0.5 * mx))
    cen = centroid(items) if items else None
    syns = [s for s in r[4].split(';') if s]
    for s in syns:
        if s in idx and idx[s] < NBASE:
            # 동의어가 기본 사전의 다른 뜻 동형어일 수 있음(조인 釣人 ≠ 조인 調印): 뜻풀이와 방향이 맞을 때만
            if cen is None or float(UV[idx[s]] @ cen) >= 0.25:
                items.append((idx[s], 3 * mx))
            else:
                nsyn_drop += 1
    for f in r[5].split():
        if f in idx and idx[f] < NBASE:
            items.append((idx[f], 0.6 * didf(idx[f])))
    a = finish(items)
    if a: out[key] = ('d', a)
    if syns and not any(s in idx for s in syns): syn_later.append((key, syns, items))
for key, syns, items in syn_later:
    mx = max([w for _, w in items] or [1.0])
    extra = []
    for s in syns:
        if s in out and out[s][0] == 'd':
            for i, q in out[s][1]: extra.append((i, 2 * mx * q / 35))
    if extra:
        a = finish(items + extra)
        if a: out[key] = ('d', a)
nd = len(out)
print('dict words', nd, 'synonyms dropped', nsyn_drop, round(time.time() - t0), 's', flush=True)

# ── 나무위키 ──
BOIL = re.compile(r'(수상·수훈|여론조사 선정|주요 기록|이력 및 기록|문서 참조|문서를 참고|둘러보기|틀$|목록$)')
DEF = re.compile(r'(이다|이며|였다|이었다|한다|했다|된다|있다|이다\))\.?$|[가-힣]\.$')
SPEECH = re.compile(r'(여러분|제군|나는 |우리는 |너희|당신|하라[.!]|하자[.!])')
FAC = lambda s: 2.0 if s >= 3 else 1.6 if s == 2 else 1.0 if s == 1 else 0.6 if s == 0 else 0.12


def pick_lines(key, intro):
    L = [x.strip() for x in intro.split(' ⏎ ')]
    res = []
    for k, x in enumerate(L):
        if BOIL.search(x): continue
        s = 0
        nx = norm(x)
        if key in nx[:len(key) + 25]: s += 2                     # 'X는 ...이다' 꼴 정의문
        if DEF.search(x): s += 1
        elif len(x) > 40: s -= 2                                   # 문장이 아닌 나열(지휘관 이름, 정보 상자)
        if SPEECH.search(x) or re.search(r'[?!]["”’)]?$', x): s -= 3
        if x.startswith(('―', '—', '-', '–')): s -= 5
        if k + 1 < len(L) and L[k + 1].startswith(('―', '—', '–')): s -= 4  # 인용문 + 출처 줄
        res.append((k, s, x))
    good = sorted(res, key=lambda r: (-min(r[1], 3), r[0]))
    keep, n = [], 0
    for k, s, x in good:
        if n > 550: break
        keep.append((k, s, x)); n += len(x)
    keep.sort()
    return [(s, x) for k, s, x in keep]


best = {}
for l in open(os.path.join(W, 'namu.tsv'), encoding='utf-8'):
    r = l.rstrip('\n').split('\t')
    if len(r) < 5: continue
    key, title, full, paren, intro = r[0], r[1], int(r[2]), r[3] == '1', r[4]
    if key in skip: continue
    # 국어사전과 겹치면 사전 우선. 단 사전 쪽이 용례도 없는 드문 말이고 나무위키 문서가 크면 나무위키(윤하)
    if key in out and not (dsc.get(key, 9) < 2 and not paren and full >= 5000): continue
    cur = best.get(key)
    rank = (0 if paren else 1, full)
    if cur is None or rank > cur[0]:
        best[key] = (rank, pick_lines(key, intro))
print('namu candidate keys', len(best), round(time.time() - t0), 's', flush=True)
ntok = {}
df = collections.Counter()
for key, (rank, lines) in best.items():
    tk = [(s, tokens(x)) for s, x in lines]
    ntok[key] = tk
    df.update({i for _, t in tk for i in t})
NN = len(best)
nidf = lambda i: (math.log((NN + 1) / (df[i] + 1)) + 0.5) ** IDFP
print('namu tokenized', round(time.time() - t0), 's', flush=True)
nn = 0
for key, tk in ntok.items():
    items = []; p = 0
    for k, (s, t) in enumerate(tk):
        for i in t:
            items.append((i, nidf(i) * FAC(s) * (0.8 ** k) / (1 + 0.04 * p))); p += 1
    if len({i for i, _ in items}) < 2: continue
    a = finish(items)
    if a: out[key] = ('n', a); nn += 1
print('namu words', nn, 'total', len(out), round(time.time() - t0), 's')
with open(os.path.join(W, os.environ.get('OUT', 'anchors.tsv')), 'w', encoding='utf-8') as f:
    for key, (src, a) in out.items():
        f.write(f'{key}\t{src}\t{bc.enc(a)}\n')
