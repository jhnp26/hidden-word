import sys, os, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
import bulkcore as bc

REPO, W = sys.argv[1], sys.argv[2]
vocab, X, NB, nrm, U, m = bc.load(REPO)
idx = {w: i for i, w in enumerate(vocab)}
S = bc.Scorer(vocab, X, NB, nrm); S.idx = idx
A = {}
for l in open(os.path.join(W, os.environ.get('AF', 'anchors.tsv')), encoding='utf-8'):
    k, src, a = l.rstrip('\n').split('\t'); A[k] = (src, bc.dec(a))
print('entries', len(A), 'dict', sum(1 for v in A.values() if v[0] == 'd'))

pairs = [('가수', '임영웅'), ('만화', '원피스'), ('게임', '스타크래프트'), ('바다', '해운대'), ('고양이', '러시안블루'), ('해적', '원피스'),
         ('음식', '가오리백숙'), ('가오리', '분어'), ('컴퓨터', '피시방'), ('축구', '맨체스터유나이티드'), ('경찰', '형사'), ('과일', '두리안'),
         ('영화', '기생충'), ('학교', '수행평가'), ('나무', '금벌하다'), ('바다', '해도'), ('지도', '해도'), ('대통령', '문재인'), ('가수', '아이유'),
         ('음악', '비틀즈'), ('우주', '스타워즈'), ('전쟁', '임진왜란'), ('왕', '세종대왕'), ('동물', '카피바라'), ('새', '펭귄'), ('겨울', '눈사람'),
         ('바다', '스카이'), ('학교', '스타크래프트'), ('사랑', '원피스'), ('음식', '임영웅'),
         ('가수', '윤하'), ('가수', '성시경'), ('가수', '박효신'), ('가수', '이효리'), ('영화', '타이타닉'), ('영화', '아바타'), ('영화', '스타워즈'),
         ('전쟁', '노르망디상륙작전'), ('전쟁', '베트남전쟁'), ('전쟁', '스탈린그라드전투'), ('왕', '루이14세'), ('왕', '헨리8세'), ('왕', '진시황'),
         ('동물', '쿼카'), ('동물', '오카피'), ('동물', '웜뱃'), ('병원', '슬기로운의사생활'), ('병원', '그레이아나토미'), ('게임', '오버워치'),
         ('게임', '디아블로'), ('만화', '진격의거인'), ('만화', '블리치'), ('축구', '리버풀'), ('과학', '상대성이론'), ('우주', '스타워즈'),
         ('물고기', '낚시꾼'), ('컴퓨터', '그래픽카드'), ('음식', '가오리백숙'), ('나무', '사과나무'), ('곤충', '고추잠자리'), ('범죄', '사기꾼'),
         ('배', '해적선'), ('불', '도깨비불'), ('꽃', '달맞이꽃'), ('경찰', '형사'), ('겨울', '눈썰매')]
R = random.Random(3)
HS = ['바다', '음식', '동물', '식물', '학교', '병원', '음악', '나무', '물고기', '옷', '집', '돈', '컴퓨터', '나라', '전쟁', '가수', '만화', '게임', '영화', '축구', '자동차', '왕']
HS = [h for h in HS if h in idx]
keys = list(A)
for alpha_d, alpha_n in ((0.8, 0.75),) if len(sys.argv) < 4 else [tuple(map(float, x.split(','))) for x in sys.argv[3:]]:
    al = {'d': alpha_d, 'n': alpha_n}
    print(f'\n=== alpha d={alpha_d} n={alpha_n}')
    got = []
    for h, w in pairs:
        if w in A and h in idx:
            src, a = A[w]
            v = bc.vec(w, a, U, m, al[src])
            sc = S.score(h, v); got.append(sc[0])
            print(f'  {h}-{w} [{src}] {sc[0]} cos {sc[1]} rk {sc[3]}  anchors: {" ".join(vocab[i] + str(q) for i, q in a[:7])}')
    print(f'  ** curated: n={len(got)} mean={sum(got) / len(got):.1f} >=80:{sum(g >= 80 for g in got)} <50:{sum(g < 50 for g in got)}')
    for src in 'dn':
        pos = []; neg = []
        ks = [k for k in keys if A[k][0] == src]
        R.shuffle(ks)
        for k in ks[:6000]:
            a = A[k][1]
            for h in HS:
                if any(i == idx[h] and q >= 25 for i, q in a[:3]): pos.append((h, k))
        pos = pos[:100]
        neg = [(R.choice(HS), R.choice(ks)) for _ in range(150)]
        for name, P in (('pos', pos), ('neg', neg)):
            sc = sorted(S.score(h, bc.vec(k, A[k][1], U, m, al[src]))[0] for h, k in P)
            q = lambda p: sc[int(p * (len(sc) - 1))]
            print(f'  [{src}] {name} n={len(sc)} p10={q(.1)} p25={q(.25)} med={q(.5)} p75={q(.75)} p90={q(.9)} >=95:{sum(s >= 95 for s in sc)} >=90:{sum(s >= 90 for s in sc)} >=80:{sum(s >= 80 for s in sc)}')
