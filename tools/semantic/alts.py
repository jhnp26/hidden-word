"""동형어의 다른 뜻 벡터 → data/alt.json
힌트가 '눈'(눈동자/하늘에서 내리는 눈)처럼 흔한 뜻이 여럿이면, 뜻마다 벡터를 하나씩 더 두고 채점 때 가장 잘 맞는 뜻을 쓴다.
build.py write 와 같은 섞기·같은 PCA 축을 다시 계산한다.  python alts.py .4 .1 .5"""
import sys, json, base64, numpy as np
sys.path.insert(0, __file__.replace('\\', '/').rsplit('/', 1)[0])
import build as B
a, b, c = map(float, sys.argv[1:4])
D, has = B.defvec()
X = B.combo(a, b, c, D); mu = X.mean(0)
U, s, Vt = np.linalg.svd(X - mu, full_matrices=False); W = Vt[:128].T
P = B.unit((X - mu) @ W)
# 저장된 vec.b64.txt와 같은 축인지 확인 (부호까지)
cur = np.frombuffer(base64.b64decode(open(B.HW + 'vec.b64.txt').read().strip()), dtype=np.int8).astype(np.float32).reshape(B.N, 128) / 127
sg = np.sign((cur * P).sum(0)); assert (np.abs((cur * P * sg).sum(1).mean()) > .95), 'PCA 축이 vec.b64.txt와 다름'
W = W * sg
rows = [l.split('\t') for l in open(B.M + 'senses.tsv', encoding='utf-8').read().split('\n') if l]
S = B.center(np.load(B.M + 'e5s_senses.npy'))
by = {}
for j, r in enumerate(rows): by.setdefault(B.I[r[0]], []).append((j, float(r[2])))
words, vecs = [], []
for i, ss in by.items():
    if i >= B.R or len(ss) < 2: continue                       # 자주 쓰는 명사만
    cand = [(j, p) for j, p in ss if p >= 1.8]                  # 용례가 있는 일상적인 뜻만
    if len(cand) < 2: continue
    main = P[i]; out = []
    for j, p in cand[:5]:
        x = B.unit(np.hstack([np.sqrt(.15) * B.O[i], np.sqrt(.05) * B.E[i], np.sqrt(.8) * S[j]]))  # 다른 뜻은 뜻풀이 위주
        v = B.unit((x - mu) @ W)
        if float(v @ main) < .93: out.append(v)                 # 대표 뜻과 충분히 다른 뜻만
    for v in out[:3]:
        words.append(B.V[i]); vecs.append(np.clip(np.round(v * 127), -127, 127).astype(np.int8))
q = np.array(vecs, np.int8)
json.dump({'w': words, 'vec': base64.b64encode(q.tobytes()).decode()}, open(B.HW + 'alt.json', 'w', encoding='utf-8'), ensure_ascii=False)
print(len(words), 'alt senses for', len(set(words)), 'words')
for w in ['눈', '배', '다리', '말', '밤', '차', '사과', '의사', '주사']:
    print(w, words.count(w))
