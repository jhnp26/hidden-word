"""stdict parquet -> dict.tsv : key \t pos \t origin \t score \t syn(;) \t field \t definition"""
import sys, re, json
sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
sys.stdout.reconfigure(encoding='utf-8')
import pq

src, out = sys.argv[1], sys.argv[2]
KEYS = ['어휘', '구성 단위', '고유어 여부', '원어', '원어·어종', '어원', '발음', '활용', '품사', '공통 문형', '의미 문형',
        '공통 문법', '의미 문법', '뜻풀이', '용례', '범주', '전문 분야', '관련 어휘', '주표제어', '부표제어', '멀티미디어',
        '속담', '관용구', '검색용 이형태', '생물 분류군 정보']
SPLIT = re.compile(', (' + '|'.join(re.escape(k) for k in KEYS) + '): ')
norm = lambda s: re.sub(r'[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]', '', s.lower())

def parse(s):
    s = s[len('어휘: '):] if s.startswith('어휘: ') else s
    parts = SPLIT.split(s)
    d = {'어휘': parts[0]}
    for i in range(1, len(parts) - 1, 2):
        d[parts[i]] = parts[i + 1]
    return d

best = {}
n = kept = 0
for gi, res in pq.rows(src, {'text'}):
    for x in res['text']:
        n += 1
        d = parse(x.decode())
        if d.get('구성 단위') != '단어':
            continue
        pos = re.findall(r'「([^」]+)」', d.get('품사', ''))
        if not pos or all(p in ('어미', '접사', '조사') for p in pos):
            continue
        hw = d['어휘']
        m = re.match(r'^(.*?)\((\d+)\)$', hw)
        hno = int(m.group(2)) if m else 0
        if m: hw = m.group(1)
        if hw.startswith('-') or hw.endswith('-'):
            continue
        key = norm(hw)
        if len(key) < 1 or len(key) > 20:
            continue
        df = d.get('뜻풀이', '')
        senses = [t for t in re.split(r'\n', df) if t.strip()]
        clean = [re.sub(r'^(\[[^\]]*\])*(「\d+」)?', '', t).strip() for t in senses]
        clean = [c for c in clean if c]
        if not clean:
            continue
        syn = []
        rel = d.get('관련 어휘', '')
        for blk in re.findall(r'동의어\(\d+\)\s*:\s*([^\n]*)', rel):
            for it in blk.split(','):
                it = re.sub(r'「\d+」', '', it)
                it = re.sub(r'\([^)]*\)', '', it)
                it = re.sub(r'\d+', '', it).strip()
                if it: syn.append(norm(it))
        # 화살표·등호 정의(→ 달구다. / ‘X’의 잘못)는 대상 단어를 동의어로
        for c in clean[:1]:
            mm = re.match(r'^(→|=)\s*([^.「\s]+)', c)
            if mm: syn.insert(0, norm(re.sub(r'\d+', '', mm.group(2))))
        field = ' '.join(re.findall(r'『([^』]+)』', d.get('전문 분야', '')))
        sc = (2 if d.get('용례', '').strip() else 0) + (0 if field else 1) + 0.4 * min(len(clean), 5) - 0.05 * hno
        org = d.get('고유어 여부', '')
        pred = any(p in ('동사', '형용사') for p in pos)
        rec = (key, '/'.join(pos), org, round(sc, 2), ';'.join(s for s in syn if s), field,
               ' ‖ '.join(clean[:4]).replace('\t', ' '))
        best.setdefault(key, []).append(rec)
        kept += 1

with open(out, 'w', encoding='utf-8') as f:
    for key, recs in best.items():
        recs.sort(key=lambda r: -r[3])
        orgs = sorted({r[2] for r in recs})
        r = recs[0]
        # 정답 판정용: 동형어 전체 어종(하나라도 고유어/한자어면 정답 가능)
        f.write('\t'.join([r[0], r[1], '|'.join(orgs), str(r[3]), r[4], r[5], r[6]]) + '\n')
print(f'{n} rows, {kept} word entries, {len(best)} unique keys -> {out}')
