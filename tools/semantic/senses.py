"""stdict parquet -> senses.tsv : word \t homograph_no \t score \t definition (first 2 senses)
기본 사전(vocab.txt)에 있는 명사만, 동형어마다 한 줄. python senses.py stdict.parquet vocab.txt senses.tsv"""
import sys, re
sys.path.insert(0, 'C:/Users/User/Downloads/hidden-word/tools/bulk')
sys.stdout.reconfigure(encoding='utf-8')
import pq
src, vf, out = sys.argv[1:4]
V = set(open(vf, encoding='utf-8').read().split('\n'))
KEYS = ['어휘', '구성 단위', '고유어 여부', '원어', '원어·어종', '어원', '발음', '활용', '품사', '공통 문형', '의미 문형',
        '공통 문법', '의미 문법', '뜻풀이', '용례', '범주', '전문 분야', '관련 어휘', '주표제어', '부표제어', '멀티미디어',
        '속담', '관용구', '검색용 이형태', '생물 분류군 정보']
SPLIT = re.compile(', (' + '|'.join(re.escape(k) for k in KEYS) + '): ')
def parse(s):
    s = s[len('어휘: '):] if s.startswith('어휘: ') else s
    p = SPLIT.split(s); d = {'어휘': p[0]}
    for i in range(1, len(p) - 1, 2): d[p[i]] = p[i + 1]
    return d
rows = {}
for gi, res in pq.rows(src, {'text'}):
    for x in res['text']:
        d = parse(x.decode())
        if d.get('구성 단위') != '단어' or '명사' not in d.get('품사', ''): continue
        m = re.match(r'^(.*?)\((\d+)\)$', d['어휘']); hw = m.group(1) if m else d['어휘']; no = int(m.group(2)) if m else 0
        hw = re.sub(r'[\^\-]', '', hw)
        if hw not in V: continue
        senses = [re.sub(r'^(\[[^\]]*\])*(「\d+」)?', '', t).strip() for t in d.get('뜻풀이', '').split('\n')]
        senses = [s for s in senses if s and not s.startswith('→') and not s.startswith('=')]
        if not senses: continue
        field = d.get('전문 분야', '').strip()
        ex = d.get('용례', '').strip()
        # 일상어일수록 높게: 용례 있음, 전문 분야 없음, 뜻 갈래 많음, 동형어 번호 낮음
        sc = (2 if ex else 0) + 0.3 * min(len(senses), 5) - 0.05 * no
        rows.setdefault(hw, []).append((sc, no, ' '.join(senses[:2])[:160]))
n = 0
with open(out, 'w', encoding='utf-8') as f:
    for w, rs in rows.items():
        rs.sort(key=lambda r: -r[0])
        for sc, no, df in rs[:6]:
            f.write(f'{w}\t{no}\t{sc:.2f}\t{df}\n'); n += 1
print(len(rows), 'words', n, 'senses')
