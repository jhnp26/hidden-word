"""namuwiki parquet -> namu.tsv : key \t title \t full_len \t intro (qualifying lines joined by ' ⏎ ')"""
import sys, re, time
sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
sys.stdout.reconfigure(encoding='utf-8')
import pq

src, out = sys.argv[1], sys.argv[2]
norm = lambda s: re.sub(r'[^0-9a-z가-힣ㄱ-ㅎㅏ-ㅣ]', '', s.lower())
HANGUL = re.compile(r'[가-힣]')
t0 = time.time(); n = kept = 0
with open(out, 'w', encoding='utf-8') as f:
    for gi, res in pq.rows(src, {'title', 'text', 'namespace'}, trunc={'text': 6000}):
        for ti, tx, ns in zip(res['title'], res['text'], res['namespace']):
            n += 1
            if ns not in (b'', b'0', None) or ti is None or tx is None:
                continue
            title = ti.decode('utf-8', 'ignore')
            if '/' in title:
                continue
            base = re.sub(r'\s*\([^()]*\)\s*$', '', title).strip()
            key = norm(base)
            if not key or len(key) > 20:
                continue
            body, full = tx
            body = body.decode('utf-8', 'ignore')
            lines = []
            for ln in body.split('\n'):
                s = ln.strip()
                if len(s) < 12 or not HANGUL.search(s):
                    continue
                if s[0] in '"“\'‘「『<[(' or s.startswith('-') or s.startswith('출처'):
                    continue
                lines.append(s.replace('\t', ' '))
                if sum(len(x) for x in lines) > 1500:
                    break
            if not lines:
                continue
            paren = title != base
            f.write(f'{key}\t{title}\t{full}\t{int(paren)}\t{" ⏎ ".join(lines)[:1600]}\n')
            kept += 1
        if gi % 50 == 0:
            print(f'rg {gi} rows {n} kept {kept} {time.time() - t0:.0f}s', flush=True)
print(f'done {n} rows, kept {kept} -> {out} in {time.time() - t0:.0f}s')
