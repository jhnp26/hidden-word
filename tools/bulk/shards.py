import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding='utf-8')
import bulkcore as bc

REPO, W = sys.argv[1], sys.argv[2]
out = os.path.join(REPO, 'data', 'bulk')
os.makedirs(out, exist_ok=True)
sh = collections.defaultdict(list)
n = 0
for l in open(os.path.join(W, 'anchors.tsv'), encoding='utf-8'):
    k = l.split('\t', 1)[0]
    sh[bc.fnv(k) % bc.NS].append(l if l.endswith('\n') else l + '\n'); n += 1
tot = 0
for i in range(bc.NS):
    p = os.path.join(out, f'{i:03x}.txt')
    with open(p, 'w', encoding='utf-8', newline='\n') as f:
        f.writelines(sorted(sh.get(i, [])))
    tot += os.path.getsize(p)
print(f'{n} words -> {bc.NS} shards, {tot / 1e6:.1f} MB, avg {tot / bc.NS / 1e3:.0f} KB')
