"""Minimal pure-python parquet reader (thrift compact + snappy) for string columns."""
import struct, sys

class R:
    def __init__(s, b, p=0): s.b = b; s.p = p
    def byte(s):
        v = s.b[s.p]; s.p += 1; return v
    def varint(s):
        sh = 0; r = 0
        while True:
            x = s.b[s.p]; s.p += 1
            r |= (x & 0x7f) << sh
            if x < 0x80: return r
            sh += 7
    def zz(s):
        v = s.varint(); return (v >> 1) ^ -(v & 1)
    def val(s, t):
        if t == 1: return True
        if t == 2: return False
        if t == 3: v = s.b[s.p]; s.p += 1; return v
        if t in (4, 5, 6): return s.zz()
        if t == 7: v = struct.unpack_from('<d', s.b, s.p)[0]; s.p += 8; return v
        if t == 8:
            n = s.varint(); v = bytes(s.b[s.p:s.p + n]); s.p += n; return v
        if t in (9, 10):
            h = s.byte(); n = h >> 4; et = h & 15
            if n == 15: n = s.varint()
            out = []
            for _ in range(n):
                if et in (1, 2): out.append(s.byte() == 1)
                else: out.append(s.val(et))
            return out
        if t == 11:
            n = s.varint()
            if n == 0: return {}
            h = s.byte(); kt, vt = h >> 4, h & 15
            return {s.val(kt): s.val(vt) for _ in range(n)}
        if t == 12: return s.struct()
        raise ValueError('type %d' % t)
    def struct(s):
        d = {}; last = 0
        while True:
            h = s.byte()
            if h == 0: return d
            t = h & 15; dl = h >> 4
            fid = last + dl if dl else s.zz()
            last = fid
            d[fid] = s.val(t)


def snappy(b):
    r = R(b); n = r.varint(); p = r.p
    out = bytearray(); L = len(b)
    while p < L:
        tag = b[p]; p += 1; t = tag & 3
        if t == 0:
            ln = tag >> 2
            if ln >= 60:
                nb = ln - 59; ln = int.from_bytes(b[p:p + nb], 'little'); p += nb
            ln += 1
            out += b[p:p + ln]; p += ln
            continue
        if t == 1:
            ln = ((tag >> 2) & 7) + 4; off = ((tag >> 5) << 8) | b[p]; p += 1
        elif t == 2:
            ln = (tag >> 2) + 1; off = b[p] | (b[p + 1] << 8); p += 2
        else:
            ln = (tag >> 2) + 1; off = int.from_bytes(b[p:p + 4], 'little'); p += 4
        st = len(out) - off
        if off >= ln:
            out += out[st:st + ln]
        else:
            while ln > 0:
                c = min(ln, off); out += out[st:st + c]; ln -= c; off += c  # pattern doubles
    assert len(out) == n, (len(out), n)
    return bytes(out)


def footer(path):
    with open(path, 'rb') as f:
        f.seek(-8, 2); t = f.read(8)
        assert t[4:] == b'PAR1'
        n = struct.unpack('<I', t[:4])[0]
        f.seek(-8 - n, 2)
        return R(f.read(n)).struct()


def decomp(codec, b, usize):
    import zlib
    if codec == 0: return b
    if codec == 1: return snappy(b)
    if codec == 2: return zlib.decompress(b, 47)
    raise ValueError('codec %d' % codec)


def hybrid(b, p, end, bw, count):
    """RLE/bit-packed hybrid -> list of ints"""
    out = []; nb = (bw + 7) // 8; mask = (1 << bw) - 1
    while len(out) < count and p < end:
        h = 0; sh = 0
        while True:
            x = b[p]; p += 1; h |= (x & 0x7f) << sh
            if x < 0x80: break
            sh += 7
        if h & 1:
            g = h >> 1; nbytes = g * bw
            v = int.from_bytes(b[p:p + nbytes], 'little'); p += nbytes
            if bw == 0:
                out.extend([0] * (g * 8))
            else:
                for i in range(g * 8):
                    out.append((v >> (i * bw)) & mask)
        else:
            v = int.from_bytes(b[p:p + nb], 'little') if nb else 0; p += nb
            out.extend([v] * (h >> 1))
    return out[:count]


def plain_strings(b, p, n, trunc=None):
    out = []
    for _ in range(n):
        ln = int.from_bytes(b[p:p + 4], 'little'); p += 4
        out.append(b[p:p + ln] if trunc is None else (b[p:p + min(ln, trunc)], ln)); p += ln
    return out, p


def read_column(f, md, trunc=None):
    """optional flat BYTE_ARRAY column chunk -> list of bytes|None"""
    codec = md[4]; nvals = md[5]
    start = min(md[11], md[9]) if md.get(11) else md[9]
    f.seek(start); raw = f.read(md[7])
    p = 0; out = []; dic = None
    while len(out) < nvals and p < len(raw):
        r = R(raw, p); ph = r.struct(); p = r.p
        typ, usz, csz = ph[1], ph[2], ph[3]
        body = raw[p:p + csz]; p += csz
        if typ == 2:
            data = decomp(codec, body, usz)
            dic, _ = plain_strings(data, 0, ph[7][1], trunc)
            continue
        if typ == 0:
            dh = ph[5]; n = dh[1]; enc = dh[2]
            data = decomp(codec, body, usz)
            q = 0
            dl = int.from_bytes(data[0:4], 'little'); q = 4
            defs = hybrid(data, q, q + dl, 1, n); q += dl
        elif typ == 3:
            dh = ph[8]; n = dh[1]; enc = dh[4]; dlen = dh[5]; rlen = dh[6]
            lv = body[:rlen + dlen]
            defs = hybrid(lv, rlen, rlen + dlen, 1, n)
            rest = body[rlen + dlen:]
            data = decomp(codec, rest, usz - rlen - dlen) if dh.get(7, True) else rest
            q = 0
        else:
            continue
        nn = sum(defs)
        if enc == 0:
            vals, _ = plain_strings(data, q, nn, trunc)
        elif enc in (2, 8):
            bw = data[q]; q += 1
            ids = hybrid(data, q, len(data), bw, nn)
            vals = [dic[i] for i in ids]
        else:
            raise ValueError('enc %d' % enc)
        it = iter(vals)
        out.extend(next(it) if d else None for d in defs)
    return out


def rows(path, cols, trunc=None, rg_from=0, rg_to=None):
    """yield (row_group_index, {col: [values]})"""
    m = footer(path)
    with open(path, 'rb') as f:
        for gi, rg in enumerate(m[4][rg_from:rg_to], rg_from):
            res = {}
            for cc in rg[1]:
                md = cc[3]; name = md[3][0].decode()
                if name in cols:
                    res[name] = read_column(f, md, (trunc or {}).get(name))
            yield gi, res


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    m = footer(sys.argv[1])
    print('num_rows', m.get(3), 'row_groups', len(m[4]), 'created_by', m.get(6))
    for se in m[2]:
        print('  schema', se.get(4), 'type', se.get(1), 'conv', se.get(6), 'rep', se.get(3))
    codecs = {}
    for rg in m[4][:3]:
        print('rg rows', rg[3], 'bytes', rg[2])
        for cc in rg[1]:
            md = cc[3]
            print('   col', md[3], 'codec', md[4], 'enc', md[2], 'comp', md[7], 'uncomp', md[6], 'dpo', md[9], 'dico', md.get(11))
    tot = {}
    for rg in m[4]:
        for cc in rg[1]:
            md = cc[3]; k = md[3][0].decode()
            a = tot.setdefault(k, [0, 0]); a[0] += md[7]; a[1] += md[6]
    print('totals', tot)
