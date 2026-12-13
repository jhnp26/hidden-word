"""단어 목록을 multilingual-e5로 임베딩해 .npy로 저장.  python embed.py <model_dir> <words.txt> <out.npy> [prefix]"""
import sys, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

def load(md):
    tok = Tokenizer.from_file(md + '/tokenizer.json')
    tok.enable_padding(pad_id=1, pad_token='<pad>')
    tok.enable_truncation(32)
    so = ort.SessionOptions(); so.intra_op_num_threads = 0
    sess = ort.InferenceSession(md + '/model.onnx', so, providers=['CPUExecutionProvider'])
    return tok, sess

def embed(tok, sess, words, prefix='query: ', bs=256):
    names = {i.name for i in sess.get_inputs()}
    out = []
    for i in range(0, len(words), bs):
        enc = tok.encode_batch([prefix + w for w in words[i:i + bs]])
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        am = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {'input_ids': ids, 'attention_mask': am}
        if 'token_type_ids' in names: feed['token_type_ids'] = np.zeros_like(ids)
        h = sess.run(None, feed)[0]
        m = am[..., None].astype(np.float32)
        v = (h * m).sum(1) / m.sum(1)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        out.append(v.astype(np.float32))
        if i // bs % 20 == 0: print(i, len(words), file=sys.stderr, flush=True)
    return np.concatenate(out)

if __name__ == '__main__':
    md, wf, of = sys.argv[1:4]
    pre = sys.argv[4] if len(sys.argv) > 4 else 'query: '
    words = open(wf, encoding='utf-8').read().split('\n')
    tok, sess = load(md)
    np.save(of, embed(tok, sess, words, pre))
