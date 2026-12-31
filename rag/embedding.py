"""Local BGE CLS embeddings with ONNX int8; no cloud key or PyTorch required."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import numpy as np
from .config import ROOT, MODEL
from .io import write_json

# A pinned conversion of BAAI/bge-small-zh-v1.5. Downloads are kept in this project.
REVISION = '75c43b0'
MODEL_DIR = ROOT / 'models' / 'bge-small-zh-v1.5-onnx'
FILES = ['tokenizer.json', 'onnx/model_quantized.onnx']

def download():
    endpoint = os.getenv('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    hashes = {}
    for name in FILES:
        target = MODEL_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            url = f'{endpoint}/{MODEL}/resolve/{REVISION}/{name}'
            print(f'DOWNLOAD {name}', flush=True)
            tmp = target.with_suffix(target.suffix + '.part')
            with urllib.request.urlopen(url, timeout=90) as r, tmp.open('wb') as f:
                while block := r.read(1024*1024): f.write(block)
            tmp.replace(target)
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    write_json(MODEL_DIR / 'provenance.json', dict(repo=MODEL, revision=REVISION,
        format='ONNX dynamic int8', pooling='CLS', normalized=True, sha256=hashes))

class TokenizerAdapter:
    def __init__(self, tokenizer): self.inner = tokenizer
    def encode(self, text, add_special_tokens=True):
        return self.inner.encode(text, add_special_tokens=add_special_tokens).ids
    def __call__(self, text, add_special_tokens=False, **kwargs):
        e = self.inner.encode(text, add_special_tokens=add_special_tokens)
        return {'offset_mapping':e.offsets, 'input_ids':e.ids}

class Embedder:
    def __init__(self):
        download()
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tokenizer = TokenizerAdapter(Tokenizer.from_file(str(MODEL_DIR/'tokenizer.json')))
        self.tokenizer.inner.no_truncation()
        self.tokenizer.inner.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(MODEL_DIR/'onnx/model_quantized.onnx'),
            sess_options=opts, providers=['CPUExecutionProvider'])
        self.signature = f'{MODEL}@{REVISION}/int8/CLS/l2'

    def encode(self, texts, query=False, batch_size=16):
        out = []
        for start in range(0,len(texts),batch_size):
            batch = texts[start:start+batch_size]
            if query: batch = ['为这个句子生成表示以用于检索相关文章：'+t for t in batch]
            enc = [self.tokenizer.inner.encode(t) for t in batch]
            if max(len(e.ids) for e in enc) > 512:
                raise ValueError('输入超出512 tokens，请缩短问题或重新切块，禁止静默截断。')
            length = max(len(e.ids) for e in enc)
            ids = np.zeros((len(enc),length),dtype=np.int64)
            mask = np.zeros_like(ids)
            types = np.zeros_like(ids)
            for i,e in enumerate(enc):
                ids[i,:len(e.ids)] = e.ids
                mask[i,:len(e.ids)] = e.attention_mask
                types[i,:len(e.ids)] = e.type_ids
            available = {'input_ids':ids, 'attention_mask':mask, 'token_type_ids':types}
            output = self.session.run(None,{x.name:available[x.name] for x in self.session.get_inputs()})[0]
            vec = output[:,0,:] if output.ndim == 3 else output
            vec = vec.astype(np.float32)
            vec /= np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
            out.append(vec)
            if not query and (start//batch_size)%20 == 0:
                print(f'EMBED {min(start+batch_size,len(texts))}/{len(texts)}',flush=True)
        return np.concatenate(out) if out else np.empty((0,512),dtype=np.float32)
