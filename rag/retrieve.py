import hashlib
import json
import re
import numpy as np
import jieba
from rank_bm25 import BM25Okapi
from .config import ROOT, COMPANIES, paths
from .io import read_jsonl, write_json
from .embedding import Embedder

FINANCIAL_TERMS=['营业收入','营业总收入','营业成本','销售费用','归母净利润','净利润','经营活动','现金流量净额','经营风险','上年同期','本报告期','增减']
for word in FINANCIAL_TERMS: jieba.add_word(word,freq=100000)
STOP={'的','了','和','与','是','有','在','及','或','请','分别','多少','如何','哪些','什么','这些','公司','年','上半年','半年度','2026','2025','变化'}

def terms(text):
    return [x.lower() for x in jieba.lcut(text) if x.strip() and x not in STOP and re.search(r'[\w\u4e00-\u9fff]',x)]

def corpus_hash(chunks):
    return hashlib.sha256('\n'.join(c['chunk_id'] for c in chunks).encode()).hexdigest()

def build_index(chunks, embedder, pilot=False):
    _, folder = paths(pilot)
    folder.mkdir(parents=True,exist_ok=True)
    vectors = embedder.encode([c['embedding_text'] for c in chunks])
    np.save(folder/'vectors.npy', vectors, allow_pickle=False)
    tokens = [terms(c['embedding_text']) for c in chunks]
    write_json(folder/'tokens.json', tokens)
    write_json(folder/'manifest.json',dict(corpus_sha256=corpus_hash(chunks),
        embedding=embedder.signature, count=len(chunks), dimensions=int(vectors.shape[1]),
        chunk_max_tokens=max(c['token_count'] for c in chunks), rrf_constant=60,
        retrieval_version=3,financial_terms=FINANCIAL_TERMS,stopwords=sorted(STOP)))

class Retriever:
    def __init__(self,pilot=False):
        base, folder = paths(pilot)
        self.chunks = read_jsonl(base/'chunks.jsonl')
        self.manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['corpus_sha256'] != corpus_hash(self.chunks):
            raise ValueError('文本块与索引不一致，请重新运行prepare。')
        self.embedder = Embedder()
        if self.manifest['embedding'] != self.embedder.signature:
            raise ValueError('向量模型与索引不一致。')
        self.vectors = np.load(folder/'vectors.npy',allow_pickle=False)
        self.tokens = json.loads((folder/'tokens.json').read_text(encoding='utf-8'))
        if len(self.vectors) != len(self.chunks) or len(self.tokens) != len(self.chunks):
            raise ValueError('索引长度不一致。')
        self.companies = [c for c in COMPANIES if any(x['company']==c for x in self.chunks)]
        self.by_company = {c:np.array([i for i,x in enumerate(self.chunks) if x['company']==c]) for c in self.companies}
        # Company-local BM25 statistics support balanced cross-company retrieval.
        self.bm25 = {c:BM25Okapi([self.tokens[i] for i in indices]) for c,indices in self.by_company.items()}

    def search(self,question,companies=None,per_company=4,top_k=12,method='hybrid'):
        if not question.strip(): raise ValueError('请输入问题。')
        if method not in ['hybrid','vector','bm25']: raise ValueError('未知检索方式。')
        named = [c for c in self.companies if c in question]
        targets = list(dict.fromkeys(companies)) if companies is not None else (named or self.companies)
        if not targets: raise ValueError('至少选择一家公司。')
        if any(c not in self.by_company for c in targets): raise ValueError('公司不在知识库中。')
        # Strip company names from semantic query: partition already enforces the company.
        query = question
        for c in self.companies: query = query.replace(c,'')
        query=re.sub(r'2026\s*年\s*(?:上半年|半年度)?','',query)
        query=query.replace('归母净利润','归属于上市公司股东的净利润')
        if method=='hybrid' and re.search('原因|为什么|为何|解释',query): top_k=max(top_k,30)
        lexical_query=query+' 本报告期 上年同期 增减' if '同比' in query else query
        qterms = terms(lexical_query)
        qvec = self.embedder.encode([query],query=True)[0] if method != 'bm25' else None
        selected, coverage, routes = [], [], {}
        for company in targets:
            ids = self.by_company[company]
            dense = self.vectors[ids] @ qvec if qvec is not None else np.zeros(len(ids))
            sparse = self.bm25[company].get_scores(qterms)
            dorder = np.argsort(-dense,kind='stable')[:top_k] if method != 'bm25' else []
            border = [int(x) for x in np.argsort(-sparse,kind='stable') if sparse[x]>0][:top_k] if method != 'vector' else []
            combined = {}
            for route, order in [('vector',dorder),('bm25',border)]:
                for rank, local in enumerate(order,1):
                    idx = int(ids[local]); item = combined.setdefault(idx,{'score':0.,'vector_rank':None,'bm25_rank':None})
                    item['score'] += 1/(60+rank)
                    item[route+'_rank'] = rank
            # Explanation questions need narrative causes, often beside numeric tables.
            # Keep this explicit heuristic in the trace; it is not an accuracy score.
            for idx,item in combined.items():
                item['rrf_score']=item['score']
                narrative=self.chunks[idx]['content_type']=='text' and re.search('主要是|原因|由于|导致',self.chunks[idx]['text'])
                item['intent_multiplier']=1.25 if method=='hybrid' and re.search('原因|为什么|为何|解释',query) and narrative else 1.0
                item['score']*=item['intent_multiplier']
            ordered = sorted(combined,key=lambda idx:(-combined[idx]['score'],self.chunks[idx]['chunk_id']))
            routes[company] = dict(vector=[self.chunks[int(ids[i])]['chunk_id'] for i in dorder],
                bm25=[self.chunks[int(ids[i])]['chunk_id'] for i in border])
            for idx in ordered[:per_company]:
                local = int(np.searchsorted(ids,idx))
                selected.append(self.chunks[idx] | combined[idx] | dict(
                    vector_score=float(dense[local]) if qvec is not None else None,
                    bm25_score=float(sparse[local]), reference_id=len(selected)+1))
            coverage.append(dict(company=company,retrieved_chunks=min(len(ordered),per_company),
                status='已召回候选证据，仍需核对是否足以回答' if ordered else '未召回证据'))
        return dict(question=question,targets=targets,method=method,top_k=top_k,
            search_query=query,
            lexical_query=lexical_query,
            retrieval_config=dict(version=3,rrf_constant=60,reason_prose_multiplier=1.25,financial_terms=FINANCIAL_TERMS,stopwords=sorted(STOP)),
            per_company=per_company,coverage=coverage,evidence=selected,routes=routes,
            index_manifest=self.manifest)
