import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rag.config import ROOT, DATA, paths
from rag.extract import inventory, extract_report
from rag.io import write_json, write_jsonl

def extract_one(source):
    return extract_report(source,ROOT)

def main():
    p=argparse.ArgumentParser(description='核对PDF、提取、切块、建立本地双索引')
    p.add_argument('--source',default=str(DATA/'pdf'))
    p.add_argument('--pilot',action='store_true',help='只为贵州茅台建立独立验证库')
    p.add_argument('--extract-only',action='store_true')
    p.add_argument('--workers',type=int,choices=range(1,5),default=3,help='独立PDF提取进程数（1至4）')
    args=p.parse_args()
    sources=inventory(args.source)
    selected=[s for s in sources if s['company']=='贵州茅台'] if args.pilot else sources
    base,_=paths(args.pilot)
    pages=[]
    if len(selected)==1 or args.workers==1:
        for source in selected: pages.extend(extract_one(source))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for report_pages in pool.map(extract_one,selected): pages.extend(report_pages)
    summary=dict(companies=len(selected),pdf_pages=len(pages),
        tables=sum(len(p['tables']) for p in pages),
        warning_pages=[dict(company=p['company'],pdf_page=p['pdf_page'],warnings=p['warnings']) for p in pages if p['warnings']])
    write_json(base/'extraction_summary.json',summary)
    if args.extract_only:
        print(json.dumps(summary,ensure_ascii=False));return
    from rag.embedding import Embedder
    from rag.chunk import make_chunks
    from rag.retrieve import build_index
    embedder=Embedder()
    chunks=make_chunks(pages,embedder.tokenizer)
    write_jsonl(base/'chunks.jsonl',chunks)
    build_index(chunks,embedder,args.pilot)
    summary['chunks']=len(chunks)
    summary['max_tokens']=max(c['token_count'] for c in chunks)
    write_json(base/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__': main()
