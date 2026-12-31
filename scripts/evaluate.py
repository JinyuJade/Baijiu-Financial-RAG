"""Real retrieval traces; blank human scores are deliberately not fabricated."""
import argparse
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rag.config import ROOT
from rag.retrieve import Retriever
from rag.answer import generate, save_run

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--generate',action='store_true',help='显式启用付费模型请求')
    p.add_argument('--methods',nargs='+',default=['hybrid'],choices=['hybrid','bm25','vector'])
    args=p.parse_args()
    questions=json.loads((ROOT/'evaluation/questions.json').read_text(encoding='utf-8'))
    retriever=Retriever()
    rows=[]
    for q in questions:
        for method in args.methods:
            result=retriever.search(q['question'],companies=q['companies'],method=method)
            generated,error=None,None
            if args.generate:
                try: generated=generate(result)
                except (ValueError,RuntimeError) as exc: error=str(exc)
            record,path=save_run(result,generated,error,ROOT/'evaluation/runs')
            rows.append(dict(question_id=q['id'],question=q['question'],method=method,
                reference_answer='',reference_pages='',expected_chunk_ids='',
                retrieved_chunk_ids=';'.join(x['chunk_id'] for x in result['evidence']),
                answer=generated['answer'] if generated else '',
                generation_status='generated' if generated else ('error' if error else 'not_requested'),
                human_grade='',citation_supported='',error_category='',notes='',
                log_file=path.relative_to(ROOT).as_posix()))
            print(q['id'],method,len(result['evidence']),flush=True)
    target=ROOT/'evaluation'/('generated_review.csv' if args.generate else 'retrieval_review.csv')
    # Existing human review files are never overwritten.
    if target.exists():
        from datetime import datetime
        target=target.with_stem(target.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(str(target))

if __name__=='__main__':main()
