"""Reproduce source collection without overwriting existing user reports."""
import sys
import urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rag.config import DATA,COMPANIES,URLS

folder=DATA/'pdf'
folder.mkdir(parents=True,exist_ok=True)
for company,code in COMPANIES.items():
    target=folder/f'{code}_{company}_2026半年报.pdf'
    if target.exists():
        print('SKIP',company);continue
    tmp=target.with_suffix('.part')
    try:
        with urllib.request.urlopen(URLS[company],timeout=90) as r:
            content=r.read()
        if b'%PDF-' not in content[:1024]:raise ValueError('不是PDF响应')
        tmp.write_bytes(content);tmp.replace(target)
        print('DOWNLOADED',company)
    except Exception as e:
        print('FAILED',company,type(e).__name__,'请打开rag/config.py中的参考网址人工下载。')
