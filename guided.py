import json, re, hashlib
from decimal import Decimal
from functools import lru_cache
from rag.config import ROOT, COMPANIES

@lru_cache(maxsize=16)
def read_pages(company):
    path = ROOT / 'data/extracted' / (COMPANIES[company]+'.jsonl')
    rows = (json.loads(line) for line in path.read_text('utf8').splitlines())
    return {row['pdf_page']: row for row in rows}

def collect(record, pages):
    evidence = []
    question = record['question']
    def add(page, text, task):
        assert text in page['raw_text']
        item = {k: page[k] for k in ('company','pdf_page','report_title','source_sha256','stock_code')}
        code = hashlib.sha256(text.encode()).hexdigest()[:10]
        evidence.append(dict(item, text=text, task=task, reference_id=len(evidence)+1,
                             chunk_id=f"{page['stock_code']}-p{page['pdf_page']}-{code}"))

    for company in record['targets']:
        report = pages[company]
        for n, page in sorted(report.items()):
            t = page['raw_text']
            if '风险' in question:
                start = re.search(r'(?m)^(?:\(一\)\s*可能面对的风险|十、公司面临的风险和应对措施)', t)
                if not start:
                    continue
                for j in range(n,n+3):
                    part = report[j]['raw_text']
                    if j == n:
                        part = part[start.start():]
                    end = re.search(r'(?m)^(?:\(二\)\s*其他披露事项|十一、|第四节)',part)
                    add(report[j],part[:end.start()] if end else part,'经营风险及披露的措施')
                    if end:
                        break
                if len(record['targets']) == 1:
                    for earlier in range(5,n):
                        body = report[earlier]['raw_text']
                        if '质量安全风险预警' in body or '环保设施' in body:
                            add(report[earlier],body,'经营措施补证')
                break
            elif re.search('归母净利润|营业收入|营收', question) and not re.search('毛利率|销售费用|现金流',question):
                if n<=10 and '归属于上市公司股东的净利' in t and '营业收入' in t and '上年同期' in t:
                    add(page,t,'营业收入与归母净利润同比')
                    break
            elif '毛利率' in question:
                previous = report.get(n-1,{}).get('raw_text','')
                if ('合并利润表' in previous[-250:] or '合并利润表' in t[:250]) and '营业成本' in t and '营业收入' in t:
                    if '合并利润表' not in t[:250]:
                        add(report[n-1],previous[previous.rindex('合并利润表'):],'表头和金额单位')
                    add(page,t,'合并收入与成本')
                    def amount(label):
                        match = re.search(label+r'\s+([\d,]+\.\d{2})',t)
                        if not match:
                            raise ValueError('金额格式不适合自动计算')
                        value = match[1]
                        return Decimal(value.replace(',',''))
                    try:
                        revenue = amount('营业收入')
                        cost = amount('营业成本')
                    except ValueError:
                        break
                    if revenue:
                        record.setdefault('calculations', []).append(f'{company} 合并口径 (1－{cost}/{revenue})×100% = {(1-cost/revenue)*100:.2f}%')
                    break
            elif '销售费用' in question:
                if re.search(r'销售费用\s+[\d,]+\.\d+', t) and '上年同期' in t:
                    add(page,t,'销售费用及变动比例')
                    break
            elif '现金流' in question:
                if '经营活动产生的现金' in t and '上年同期' in t and n<25:
                    add(page,t,'现金流及变动原因' if '变动原因' in t else '经营现金流同比')
                    if '变动原因' in t:
                        break
    return evidence


def supplement(result):
    pages = {name:read_pages(name) for name in result['targets']}
    extra = collect(result,pages)
    if not extra:
        return
    for item in extra:
        page = pages[item['company']][item['pdf_page']]
        item['source_file'] = page['source_file']
    # Keep hybrid matches on other pages for follow-up questions.
    seen = {(e['company'],e['pdf_page']) for e in extra}
    for name in result['targets']:
        other = [e for e in result['evidence'] if e['company']==name and
                 (name,e['pdf_page']) not in seen]
        limit = 1 if any(e['company']==name for e in extra) else len(other)
        extra.extend(other[:limit])
    for i,item in enumerate(extra,1):
        item['reference_id']=i
    result['evidence']=extra
    result['method']='guided'
    for row in result['coverage']:
        row['retrieved_chunks']=sum(e['company']==row['company'] for e in extra)
        if row['retrieved_chunks']:
            row['status']='已取得候选原文，需核对内容'
