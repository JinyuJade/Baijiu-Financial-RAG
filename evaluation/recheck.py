"""从原项目根目录运行，默认仅取证，加 --generate 复测六题。"""
import json, re, sys, hashlib
from pathlib import Path
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor

out = Path(__file__).resolve().parent
dest = out / '第二轮'
dest.mkdir(exist_ok=True)
pages = {}
for path in Path('data/extracted').glob('*.jsonl'):
    for line in path.read_text('utf8').splitlines():
        p = json.loads(line)
        pages.setdefault(p['company'], {})[p['pdf_page']] = p

def collect(record):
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
            elif '归母净利润' in question:
                if n<=10 and '归属于上市公司股东的净利' in t and '营业收入' in t and '上年同期' in t:
                    add(page,t,'营业收入与归母净利润同比')
                    break
            elif '毛利率' in question:
                previous = report.get(n-1,{}).get('raw_text','')
                if '合并利润表' in previous[-250:] and '营业成本' in t and '营业收入' in t:
                    add(report[n-1],previous[previous.rindex('合并利润表'):],'表头和金额单位')
                    add(page,t,'合并收入与成本')
                    def amount(label):
                        value = re.search(label+r'\s+([\d,]+\.\d{2})',t)[1]
                        return Decimal(value.replace(',',''))
                    revenue = amount('营业收入')
                    cost = amount('营业成本')
                    record['calculation'] = f'用合并利润表本期值计算，(1－{cost}/{revenue})×100% = {(1-cost/revenue)*100:.2f}%'
                    break
            elif '销售费用' in question:
                if '销售费用' in t and '上年同期' in t and '变动比' in t:
                    add(page,t,'销售费用及变动比例')
                    break
            elif '现金流量净额' in question:
                if '经营活动产生的现金' in t and '上年同期' in t and n<25:
                    add(page,t,'现金流及变动原因' if '变动原因' in t else '经营现金流同比')
                    if '变动原因' in t:
                        break
    assert set(record['targets']) == {e['company'] for e in evidence}, record['question']
    return evidence

def run(i):
    name = f'Q{i:02}'
    first = json.loads((out/'问答记录'/(name+'.json')).read_text('utf8'))
    record = {k:first[k] for k in ('question','targets')}
    record['evidence'] = collect(record)
    print(name,[(x['company'],x['pdf_page']) for x in record['evidence']],flush=True)
    file = dest/(name+'.json')
    if file.exists():
        prior = json.loads(file.read_text('utf8'))
        if 'generation' in prior:
            assert prior['evidence']==record['evidence']
            return
    file.write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf8')
    if '--generate' in sys.argv:
        prompt = record['question'] + '\n逐项核对公司和指标，只用已读原文，每项给出[编号]和PDF页码。未披露的措施明确标注，禁止推测。跨公司风险按主题归类，每家公司至少一条原文短引。'
        record['prompt'] = prompt + record.get('calculation','')
        record['generation'] = answer.generate(dict(record,question=record['prompt']))
        temp = file.with_suffix('.tmp')
        temp.write_text(json.dumps(record,ensure_ascii=False,indent=2),'utf8')
        temp.replace(file)

if __name__=='__main__':
    if '--generate' in sys.argv:
        sys.path.insert(0,str(Path.cwd()))
        from rag import answer
        assert answer.llm_config()[1:] == ('https://api.deepseek.com','deepseek-flash')
        post = answer.requests.post
        def send(*args,**kwargs):
            kwargs['json'].update(thinking={'type':'disabled'},max_tokens=8192)
            return post(*args,**kwargs)
        answer.requests.post = send
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run,[4,5,6,7,9,10]))
