"""Page-level extraction. Keep raw cells/bboxes for inspection; never repair numbers with an LLM."""
import hashlib
import re
import shutil
from pathlib import Path
import pdfplumber
from pypdf import PdfReader
from .config import DATA, COMPANIES, URLS
from .io import write_json, write_jsonl, read_jsonl

EXTRACT_VERSION = 1

def compact(s):
    return re.sub(r'\s+', '', s or '')

def inventory(source):
    source = Path(source)
    files = list(source.glob('*.pdf'))
    rows, seen = [], set()
    for path in sorted(files):
        matches = [c for c in COMPANIES if c in path.stem]
        if len(matches) != 1:
            raise ValueError(f'无法识别公司：{path.name}')
        company = matches[0]
        if company in seen:
            raise ValueError(f'同一公司有重复PDF，请先确定版本：{company}')
        seen.add(company)
        reader = PdfReader(path)
        title = compact('\n'.join(p.extract_text() or '' for p in reader.pages[:3]))
        identity = {'洋河股份':'江苏洋河酒厂股份有限公司'}.get(company,company)
        if not all(x in title for x in [identity, '2026', '半年度报告']):
            raise ValueError(f'首页身份或报告期核对失败：{path.name}')
        if '半年度报告摘要' in title[:500]:
            raise ValueError(f'这是摘要：{path.name}')
        dest = DATA / 'pdf' / f'{COMPANIES[company]}_{company}_2026半年报.pdf'
        dest.parent.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
            shutil.copy2(path, dest)
        rows.append(dict(company=company, stock_code=COMPANIES[company],
            report_period='2026H1', report_title=f'{company}2026年半年度报告',
            file=dest.relative_to(DATA.parent).as_posix(), pages=len(reader.pages),
            sha256=sha, original_filename=path.name, candidate_source_url=URLS[company],
            source_note='用户提供的本地PDF；网址为检索到的参考下载源，未逐文件联网比对哈希。'))
    missing = sorted(set(COMPANIES) - seen)
    if missing:
        raise ValueError('缺少公司：' + '、'.join(missing))
    write_json(DATA / 'sources.json', rows)
    return rows

def clean_cell(cell):
    return re.sub(r'[ \t]+', ' ', (cell or '').replace('\n', ' ')).strip()

def printed_page(page):
    footer = page.crop((0, page.height * .91, page.width, page.height)).extract_text() or ''
    for line in reversed(footer.splitlines()):
        if re.fullmatch(r'\s*(?:~\s*)?\d{1,4}(?:\s*/\s*\d{1,4})?(?:\s*~)?\s*', line):
            return line.strip()
    return None

def extract_report(source, root):
    out = DATA / 'extracted' / f"{source['stock_code']}.jsonl"
    meta = out.with_suffix('.meta.json')
    if out.exists() and meta.exists():
        import json
        cached = json.loads(meta.read_text(encoding='utf-8'))
        if cached.get('sha256') == source['sha256'] and cached.get('version') == EXTRACT_VERSION:
            return read_jsonl(out)
    pages, section = [], '封面及重要提示'
    with pdfplumber.open(root / source['file']) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            raw = page.extract_text(x_tolerance=2, y_tolerance=3) or ''
            for line in raw.splitlines():
                if re.match(r'^第[一二三四五六七八九十]+节\s*\S', line) and not re.search(r'[.．…]{3}|\.{2}', line):
                    section = line.strip()
            tables = []
            found = page.find_tables()
            for idx, table in enumerate(found):
                rows = [[clean_cell(c) for c in row] for row in table.extract()]
                rows = [r for r in rows if any(r)]
                if len(rows) < 2 or max(map(len, rows), default=0) < 2:
                    continue
                x0, top, x1, bottom = table.bbox
                context = page.crop((0, max(0, top - 100), page.width, top)).extract_text() or ''
                tables.append(dict(table_id=f'p{number:03d}_t{idx+1}', bbox=list(table.bbox),
                    context=context, rows=rows, extraction='pdfplumber-lines'))
            boxes = [t['bbox'] for t in tables]
            def outside(obj):
                if obj.get('object_type') != 'char': return True
                cx = (obj['x0'] + obj['x1']) / 2
                cy = (obj['top'] + obj['bottom']) / 2
                return not any(x0 <= cx <= x1 and top <= cy <= bottom for x0,top,x1,bottom in boxes)
            prose = page.filter(outside).extract_text(x_tolerance=2, y_tolerance=3) or ''
            lines = prose.splitlines()
            lines = [line for line in lines if not re.fullmatch(r'\s*(?:~\s*)?\d+(?:\s*/\s*\d+)?(?:\s*~)?\s*', line)
                and not ('半年度报告' in line and len(compact(line)) < 50)]
            row = dict(company=source['company'], stock_code=source['stock_code'],
                report_period=source['report_period'], report_title=source['report_title'],
                source_file=source['file'], source_sha256=source['sha256'], pdf_page=number,
                printed_page=printed_page(page), section=section, raw_text=raw,
                text='\n'.join(lines), tables=tables,
                warnings=['提取文本过少，可能需要OCR或人工检查'] if len(compact(raw)) < 20 else [])
            pages.append(row)
            if number % 25 == 0:
                print(f"EXTRACT {source['company']} {number}/{len(pdf.pages)}", flush=True)
            page.close()
    write_jsonl(out, pages)
    write_json(meta, dict(sha256=source['sha256'], version=EXTRACT_VERSION))
    return pages
