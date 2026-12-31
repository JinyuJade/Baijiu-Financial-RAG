import hashlib
import re

def prefix(p):
    return f"公司：{p['company']}；报告期：2026年上半年；章节：{p['section']}\n"

def split_text(text, tokenizer, budget, overlap=45):
    """Use tokenizer offsets so punctuation/numbers and original substrings stay unchanged."""
    text = text.strip()
    if not text: return []
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False)['offset_mapping']
    if not offsets: return []
    result, start = [], 0
    while start < len(offsets):
        end = min(start + budget, len(offsets))
        a, b = offsets[start][0], offsets[end-1][1]
        result.append(text[a:b])
        if end == len(offsets): break
        start = max(start + 1, end - overlap)
    return result

def make_chunks(pages, tokenizer):
    chunks = []
    for p in pages:
        pre = prefix(p)
        budget = 440 - len(tokenizer.encode(pre, add_special_tokens=False))
        if budget < 100: raise ValueError('章节标签过长')
        segments = [('text', text, None) for text in split_text(p['text'], tokenizer, budget)]
        for t in p['tables']:
            rows = t['rows']
            # Repeat all leading header rows; a data row usually contains at least one digit.
            h = 0
            for i, row in enumerate(rows):
                if i > 0 and any(re.fullmatch(r'-?[\d,]+(?:\.\d+)?%?', c.replace(' ','')) for c in row[1:]): break
                h = i + 1
                if h >= 3: break
            h = min(max(1, h), len(rows)-1)
            context = t['context'][-350:]
            # Bound long contexts while preserving the nearest table caption/unit.
            while len(tokenizer.encode(context, add_special_tokens=False)) > 140:
                context = context[len(context)//5:]
            header = context + '\n' + '\n'.join(' | '.join(r) for r in rows[:h])
            while len(tokenizer.encode(header, add_special_tokens=False)) > budget - 100:
                header = header[len(header)//5:]
            current = header
            for row in rows[h:]:
                if not row[0] and any(any(k in cell for k in ['本报告期末','期末余额','期初余额','上年度末']) for cell in row[1:]):
                    if current != header: segments.append(('table', current, t['table_id']))
                    header = context + '\n' + ' | '.join([rows[0][0]]+row[1:])
                    current = header
                    continue
                line = ' | '.join(row)
                candidate = current + '\n' + line
                if len(tokenizer.encode(candidate, add_special_tokens=False)) <= budget:
                    current = candidate
                else:
                    if current != header: segments.append(('table', current, t['table_id']))
                    remain = max(50, budget - len(tokenizer.encode(header, add_special_tokens=False)) - 2)
                    parts = split_text(line, tokenizer, remain, overlap=0)
                    for part in parts[:-1]: segments.append(('table', header + '\n' + part, t['table_id']))
                    current = header + '\n' + parts[-1] if parts else header
            if current != header: segments.append(('table', current, t['table_id']))
            # Extra metric rows preserve column meanings while reducing unrelated numeric content.
            metric_header=context+'\n'+'\n'.join(' | '.join(r) for r in rows[:h])
            for row in rows[h:]:
                label=row[0].replace(' ','')
                if any(key in label for key in ['营业收入','营业成本','净利润','现金流量净额','销售费用','管理费用','毛利率']):
                    metric_text=metric_header+'\n'+' | '.join(row)
                    if len(tokenizer.encode(metric_text,add_special_tokens=False))<=budget:
                        segments.append(('table',metric_text,t['table_id']))
        for i, (kind, text, tid) in enumerate(segments):
            if len(text.strip()) < 8: continue
            content = pre + text
            n = len(tokenizer.encode(content, add_special_tokens=True))
            if n > 512: raise ValueError(f'文本块超长：{p["company"]} p{p["pdf_page"]} {n}')
            ident = f"{p['source_sha256']}:{p['pdf_page']}:{i}:{content}"
            chunks.append({k:p[k] for k in ['company','stock_code','report_period','report_title',
                'source_file','source_sha256','pdf_page','printed_page','section']} | dict(
                chunk_id=f"{p['stock_code']}-p{p['pdf_page']:03d}-{hashlib.sha256(ident.encode()).hexdigest()[:10]}",
                content_type=kind, table_id=tid, text=text, embedding_text=content, token_count=n))
    return chunks
