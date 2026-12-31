import json
import re
from pathlib import Path
import streamlit as st
import pdfplumber
from rag.config import ROOT, paths
from rag.retrieve import Retriever
from rag.answer import llm_config, generate, save_run

st.set_page_config(page_title='白酒财报问答',page_icon='📖',layout='wide')
from guided import supplement
from html import escape
from rag.config import COMPANIES

st.html("""<style>
header[data-testid=stHeader]{background:transparent;pointer-events:none}
header[data-testid=stHeader] button{pointer-events:auto}
.block-container{padding-top:3.1rem;max-width:1180px}
[data-testid=stSidebar] [data-testid=stSidebarUserContent]{padding-top:2.5rem}
[data-testid=stVerticalBlock]{gap:.8rem}
h1,h2,h3{letter-spacing:0!important}
.hero{border-radius:14px;background:linear-gradient(110deg,#103d37,#226252);padding:26px 34px;color:white;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap}
.hero strong{font-size:32px;letter-spacing:2px;color:white}
.hero small{color:#d9e6db;display:block;letter-spacing:2px;font-size:14px}
.hero aside{border-left:1px solid #8cb9a9;padding-left:22px;font-size:16px;line-height:2}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(146px,1fr));gap:10px}
.grid div{background:white;border:1px solid #dce4dd;border-radius:9px;padding:13px 16px;font-weight:600}
.grid span{display:block;color:#62796f;font:14px monospace;margin-top:5px}
.compare{width:100%;font-variant-numeric:tabular-nums;background:white}
.compare td,.compare th{text-align:right;padding:6px 15px;border-bottom:1px solid #e2e9e3}
.compare th{background:#204e44;color:white}
.compare td:first-child,.compare th:first-child{text-align:left}
.compare tr:nth-child(2){background:#f7ebcd;font-weight:bold}
</style>""")
summary=json.loads((ROOT/'data/generated/summary.json').read_text('utf8'))
st.html(f"""<div class="hero"><div><small>2026 年半年度报告　 /　 食品饮料行业</small>
<strong>白酒上市公司财报问答</strong></div><aside>{summary['companies']} 家公司　·　{summary['pdf_pages']:,} 页财报<br>{summary['tables']:,} 张表格　·　{summary['chunks']:,} 个文本块</aside></div>""")

@st.cache_resource
def load_retriever(manifest_stamp):
    return Retriever()

@st.cache_data
def page_image(file,page_number,stamp):
    with pdfplumber.open(file) as pdf:
        return pdf.pages[page_number-1].to_image(resolution=105).original

_,index=paths()
if not (index/'manifest.json').exists():
    st.info('尚未建立索引。请按 README 先运行 scripts/prepare.py。')
    st.stop()
try:
    with st.spinner('正在加载本地知识库…'):
        retriever=load_retriever((index/'manifest.json').stat().st_mtime_ns)
except Exception:
    st.error('知识库加载失败，请在终端检查依赖、模型文件和索引。详细检查步骤见 README。')
    st.stop()

key,_,model=llm_config()
if 'record' not in st.session_state:
    with st.sidebar:
        st.subheader('查询设置')
        scope=st.radio('公司范围',['单家公司','跨公司比较'])
        if scope=='单家公司':
            companies=[st.selectbox('选择公司',retriever.companies)]
        else:
            companies=st.multiselect('逐家公司检索',retriever.companies,default=retriever.companies)
        mode=st.radio('运行方式',['检索证据','生成带引用的答案'])
        method=st.selectbox('检索方式',['guided','hybrid','vector','bm25'],format_func=lambda x:{'guided':'混合检索 + 按问题补证','hybrid':'向量 + BM25','vector':'仅向量','bm25':'仅 BM25'}[x])
        count=st.slider('每家公司初检块数',2,8,4)
        if key and model: st.success('模型已配置')
        else: st.info('可直接检索原文；生成答案前需在本地设置 API Key 与 LLM_MODEL。')
        st.caption('补证时按科目或章节查找原文，遇到跨页表格时补读表头。')
    
def replay(name):
    record=json.loads((ROOT/'examples'/f'{name}.json').read_text('utf8'))
    st.session_state.record=record
    st.session_state.replay=name

def reset():
    st.session_state.pop('record',None)
    st.session_state.pop('replay',None)

if 'record' not in st.session_state:
    with st.form('ask'):
        question=st.text_area('输入财报问题',placeholder='例如，贵州茅台上半年营业收入是多少？同比如何变化？',height=90)
        submitted=st.form_submit_button('查询财报',type='primary')
    if not submitted:
        if (ROOT/'examples/Q09.json').exists():
            st.subheader('实验回放')
            a,b=st.columns(2)
            a.button('单家公司　·　贵州茅台营业收入与同比',on_click=replay,args=('Q01',),width='stretch')
            b.button('跨公司比较　·　11 家公司营收与归母净利润',on_click=replay,args=('Q09',),width='stretch')
        st.subheader('知识库收录公司')
        st.html('<div class="grid">'+''.join(f'<div>{name}<span>{code}</span></div>' for name,code in COMPANIES.items())+'</div>')
        st.stop()
    if submitted:
        outside=[c for c in retriever.companies if c in question and c not in companies]
        if not question.strip():st.warning('请先输入问题。')
        elif not companies:st.warning('请至少选择一家公司。')
        elif outside:st.warning('问题提到了未选中的公司：'+'、'.join(outside)+'。请先在左侧调整公司范围。')
        elif mode=='生成带引用的答案' and not (key and model):
            st.warning('尚未配置可用的API Key和LLM_MODEL。请先选择“检索证据”，或按README配置。')
        else:
            try:
                with st.spinner('正在逐家公司查找证据…'):
                    result=retriever.search(question,companies=companies,per_company=count,method='hybrid' if method=='guided' else method)
                    if method=='guided':
                        supplement(result)
                generated,error=None,None
                if mode=='生成带引用的答案':
                    try:
                        with st.spinner('正在依据原文生成回答…'): generated=generate(dict(result,question=question+'\n逐家公司核对指标与页码，每项标注[引用编号]。未覆盖的内容请明确说明。\n'+'\n'.join(result.get('calculations',[]))))
                    except (ValueError,RuntimeError) as exc:error=str(exc)
                record,logfile=save_run(result,generated,error)
                st.session_state['record']=record
                st.rerun()
            except ValueError as exc: st.error(str(exc))
    
        st.stop()

record=st.session_state.record
example=st.session_state.get('replay')
generation=record['generation']
items=record['evidence']
with st.sidebar:
    st.subheader('问答记录')
    st.button('返回首页',on_click=reset,type='primary',width='stretch')
    st.caption('记录来源')
    st.write(('实验回放 · '+example) if example else '本次查询')
    st.caption('检索方式')
    st.write('逐家公司补证' if example=='Q09' else {'guided':'混合检索 + 按问题补证','hybrid':'向量 + BM25','vector':'仅向量','bm25':'仅 BM25'}.get(record.get('method')))
    st.caption('证据覆盖')
    st.write(f"{len(set(e['company'] for e in items))} 家公司　·　{len(items)} 条原文")
    if generation.get('model'):
        st.caption('回答模型')
        st.write(generation['model'])
    st.download_button('下载完整记录',json.dumps(record,ensure_ascii=False,indent=2),file_name=(example or record.get('run_id','record'))+'.json',mime='application/json')

st.subheader(record['question'].strip())
if record.get('error'):
    st.error(record['error'])
if record.get('calculations'):
    st.write(*record['calculations'])
answer=generation.get('answer')
tabs=st.tabs(['问答结果','证据溯源','检索记录'])
with tabs[0]:
    if example=='Q09':
        values=re.findall(r'[+-]\d+\.?\d*%',answer)
        rows=[]
        for k,e in enumerate(items):
            x,y=values[2*k:2*k+2]
            direction='一升一降' if x[0]!=y[0] else ('均上升' if x[0]=='+' else '均下降')
            rows.append(f"<tr><td>{e['company']}<td>{x}<td>{y}<td>{direction}<td>[{k+1}] 第 {e['pdf_page']} 页</tr>")
        st.success('仅贵州茅台两项指标方向不一致，营业收入增长 1.47%，归母净利润下降 1.95%。')
        st.html('<table class="compare"><tr><th>上市公司<th>营业收入同比<th>归母净利润同比<th>变动方向<th>半年报出处</tr>'+''.join(rows)+'</table>')
        st.caption('根据第二轮原始回答整理，按各公司半年报披露口径列示。')
    if answer:
        with st.expander('模型原始回答',expanded=example!='Q09'):
            st.markdown(answer)
            for warning in generation.get('citation_warnings',[]):
                st.caption(warning)
    else:
        st.info('已完成检索，点击「证据溯源」查看财报原文。')
    if answer and example=='Q01':
        st.caption('引用 [2] 和 [4] 均来自贵州茅台 2026 年半年报第 5 页。')
with tabs[1]:
    if items:
        def label(i):
            e=items[i]
            return f"[{e['reference_id']}]　{e['company']}　·　PDF 第 {e['pdf_page']} 页　·　{e.get('task') or e.get('section','原文')}"
        selected=st.selectbox('选择引用',range(len(items)),index=1 if example=='Q01' else 0,format_func=label)
        e=items[selected]
        left,right=st.columns([4,6])
        with left:
            st.markdown('#### 检索原文')
            st.caption(e['report_title'])
            st.text(e['text'])
            st.caption('证据编号　'+e['chunk_id'])
            if 'vector_rank' in e:
                st.caption(f"向量排名 {e['vector_rank']}　·　BM25 排名 {e['bm25_rank']}")
        with right:
            file=ROOT/e['source_file'] if e.get('source_file') else next((ROOT/'data/pdf').glob(e['stock_code']+'*.pdf'),None)
            if file and file.exists() and st.checkbox('显示 PDF 原页',value=bool(example)):
                st.image(page_image(str(file),e['pdf_page'],file.stat().st_mtime_ns),width='stretch')
with tabs[2]:
    if record.get('coverage'):
        st.dataframe(record['coverage'],hide_index=True,width='stretch')
    st.json({k:v for k,v in record.items() if k not in ('generation','evidence')},expanded=False)
