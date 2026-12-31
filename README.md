# 白酒上市公司财报问答

人工智能与数据分析 · 作业 3 · 方向 A

用 11 家白酒上市公司的 2026 年半年报回答财务问题。页面支持按公司提问、逐家比较、按引用编号查看财报原页和下载问答记录。

[一页结论](report/作业3-白酒上市公司财报问答一页结论.pdf) · [逐题评测表](evaluation/白酒财报问答-10题评测.xlsx) · [四张网页截图](screenshots) · [评测问题](evaluation/questions.json)

![跨公司营收与利润比较](screenshots/03-跨公司比较.png)

## 评测结果

| 范围 | 完全正确 | 部分正确 | 未答对 |
| --- | ---: | ---: | ---: |
| 首轮 10 题，其中 2 题跨公司 | 4 | 3 | 3 |
| 针对 6 道失分题复测 | 5 | 1 | 0 |

首轮用向量与 BM25 混合检索。复测按公司和指标补查表格、跨页表头及风险章节，调整提示词，并用程序计算毛利率。复测覆盖原题中的 6 题，不能据此估计新题准确率。跨公司风险题仍有漏算，模型统计出 2 家涉及环保风险，核对原文可确认至少 3 家。

下载后用浏览器打开 [两轮评测对照](evaluation/作业3-两轮评测对照.html)，可展开原始回答及证据。首轮和复测记录分别存放在 [问答记录](evaluation/问答记录) 和 [第二轮](evaluation/第二轮)。网页回放采用首轮 Q01 和复测 Q09。

## 在本地运行

以下命令在仓库根目录执行，使用 Windows PowerShell 和 Python 3.12。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_reports.py
.\.venv\Scripts\python.exe scripts/prepare.py
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

打开 http://127.0.0.1:8502 。完成首次构建后，可双击 `启动问答.cmd` 再次启动。

- 实验使用本地半年报全文，共 1,532 页，提取 2,390 个表格区域和 5,962 个文本块。下载脚本使用 [参考链接](rag/config.py)，线上文件与实验版本尚未逐份比对。链接失效时请从交易所或巨潮资讯下载对应半年报全文，按脚本中的文件名放入 `data/pdf/`。
- 首次构建会下载 BGE-small-zh-v1.5 的 ONNX 量化模型。系统按页提取文本，按行组织表格并保留表头、公司、章节和页码。每家公司单独检索，用 RRF 融合语义与关键词排名。
- 本地检索和回放无需密钥。生成新答案时，将 `.env.example` 复制为 `.env`，在本机填写服务商密钥和可用模型名，重启后选择“生成带引用的答案”。模型调用可能产生费用。
- 网页默认在混合检索后补证，保留部分其他候选原文。第二轮实验只使用定向补证结果，网页新查询可能与保存的回答不同。

## 复现实验

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --methods hybrid vector bm25
.\.venv\Scripts\python.exe evaluation/recheck.py
```

第一条命令将新检索记录写入 `evaluation/runs/`，添加 `--generate` 会请求模型生成答案。第二条命令根据原题重新取证并核对已保存的证据。要重新生成六题回答，请先在副本中将已有的 `evaluation/第二轮` 改名备份，再给第二条命令添加 `--generate`。该脚本采用原实验的 DeepSeek Flash 配置。