from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.env').exists():
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env', override=False)
DATA = ROOT / 'data'
MODEL = 'Xenova/bge-small-zh-v1.5'
COMPANIES = {
    '贵州茅台': '600519', '五粮液': '000858', '泸州老窖': '000568',
    '山西汾酒': '600809', '洋河股份': '002304', '古井贡酒': '000596',
    '今世缘': '603369', '迎驾贡酒': '603198', '口子窖': '603589',
    '舍得酒业': '600702', '水井坊': '600779',
}
URLS = {
 '贵州茅台':'https://static.cninfo.com.cn/finalpage/2026-08-15/1225475868.PDF',
 '五粮液':'https://disc.static.szse.cn/download/disc/disk03/finalpage/2026-08-29/54759c03-9537-4b38-8e23-c98946014e59.PDF',
 '泸州老窖':'https://static.cninfo.com.cn/finalpage/2026-08-26/1225501255.PDF',
 '山西汾酒':'https://static.cninfo.com.cn/finalpage/2026-08-31/1225535289.PDF',
 '洋河股份':'https://static.cninfo.com.cn/finalpage/2026-08-27/1225510381.PDF',
 '古井贡酒':'https://static.cninfo.com.cn/finalpage/2026-08-29/1225524329.PDF',
 '今世缘':'https://static.cninfo.com.cn/finalpage/2026-08-18/1225476449.PDF',
 '迎驾贡酒':'https://static.cninfo.com.cn/finalpage/2026-08-26/1225501933.PDF',
 '口子窖':'https://static.cninfo.com.cn/finalpage/2026-08-28/1225518242.PDF',
 '舍得酒业':'https://static.cninfo.com.cn/finalpage/2026-08-19/1225479546.PDF',
 '水井坊':'https://static.cninfo.com.cn/finalpage/2026-08-29/1225529883.PDF',
}

def paths(pilot=False):
    base = DATA / ('pilot' if pilot else 'generated')
    index = ROOT / 'indexes' / ('pilot' if pilot else 'full')
    return base, index
