"""
台股近新高動能策略實證研究 — 完整回測程式碼
==========================================
對應文章：台股動能策略實證 — 近新高動能
回測期間：2011-2025
策略邏輯：月底收盤價 / 過去 J 個月內日收盤最高點，值越接近 1 代表越接近歷史新高
"""

#%% ══════════════════════ 環境設定 ══════════════════════
import os
import pandas as pd
import numpy as np
from finlab.backtest import sim

# 載入 .env 中的 FINLAB_API_TOKEN（可選）
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


#%% ══════════════════════ 工具函式（utils） ══════════════════════

def run_sim(position: pd.DataFrame, resample: str = 'ME',
            ignore_fee_and_tax: bool = False):
    fee = 0.0 if ignore_fee_and_tax else 1.425 / 1000
    tax = 0.0 if ignore_fee_and_tax else 3 / 1000
    return sim(position, resample=resample, fee_ratio=fee, tax_ratio=tax,
               trade_at_price='close', upload=False)

def calculate_monthly_simple_avg(report, start_year, end_year):
    return_table = report.get_stats()['return_table']
    if start_year is not None:
        return_table = {k: v for k, v in return_table.items() if k >= start_year}
    if end_year is not None:
        return_table = {k: v for k, v in return_table.items() if k <= end_year}
    all_monthly = [v for month_dict in return_table.values()
                   for k, v in month_dict.items() if k != 'YTD']
    return sum(all_monthly) / len(all_monthly)

def build_metric_table(results, metric_fn):
    report_dic = {}
    for key, report in results.items():
        report_dic.setdefault(key[0], {})[key[1]] = metric_fn(report)
    return pd.DataFrame(report_dic)

def build_return_table(results, start_year, end_year):
    return build_metric_table(
        results,
        metric_fn=lambda r: calculate_monthly_simple_avg(r, start_year, end_year) * 12
    )

def build_quantile_positions(factor, n=10):
    positions = {}
    rs = factor.rank(axis=1, pct=True)
    for i in range(n):
        positions[i + 1] = rs >= i / n if i == n - 1 else (rs >= i / n) & (rs < (i + 1) / n)
    return positions

def run_jk_grid_generic(compute_factor_fn, j_options, k_options,
                        resample='ME', ignore_fee_and_tax=True,
                        take_top=True, top_pct=0.1):
    results = {}
    for j in j_options:
        factor = compute_factor_fn(j)
        rs = factor.rank(axis=1, pct=True)
        selected = (rs >= (1 - top_pct) if take_top else rs < top_pct).astype(float)
        for k in k_options:
            results[(j, k)] = run_sim(selected.rolling(k).mean(),
                                      resample=resample, ignore_fee_and_tax=ignore_fee_and_tax)
    return results

def run_rolling_stability(compute_factor_fn, j_options, k_options,
                          start_year, end_year, window=5,
                          resample='ME', ignore_fee_and_tax=True,
                          take_top=True, top_pct=0.1):
    results_jk = run_jk_grid_generic(compute_factor_fn, j_options, k_options,
                                     resample=resample, ignore_fee_and_tax=ignore_fee_and_tax,
                                     take_top=take_top, top_pct=top_pct)
    tables = {}
    for ws in range(start_year, end_year - window + 2):
        we = ws + window - 1
        tables[(ws, we)] = build_return_table(results_jk, start_year=ws, end_year=we).T
    return tables

def run_monotonicity(compute_factor_fn, j_options, n=10,
                     resample='ME', ignore_fee_and_tax=True):
    results = {}
    for j in j_options:
        factor = compute_factor_fn(j)
        for idx, position in build_quantile_positions(factor, n).items():
            results[(j, idx)] = run_sim(position, resample=resample,
                                        ignore_fee_and_tax=ignore_fee_and_tax)
    return results

def run_conditional_double_sort(feature, momentum, row_label, n=5,
                                resample='ME', start_year=None, end_year=None):
    feat_rs = feature.rank(axis=1, pct=True)
    results = {}
    for q in range(n):
        feat_mask = (feat_rs >= q / n) & (feat_rs < (q + 1) / n) if q < n - 1 else feat_rs >= q / n
        mom_within = momentum.where(feat_mask).rank(axis=1, pct=True)
        for m in range(n):
            mom_mask = (mom_within >= m / n) & (mom_within < (m + 1) / n) if m < n - 1 else mom_within >= m / n
            results[(f'M{m + 1}', f'{row_label}{q + 1}')] = run_sim(
                feat_mask & mom_mask, resample=resample, ignore_fee_and_tax=True)
    table = build_return_table(results, start_year=start_year, end_year=end_year)
    m_cols = [f'M{i+1}' for i in range(n)]
    table[f'M{n}-M1'] = table[f'M{n}'] - table['M1']
    table['Mean'] = table[m_cols].mean(axis=1)
    table.loc['Mean'] = table.mean()
    return table.round(4)


#%% ══════════════════════ FinLab 初始化 ══════════════════════
import finlab
finlab.login()

from finlab import data

# finlab_db 資料夾與本 notebook 同目錄
FINLAB_DB_PATH = os.path.join(os.getcwd(), 'finlab_db')
data.set_storage(data.FileStorage(FINLAB_DB_PATH))
data.prefer_local_if_exists = True  # 優先讀取本地快取，不消耗 API 配額

# 選股範圍：上市 + 上櫃，排除存託憑證
data.set_universe(market='TSE_OTC', exclude_category=['存託憑證'])


#%% ══════════════════════ 資料載入 ══════════════════════
# 日頻資料（β 計算與濾網建構用）
日調整後收盤價 = data.get('etl:adj_close')
日大盤報酬指數 = data.get('benchmark_return:發行量加權股價報酬指數')
日收盤價 = data.get('price:收盤價')
日成交金額 = data.get('price:成交金額')
日發行股數 = data.get('foreign_investors_shareholding:發行股數')
日注意股_safe = data.get('etl:noticed_stock_filter')
日處置股_safe = data.get('etl:disposal_stock_filter')
日全額交割_safe = data.get('etl:full_cash_delivery_stock_filter')
公司資訊 = data.get('company_basic_info')

# 月頻轉換
調整後收盤價 = 日調整後收盤價.resample('ME').last()
大盤報酬指數 = 日大盤報酬指數.resample('ME').last()
收盤價 = 日收盤價.resample('ME').last()
成交金額 = 日成交金額.resample('ME').last()
發行股數 = 日發行股數.resample('ME').last()
市值 = 收盤價 * 發行股數
taiex_monthly = 大盤報酬指數.pct_change()


#%% ══════════════════════ 股票池濾網 ══════════════════════
TRADING_VALUE_FILTER = 0.1  # 排除成交金額後 10%

# 注意股：過去 21 個交易日不可曾被列為注意股
非注意股_月 = 日注意股_safe.rolling(21, min_periods=1).min().resample('ME').last().astype(bool)

# 處置股：月內任一天被處置→該月 False，再看過去 3 個月
月非處置股_raw = 日處置股_safe.resample('ME').min().astype(bool)
非處置股_月 = 月非處置股_raw.rolling(3, min_periods=1).min().astype(bool)

# 全額交割股：月底當下狀態
非全額交割 = 日全額交割_safe.resample('ME').last().astype(bool)

# 股價門檻：收盤價 >= 10 元
股價門檻 = 收盤價 >= 10

# IPO 濾網：上市滿 12 個月才可投資（上櫃轉上市取最早日期）
掛牌日期 = pd.DataFrame({
    '上市': pd.to_datetime(公司資訊.set_index('stock_id')['上市日期'], errors='coerce'),
    '上櫃': pd.to_datetime(公司資訊.set_index('stock_id')['上櫃日期'], errors='coerce'),
}).min(axis=1).reindex(收盤價.columns)
上市滿一年日 = 掛牌日期 + pd.DateOffset(months=12)
上市滿12月 = pd.DataFrame(
    收盤價.index.values[:, None] >= pd.DatetimeIndex(上市滿一年日).values[None, :],
    index=收盤價.index,
    columns=收盤價.columns,
)

股票池濾網 = (
    非注意股_月
    & 非處置股_月
    & 非全額交割
    & 股價門檻
    & 上市滿12月
    & (成交金額.rank(axis=1, pct=True) >= TRADING_VALUE_FILTER)
)


#%% ══════════════════════ 策略參數 ══════════════════════
J_OPTIONS = [1, 3, 6, 9, 12, 18, 24]   # 形成期（月）
K_OPTIONS = [1, 3, 6, 9, 12, 18, 24]   # 持有期（月）
BEST_J = 12                              # 後續分析的固定形成期
START_YEAR = 2011
END_YEAR = 2025


#%% ══════════════════════ 策略主邏輯：近新高動能因子 ══════════════════════
def compute_factor(j: int, 
                   skip_current_month: bool = False,
                   use_adj: bool = False) -> pd.DataFrame:
    """
    近高點動能因子（月頻）
    j = 形成期（月）
    因子 = 月底收盤價 / 過去 j 個月（j×21 個交易日）的日收盤最高點
    值越接近 1 代表越接近歷史新高，動能越強
    skip_current_month=True 時整個因子 shift(1)，用上個月底的分數決定本月持倉
    use_adj=True 時使用調整後收盤價，排除除權息與拆股造成的價格斷裂
    """
    日價 = 日調整後收盤價 if use_adj else 日收盤價
    月價 = 調整後收盤價 if use_adj else 收盤價
    trading_days = j * 21
    當月最高價 = 日價.rolling(trading_days).max().resample('ME').last()
    factor = (月價 / 當月最高價).where(股票池濾網)
    if skip_current_month:
        return factor.shift(1)
    return factor


#%% ══════════════════════════════════════════════════════════════════════════
# ↓↓↓ 以下為分析流水線，對應文章各章節 ↓↓↓ JK 參數分析的 cell 由於資料量大會跑比較久
#%% ══════════════════════════════════════════════════════════════════════════


#%% ──────────────── 大盤基準 ────────────────
taiex_avg = taiex_monthly.loc[str(START_YEAR):str(END_YEAR)].mean().iloc[0]
print(f"大盤年化月均報酬率: {taiex_avg * 12:.4f}")


#%% ──────────────── JK 參數分析：贏家組合（no-skip） ────────────────
贏家組 = build_return_table(
    run_jk_grid_generic(compute_factor, J_OPTIONS, K_OPTIONS, ignore_fee_and_tax=True),
    START_YEAR, END_YEAR).T
print('贏家組合（no-skip）')
display(贏家組)


#%% ──────────────── JK 參數分析：贏家組合（skip） ────────────────
compute_factor_skip = lambda j: compute_factor(j, skip_current_month=True)

贏家組_skip = build_return_table(
    run_jk_grid_generic(compute_factor_skip, J_OPTIONS, K_OPTIONS, ignore_fee_and_tax=True),
    START_YEAR, END_YEAR).T
print('贏家組合（skip）')
display(贏家組_skip)


#%% ──────────────── JK 參數分析：輸家組合（no-skip） ────────────────
輸家組 = build_return_table(
    run_jk_grid_generic(compute_factor, J_OPTIONS, K_OPTIONS, ignore_fee_and_tax=True, take_top=False),
    START_YEAR, END_YEAR).T
print('輸家組合（no-skip）')
display(輸家組)


#%% ──────────────── JK 參數分析：輸家組合（skip） ────────────────
輸家組_skip = build_return_table(
    run_jk_grid_generic(compute_factor_skip, J_OPTIONS, K_OPTIONS, ignore_fee_and_tax=True, take_top=False),
    START_YEAR, END_YEAR).T
print('輸家組合（skip）')
display(輸家組_skip)


#%% ──────────────── JK 參數分析：多空組合 ────────────────
多空組合 = 贏家組 - 輸家組
print('多空組合（no-skip）')
display(多空組合)

#%%
多空組合_skip = 贏家組_skip - 輸家組_skip
print('多空組合（skip）')
display(多空組合_skip)


#%% ──────────────── Robustness Check：調整後收盤價版 贏家組合 ────────────────
贏家組_adj = build_return_table(
    run_jk_grid_generic(lambda j: compute_factor(j, use_adj=True), J_OPTIONS, K_OPTIONS, ignore_fee_and_tax=True),
    START_YEAR, END_YEAR).T
print('贏家組合（adj_close）')
display(贏家組_adj)

#%% ──────────────── Robustness Check：調整後收盤價版 輸家組合 ────────────────
輸家組_adj = build_return_table(
    run_jk_grid_generic(lambda j: compute_factor(j, use_adj=True), J_OPTIONS, K_OPTIONS, ignore_fee_and_tax=True, take_top=False),
    START_YEAR, END_YEAR).T
print('輸家組合（adj_close）')
display(輸家組_adj)

#%% ──────────────── Robustness Check：調整後收盤價版 多空組合 ────────────────
多空組合_adj = 贏家組_adj - 輸家組_adj
print('多空組合（adj_close）')
display(多空組合_adj)


#%% ──────────────── 滾動參數穩定性 I：最佳 J, K ────────────────
rolling_tables = run_rolling_stability(compute_factor, J_OPTIONS, K_OPTIONS,
                                       start_year=START_YEAR, end_year=END_YEAR, window=5)
records = []
for (ws, we), table in rolling_tables.items():
    best_j, best_k = table.stack().idxmax()
    best_return = table.stack().max()
    mkt_return = taiex_monthly.loc[str(ws):str(we)].mean().iloc[0] * 12
    records.append({
        '區間': f'{ws}-{we}', '最佳 J': best_j, '最佳 K': best_k,
        '最佳報酬': round(best_return, 4), '同期大盤': round(mkt_return, 4)
    })

jk最佳參數表_I = pd.DataFrame(records)
display(jk最佳參數表_I)


#%% ──────────────── 滾動參數穩定性 II：固定 K=1 掃 J ────────────────
rolling_tables_II = run_rolling_stability(compute_factor, [12, 18, 24], [1],
                                           start_year=START_YEAR, end_year=END_YEAR, window=5)
records_II = {}
for (ws, we), table in rolling_tables_II.items():
    records_II[f'{ws}-{we}'] = table[1]

jk最佳參數表_II = pd.DataFrame(records_II).T
jk最佳參數表_II['同期大盤'] = [
    round(taiex_monthly.loc[str(ws):str(we)].mean().iloc[0] * 12, 4)
    for (ws, we) in rolling_tables_II.keys()
]
jk最佳參數表_II.loc['平均'] = jk最佳參數表_II.mean()
display(jk最佳參數表_II.round(4))


#%% ──────────────── 交易成本分析 ────────────────
贏家組合含手續費 = build_return_table(
    run_jk_grid_generic(compute_factor, J_OPTIONS, K_OPTIONS, ignore_fee_and_tax=False),
    START_YEAR, END_YEAR).T
print('考慮交易成本的贏家組合')
display(贏家組合含手續費)

#%%
年化交易成本 = 贏家組 - 贏家組合含手續費
print('年化交易成本')
display(年化交易成本)


#%% ──────────────── 報酬單調性分析：D1~D10 ────────────────
results_mono = run_monotonicity(compute_factor, J_OPTIONS, n=10)
mono_table = build_return_table(results_mono, start_year=START_YEAR, end_year=END_YEAR)
mono_table.loc['10-1'] = mono_table.loc[10] - mono_table.loc[1]
display(mono_table)


#%% ──────────────── 條件排序分析：市值 × 動能 ────────────────
動能_best = compute_factor(BEST_J)

size_table = run_conditional_double_sort(
    市值.where(股票池濾網), 動能_best, 'MV',
    start_year=START_YEAR, end_year=END_YEAR)
print('市值 × 動能')
display(size_table)


#%% ──────────────── 條件排序分析：β × 動能 ────────────────
# β 計算：過去 252 個交易日（≈ 12 個月）個股 vs 大盤日報酬 OLS 斜率，與 BEST_J=12 對齊
日收益率 = 日調整後收盤價.pct_change()
日大盤報酬 = 日大盤報酬指數.pct_change().iloc[:, 0]

BETA_WINDOW = 252  # 過去 252 個交易日（≈ 12 個月），與 BEST_J=12 對齊
rolling_cov = 日收益率.rolling(BETA_WINDOW).cov(日大盤報酬)
rolling_var = 日大盤報酬.rolling(BETA_WINDOW).var()
beta_monthly = rolling_cov.div(rolling_var, axis=0).resample('ME').last()

beta_table = run_conditional_double_sort(
    beta_monthly.where(股票池濾網), 動能_best, 'β',
    start_year=START_YEAR, end_year=END_YEAR)
print('β × 動能')
display(beta_table)


#%% ──────────────── 策略績效分析 ────────────────
# J=12, K=1，動能前 10%，含交易費用
動能_best = compute_factor(12)
winner_position = (動能_best.rank(axis=1, pct=True) >= 0.9).astype(float)
winner_from_start = winner_position.loc[f'{START_YEAR}-01':f'{END_YEAR}-12']

report_net = run_sim(winner_from_start, resample='ME', ignore_fee_and_tax=False)
report_net

#%% ──────────────── 匯出報表 ────────────────
report_net.to_html('near_high_momentum.html')

#%% ══════════════════════════════════════════════════════════════════════════
# APPENDIX：週頻 JK 參數分析
# 本節獨立於主要分析，使用上方已載入的日頻資料建構週頻版本
# 文章僅引用結論，完整結果詳見此處
# 以周為單位，假設一個月為 4 周，因此一年僅為 48 周。
# 由於資料量大會跑比較久 (每個 cell 花費約 10 多分鐘)
#%% ══════════════════════════════════════════════════════════════════════════

#%% ──────────────── Appendix：週頻資料與濾網建構 ────────────────
# 以日頻原始資料重新聚合，不覆蓋上方任何月頻變數

週調整後收盤價 = 日調整後收盤價.resample('W').last()
週收盤價 = 日收盤價.resample('W').last()
週成交金額 = 日成交金額.resample('W').sum()

# 週頻濾網（以已載入的日頻濾網原始資料為基礎）
週非注意股 = (日注意股_safe.rolling(22, min_periods=1).min()
              .resample('W').last().ffill().fillna(False).astype(bool))
週非處置股 = (日處置股_safe.resample('W').min().ffill().fillna(False).astype(bool)
              .rolling(13, min_periods=1).min().fillna(False).astype(bool))
週非全額交割 = 日全額交割_safe.resample('W').last().ffill().fillna(False).astype(bool)
週股價門檻 = 週收盤價 >= 10
週上市滿12月 = 上市滿12月.resample('W').last().ffill()

週股票池濾網 = (
    週非注意股
    & 週非處置股
    & 週非全額交割
    & 週股價門檻
    & 週上市滿12月
    & (週成交金額.rank(axis=1, pct=True) >= TRADING_VALUE_FILTER)
)

J_WEEKS = [1, 2, 3, 4, 12, 24, 36, 48]   # 對應 1W/2W/3W/1M/3M/6M/9M/1Y
K_WEEKS = [1, 2, 3, 4, 12, 24, 36, 48]


def compute_factor_weekly(j: int) -> pd.DataFrame:
    """
    近新高動能因子（週頻）
    j = 形成期（週）
    因子 = 週底收盤價 / 過去 j 週（j×5 個交易日）的日收盤最高點
    """
    trading_days = j * 5
    日最高點 = 日收盤價.rolling(trading_days).max()
    週底最高點 = 日最高點.resample('W').last()
    return (週收盤價 / 週底最高點).where(週股票池濾網)


#%% ──────────────── Appendix：週頻贏家（不含費） ────────────────
週頻贏家_不含費 = build_return_table(
    run_jk_grid_generic(compute_factor_weekly, J_WEEKS, K_WEEKS, resample='W', ignore_fee_and_tax=True),
    START_YEAR, END_YEAR).T
print('週頻贏家組（不含費）  index=J週, columns=K週  年化月均報酬')
display(週頻贏家_不含費)

#%% ──────────────── Appendix：週頻贏家（含費） ────────────────
週頻贏家_含費 = build_return_table(
    run_jk_grid_generic(compute_factor_weekly, J_WEEKS, K_WEEKS, resample='W', ignore_fee_and_tax=False),
    START_YEAR, END_YEAR).T
print('週頻贏家組（含費）  index=J週, columns=K週  年化月均報酬')
display(週頻贏家_含費)
