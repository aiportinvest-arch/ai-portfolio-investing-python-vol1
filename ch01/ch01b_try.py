"""1장 실험 b: 위험자산 위주(명세 v15)의 '무죄 추정 + 속도 비대칭'과 개선 규칙(추세+변동성)을 합성 일간 자료로 돌린다.

목표 비중을 만드는 식은 rso/daily.py 의 asym_targets · improve_targets 와 같은 줄로 옮기고,
목표를 실제 비중으로 바꾸는 run_asym · run_band 는 원본 함수를 그대로 불러 쓴다. 실제 사이트 자료가 아니다.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/risk_on_off")
import numpy as np
import pandas as pd
from rso import daily
from rso.config import IMPROVE, RISK_FIRST as RF

rng = np.random.default_rng(7)
n = 252 * 25
idx = pd.bdate_range("2000-01-03", periods=n)
vol = np.where(np.arange(n) % 1500 < 1300, 0.14, 0.32) / np.sqrt(252)   # 조용한 구간과 거친 구간이 번갈아
mu = np.where(np.arange(n) % 1500 < 1300, 0.11, -0.25) / 252
r = pd.Series(rng.normal(mu, vol), index=idx)
rf = pd.Series(0.03 / 252, index=idx)

tri = (1 + r).cumprod()
rv = r.rolling(21).std() * np.sqrt(252)                                 # 21일 변동성
lr = r.rolling(252 * 5, min_periods=252).std() * np.sqrt(252)            # 장기 변동성(원본은 월간 추정을 일간에 펼침)
spike = rv > RF["vol_ratio"] * lr
below = tri < tri.rolling(RF["trend_days"], min_periods=int(RF["trend_days"] * 0.75)).mean()

# 과거 기준 목표 (asym_targets 와 같은 세 줄 — 스트레스 신호는 이 합성 자료에 없어 뺐다)
w = pd.Series(1.0, index=idx)
w = w.where(~spike, np.maximum(RF["vol_floor"], lr / rv))
w = w.where(~below, np.minimum(w, RF["trend_cut"]))
w = w.where(~(below & spike), RF["veto"])
past = w.where(lr.notna() & rv.notna())
ok_half = (tri > tri.rolling(RF["stage1_days"]).mean()) & ~spike
ok_full = ~below & ~spike

# 개선 규칙 목표 (improve_targets 의 imp_trend_vol 줄)
vm = (lr / rv).clip(upper=1.0)
tv = (vm * np.where(tri > tri.rolling(200, min_periods=150).mean(), 1.0, 0.5)).where(lr.notna() & rv.notna())

S_asym = daily.run_asym(past, ok_half, ok_full)          # 원본: 내릴 땐 즉시, 올릴 땐 두 단계
S_band = daily.run_band(tv, IMPROVE["band"])             # 원본: 10%p 넘게 바뀔 때만
def no_asym(target):                                     # 비교용: 목표를 그날그날 그대로 따라감
    return target.ffill()

def perf(wt, name):
    held = wt.shift(1).fillna(0.0)                       # 오늘 정한 비중은 다음 거래일부터 (원본 backtest 와 같은 하루 지연)
    p = held * r + (1 - held) * rf
    v = (1 + p).cumprod()
    cagr = v.iloc[-1] ** (252 / len(v)) - 1
    mdd = (v / v.cummax() - 1).min()
    trades = int((held.diff().abs() > 1e-9).sum())
    print(f"  {name:24s} 연수익 {cagr:6.2%} · 최대낙폭 {mdd:7.2%} · 평균 비중 {held.mean():5.1%} · 비중 변경 {trades:5d}회")

start = lr.first_valid_index()
k = idx >= start
print("합성 25년 일간 자료(조용한 1300일 + 거친 200일 반복). 시작", start.date())
print("RISK_FIRST:", {x: RF[x] for x in ("vol_ratio", "vol_floor", "trend_days", "trend_cut", "veto", "stage1", "stage1_days")},
      "| IMPROVE band =", IMPROVE["band"])
for wt, name in ((pd.Series(1.0, index=idx), "계속 보유"), (no_asym(past), "과거 목표 그대로(대칭)"),
                 (S_asym["비중"], "과거 + run_asym(비대칭)"), (S_band["비중"], "개선 규칙 + run_band")):
    perf(wt[k].fillna(1.0), name)

# 속도 비대칭이 실제로 걸린 날: 목표보다 실제가 낮게 머문 날
lag = (S_asym["비중"][k] < past[k] - 1e-9)
print(f"\n실제 < 목표 인 날: {int(lag.sum())}일 / {int(k.sum())}일 ({lag.mean():.1%}) · 그중 실제가 20%에 머문 날 {int((lag & (S_asym['비중'][k] <= RF['veto'] + 1e-9)).sum())}일")
# 속도 비대칭이 실제로 어떻게 움직이는지: 거친 구간 끝에서 회복기까지
seg = idx[(idx >= idx[1300 + 1500 + 160]) & (idx < idx[1300 + 1500 + 420])]
print("\n두 번째 거친 구간 끝에서 회복기까지 20거래일마다 (목표 → 실제):")
for d in seg[::20]:
    print(f"  {d.date()}  목표 {past[d]:4.0%} → 실제 {S_asym.loc[d, '비중']:4.0%}  "
          f"(200일선 아래 {bool(below[d])!s:5s} · 변동성 급등 {bool(spike[d])!s:5s})")
