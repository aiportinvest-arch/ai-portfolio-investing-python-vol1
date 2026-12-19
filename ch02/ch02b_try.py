"""2장 실험 b: 체결 지연(exec_schedule), 빈칸을 예금으로 읽는 실수, 마지막 날 청산 과세, 정기예금 중도해지.
합성 자료이며 원본 함수(rso.backtest, rso.signals, rso.stats)를 읽기 전용으로 import 해서 쓴다.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/risk_on_off")
import numpy as np, pandas as pd
from rso import backtest as bt, signals, stats as st

rng = np.random.default_rng(11)
idx = pd.bdate_range("2000-01-03", periods=252 * 20)
r = rng.normal(0.08 / 252, 0.16 / np.sqrt(252), len(idx))
r[20:190] -= 0.50 / 170                      # 첫 해에 약 −40% 하락을 심는다 (10개월 평균이 생기기 전)
d = pd.DataFrame({"r": r, "rf": 0.03 / 252, "proxy": False}, index=idx)
m = signals.monthly_frame(d)

def with_dates(w):                           # pipeline._with_dates 와 같은 세 줄
    s = w.dropna().copy()
    s.attrs["dates"] = pd.DatetimeIndex(m.loc[s.index, "date"])
    return s

# [1] 체결 지연: 월말 신호일 t → 체결일 t+1 → 새 비중의 수익은 t+2 부터
w = pd.Series([1.0, 0.0, 1.0], index=m.index[12:15])
tgt = bt.exec_schedule(d.index, with_dates(w)).dropna()
print("[1] exec_schedule: 신호일 → 체결일")
for sd_, (ed, v) in zip(with_dates(w).attrs["dates"], tgt.items()):
    print(f"  신호 {sd_:%Y-%m-%d}  체결 {ed:%Y-%m-%d}  목표 비중 {v:.0%}")

# [2] .where(sma.notna()) 를 지우면(빈칸 → 0 = 예금) 생기는 가짜 성과
tri = m["tri"]; sma = tri.rolling(10).mean()
w_ok = (tri > sma).astype(float).where(sma.notna())          # 원본과 같은 줄
w_bad = (tri > sma).astype(float)                            # notna 조건을 뺀 줄: 첫 9개월이 0(예금)
bh = bt.simulate(d, with_dates(pd.Series(1.0, index=m.index)))
print("\n[2] 10개월선, 첫 해 약 −40% 하락을 심은 20년 합성 자료 (같은 시작일 계속 보유와 비교)")
for name, ww in (("원본(빈칸 유지)", w_ok), ("빈칸=예금(실수)", w_bad), ("계속 보유", pd.Series(1.0, index=m.index))):
    s = bt.simulate(d, with_dates(ww))
    first = s["value"].loc[:"2000-10-31"]
    y1 = f"{first.iloc[-1] / first.iloc[0] - 1:+7.2%}" if len(first) > 1 else "  (기록 없음)"
    mr_ = bt.monthly_returns(s)
    b_ = bt.monthly_returns(bh).reindex(mr_.index)
    print(f"  {name:14s} 시작 {s.index[0]:%Y-%m-%d}  첫 10개월 {y1}  최대낙폭 {st.max_dd(s['value']):7.2%}  "
          f"같은 구간 보유 대비 연수익 {st.cagr(mr_) - st.cagr(b_):+6.2%}")

# [3] 세금: 연말 정산 + 마지막 날 전량 청산
print("\n[3] 세전·세후 (양도세 22%, 이자세 15.4%, 공제 0.025 = 250만/1억)")
for name, ww in (("계속 보유", pd.Series(1.0, index=m.index)), ("10개월선", w_ok)):
    pre = bt.simulate(d, with_dates(ww))
    post = bt.simulate(d, with_dates(ww), tax=True, exempt=0.025)
    print(f"  {name:8s} 세전 CAGR {st.cagr(bt.monthly_returns(pre)):6.2%}  세후 {st.cagr(bt.monthly_returns(post)):6.2%}  "
          f"마지막 날 수익 {post['ret'].iloc[-1]:+7.2%}  거래 일수 {(post['trade'] > 0).sum()}")

# [4] 정기예금 중도해지: 3개월 미만 예금 구간 이자의 50% 상실
mr = bt.monthly_returns(bt.simulate(d, with_dates(w_ok)))
et = bt.early_termination(mr, w_ok, m["rf"])
held = 1 - w_ok.reindex(mr.index.shift(-1, freq="ME")).fillna(1.0).to_numpy()
runs, cur = [], 0
for h in held:
    if h > 1e-6:
        cur += 1
    elif cur:
        runs.append(cur); cur = 0
print("\n[4] 10개월선의 예금 구간 길이(개월) 분포:", {int(k): int(v) for k, v in pd.Series(runs).value_counts().sort_index().items()})
print(f"  중도해지 반영 전 CAGR {st.cagr(mr):6.2%} → 반영 후 {st.cagr(et):6.2%} "
      f"(차이 {st.cagr(et) - st.cagr(mr):+.3%}p)")
