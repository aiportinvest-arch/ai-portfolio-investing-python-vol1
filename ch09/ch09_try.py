"""9장 실험 1 — 워크포워드 창·purge, 라벨 겹침 누수, 비용 손익분기, MinTRL (합성 자료만 쓴다).

8501 원본 ml4t_core(models.make_windows, backtest.run_backtest, metrics.min_trl)를 읽기 전용으로 불러 쓴다.
저장소에는 아무것도 쓰지 않는다(바이트코드도 만들지 않는다).
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/ml4t_portfolio_app")
import numpy as np
import pandas as pd
from ml4t_core import backtest as bt, metrics as mx
from ml4t_core.models import make_windows, LIVE_FREQ_MONTHS
from ml4t_core.features import HORIZON

# ---- 1) 원본 make_windows: 학습 창 끝 · 라벨 끝 · 평가 시작 사이의 간격
sess = pd.bdate_range("2006-01-03", "2026-09-15")
print(f"[1] make_windows (HORIZON={HORIZON}, LIVE_FREQ_MONTHS={LIVE_FREQ_MONTHS})")
for w in make_windows(sess):
    p_end = sess.get_loc(w.train_end)
    first = sess.searchsorted(w.test_start)
    print(f"  {w.name:13s} 학습 {w.train_start:%Y-%m-%d}~{w.train_end:%Y-%m-%d}  라벨끝 {sess[p_end + HORIZON]:%Y-%m-%d}"
          f"  평가 {sess[first]:%Y-%m-%d}~{min(w.test_end, sess[-1]):%Y-%m-%d}  간격 {first - (p_end + HORIZON)}")

# ---- 2) 라벨이 21일씩 겹칠 때 purge 길이에 따른 가짜 IC (실력 없는 '최근접 라벨' 모형)
rng = np.random.default_rng(0)
n_days, n_assets, H = 3000, 30, 21
r = rng.normal(0, 0.01, (n_days + H, n_assets))
lab = np.array([r[t + 1:t + 1 + H].sum(0) for t in range(n_days)])      # 다음 21일 누적 수익(라벨)


def leak_ic(purge, folds=8):
    ics = []
    edges = np.linspace(500, n_days, folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        last_train = a - 1 - purge                      # 학습에 쓰는 마지막 라벨의 시작일
        pred = lab[last_train]                          # '모형' = 가장 가까운 학습 라벨을 그대로 답함
        ics += [pd.Series(pred).corr(pd.Series(lab[t]), method="spearman") for t in range(a, min(a + 21, b))]
    return float(np.mean(ics))


print("\n[2] 실력 없는 모형의 평균 검증 IC (평가 창 첫 21일)")
for pg in (0, 5, 10, 21):
    print(f"  purge {pg:2d}일 → IC {leak_ic(pg):+.3f}")

# ---- 3) 원본 run_backtest: 회전율이 높은 작은 우위가 비용 몇 bp에서 사라지나
T, N = 252 * 8, 40
dates = pd.bdate_range("2016-01-01", periods=T)
cols = [f"E{i:02d}" for i in range(N)]
rng = np.random.default_rng(0)
mkt = rng.normal(0.0004, 0.009, T)                                      # 공통 시장 요인
R = pd.DataFrame(mkt[:, None] + rng.normal(0, 0.012, (T, N)), index=dates, columns=cols)
dec = bt.decision_dates(dates, dates[0], dates[-1])
IC = 0.03                                                               # 점수와 다음 달 수익의 상관(작은 우위)
targets, bench = {}, {}
for d in dec:
    nr = R.loc[d:].iloc[1:22].sum()                                     # 결정 다음 날부터 21일 수익(답)
    score = IC * (nr - nr.mean()) / nr.std() + np.sqrt(1 - IC**2) * rng.normal(0, 1, N)
    top = score.sort_values(ascending=False).index[:10]
    targets[d] = pd.Series(0.1, index=top)
    bench[d] = pd.Series(1 / N, index=cols)
print("\n[3] 비용(bps/편도)별 Sharpe — 원본 run_backtest, 합성 40종목·8년")
rows = []
for c in (0, 1, 2, 3, 5, 10, 15):
    s = bt.run_backtest(R, dates[0], dates[-1], targets, cost_bps=c)
    b = bt.run_backtest(R, dates[0], dates[-1], bench, cost_bps=c)
    rows.append((c, mx.sharpe(s.returns), mx.sharpe(b.returns), s.turnover.mean()))
    print(f"  {c:3d}bp  전략 {rows[-1][1]:.3f}  EW {rows[-1][2]:.3f}  평균 회전율 {rows[-1][3]:.2f}")
diff = [(c, a - b) for c, a, b, _ in rows]
be = next((c for c, d in diff if d <= 0), None)
print(f"  우위가 처음 0 이하가 되는 비용: {be}bp · 연 비용 부담(10bp) {rows[5][3] * 12 * 10 / 1e4:.2%}")

# ---- 4) 원본 min_trl: 'Sharpe > 0'을 95%로 말하려면 몇 거래일이 필요한가
print("\n[4] MinTRL (원본 metrics.min_trl)")
for sr in (1.0, 1.37, 2.0):
    x = pd.Series(rng.normal(sr / np.sqrt(252) * 0.01, 0.01, 5000))
    x = (x - x.mean()) / x.std() * 0.01 + sr / np.sqrt(252) * 0.01      # 표본 Sharpe를 정확히 sr로 맞춤
    print(f"  연 Sharpe {mx.sharpe(x):.2f} · 정규 꼬리 → {mx.min_trl(x):,.0f}일")
from scipy.stats import skew, kurtosis
t = rng.normal(0, 1, 5000) + np.where(rng.random(5000) < 0.015, -5.0, 0.0)   # 1.5% 확률로 큰 하락(왼쪽 꼬리)
t = pd.Series((t - t.mean()) / t.std() * 0.01 + 1.37 / np.sqrt(252) * 0.01)
print(f"  연 Sharpe {mx.sharpe(t):.2f} · 왜도 {skew(t):+.2f} 첨도 {kurtosis(t, fisher=False):.1f} → {mx.min_trl(t):,.0f}일")
print(f"  175거래일로 말할 수 있는 최소 연 Sharpe(정규): ", end="")
for sr in np.arange(1.0, 3.01, 0.05):
    x = pd.Series(rng.normal(0, 1, 5000)); x = (x - x.mean()) / x.std() * 0.01 + sr / np.sqrt(252) * 0.01
    if mx.min_trl(x) <= 175:
        print(f"{sr:.2f}")
        break
