"""9장 실험 2 — 가드레일 v1(guarded_weights), 상관만 수축하는 공분산(_lw_cov), 킬 게이트 판정 (합성 자료만).

8501 원본 ml4t_core.guardrails·metrics 를 읽기 전용으로 불러 쓴다. 저장소에는 아무것도 쓰지 않는다.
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
from sklearn.covariance import LedoitWolf
from ml4t_core import guardrails as gr, metrics as mx

rng = np.random.default_rng(3)
T = 400
dates = pd.bdate_range("2025-01-01", periods=T)
# 연 변동성: SPY 16%, 성장주 24%, 반도체 35%, 바이오 30%, 금 15%, 원유 40%, 천연가스 70%, 장기채 15%, BIL 0.3%
vol = {"SPY": .16, "QQQ": .24, "SMH": .35, "XBI": .30, "GLD": .15, "USO": .40, "UNG": .70, "TLT": .15, "BIL": .003}
names = list(vol)
mkt = rng.normal(0, 1, T)
R = pd.DataFrame({s: (0.6 * mkt + 0.8 * rng.normal(0, 1, T)) * v / np.sqrt(252) for s, v in vol.items()}, index=dates)
R["BIL"] = 0.0002 + rng.normal(0, 0.00005, T)                          # 일 0.02% 안팎(연 5% 남짓)
p = T - 1

# ---- 1) 원본 _lw_cov 와 '수익률 그대로 Ledoit-Wolf' 의 연 변동성 비교
X = R.iloc[-252:][["SPY", "UNG", "TLT", "GLD"]]
raw = LedoitWolf().fit(X.to_numpy()).covariance_ * 252
fix = gr._lw_cov(X)
print("[1] 연 변동성: 표본 / 수익률 그대로 LW / 원본 _lw_cov(상관만 수축)")
for i, s in enumerate(X.columns):
    print(f"  {s:4s} {X[s].std() * np.sqrt(252):6.1%}  {np.sqrt(raw[i, i]):6.1%}  {np.sqrt(fix.loc[s, s]):6.1%}")

# ---- 2) 원본 guarded_weights: 점수 → 허들 → z/σ → 상한 → SPY 대비 위험 한도 → 남는 몫은 BIL
scores = pd.Series({"UNG": 0.050, "USO": 0.040, "SMH": 0.035, "XBI": 0.030, "QQQ": 0.020, "GLD": 0.004,
                    "TLT": -0.002, "SPY": 0.010, "BIL": 0.001})
w, diag = gr.guarded_weights(scores, "lgbm_mse", 6, R, p)
pd.set_option("display.width", 160)
print(f"\n[2] guarded_weights(top_k=6) · SPEC_HASH {gr.SPEC_HASH} · rf21 {diag['rf21']:.3%}")
print(diag["trail"].round(4).to_string())
print(f"  위험 한도 배율 {diag['scale']:.3f}  (σp {diag['sig_p']:.1%} vs σSPY {diag['sig_spy']:.1%}, "
      f"CVaR {diag['cvar_p']:.2%} vs {diag['cvar_spy']:.2%})")
print("  최종 비중:", {k: round(v, 4) for k, v in w.items()}, " 합계", round(w.sum(), 6))

# ---- 3) 상한 초과분을 BIL 로 보내기(원본) vs 남은 종목에 다시 나누기 — 예측 변동성 비교
risky = w.drop("BIL", errors="ignore")
alt = diag["trail"]["② 허들 후"].copy()
for _ in range(50):                                                    # 다시 나누기: 상한 15%를 넘은 몫을 나머지에 비례 배분
    over = (alt - 0.15).clip(lower=0)
    if over.sum() < 1e-12:
        break
    alt = alt.clip(upper=0.15)
    room = alt[(alt < 0.15) & (alt > 0)]
    alt[room.index] += over.sum() * room / room.sum()
cov = gr._lw_cov(R.iloc[-252:][list(alt.index)])
sig = lambda v: float(np.sqrt(v.to_numpy() @ cov.loc[v.index, v.index].to_numpy() @ v.to_numpy()))
print(f"\n[3] 위험자산 합계·예측 변동성: BIL로 보냄 {risky.sum():.1%}·{sig(risky):.1%} / 다시 나눔 {alt.sum():.1%}·{sig(alt):.1%}")

# ---- 4) 원본 cap_turnover: 흘러간 장부에서 목표로 최대 1.0만 이동
book = pd.Series({"SPY": 0.5, "TLT": 0.5})
t, want, done = gr.cap_turnover(w, book)
print(f"\n[4] cap_turnover: 원하는 거래 {want:.2f} → 실행 {done:.2f}; 실행 뒤 비중", {k: round(v, 3) for k, v in t.items()})

# ---- 5) 킬 게이트(app.py·eval_8501.py 와 같은 식): 검증 Sharpe 95% 하한 ≤ 0 또는 홀드아웃 Sharpe 차 상한 < 0 → retire
def verdict(val_r, hold_r, hold_b, live_r):
    lo, _ = mx.sharpe_ci(val_r)
    pdh = mx.paired_diff(hold_r, hold_b)
    v = "retire" if (pdh["hi"] < 0 or lo <= 0) else ("pause" if mx.sharpe(live_r) < 0 else "retain")
    return v, lo, pdh


print("\n[5] 킬 게이트 (검증 2,012일 · 홀드아웃 501일 · 라이브 175일, 합성)")
for name, val_sr, gap in [("약한 모형", 0.55, -0.6), ("좋은 모형", 1.20, +0.3)]:
    g = np.random.default_rng(11)
    val = pd.Series(g.normal(val_sr / np.sqrt(252) * 0.01, 0.01, 2012))
    b = pd.Series(g.normal(1.4 / np.sqrt(252) * 0.008, 0.008, 501))
    h = 0.8 * b + pd.Series(g.normal((gap + 0.3) / np.sqrt(252) * 0.006, 0.006, 501))
    live = pd.Series(g.normal(1.37 / np.sqrt(252) * 0.01, 0.01, 175))
    v, lo, pdh = verdict(val, h, b, live)
    print(f"  {name}: 검증 Sharpe {mx.sharpe(val):.2f} 하한 {lo:+.2f} · 홀드아웃 차 {pdh['diff']:+.2f} "
          f"[{pdh['lo']:+.2f}, {pdh['hi']:+.2f}] · 라이브 {mx.sharpe(live):.2f} → {v}")
