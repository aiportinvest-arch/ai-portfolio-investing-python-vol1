"""2장 실험: 합성 일간 자료에 8660 원본 함수(rule_weights, simulate, metrics, paired_bootstrap, verdict)를 그대로 돌린다.
실제 시장 자료가 아니다. 원본 저장소에는 아무것도 쓰지 않는다(바이트코드 저장 끔).
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import ast, sys
sys.dont_write_bytecode = True
ROOT = _R + r"/risk_on_off"
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from rso import backtest as bt, signals, stats as st
from rso.config import BENCH_KEYS, RULES, GAMMA

# 원본 pipeline.py 를 import 하지 않고(데이터 모듈까지 끌려온다) 두 함수의 소스만 읽어 실행한다.
src = open(ROOT + "/rso/pipeline.py", encoding="utf-8").read()
ns = {"np": np, "pd": pd, "RULES": RULES}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("verdict", "_with_dates"):
        exec(compile(ast.Module([node], []), "pipeline.py", "exec"), ns)
verdict, with_dates = ns["verdict"], ns["_with_dates"]

# ---- 합성 자료: 40년 일간, 평온(연 15%)·불안(연 35%) 두 국면, 불안 국면은 평균이 음수
rng = np.random.default_rng(7)
idx = pd.bdate_range("1986-01-01", periods=252 * 40)
state = np.zeros(len(idx), int)
for t in range(1, len(idx)):
    p_stay = 0.995 if state[t - 1] == 0 else 0.98
    state[t] = state[t - 1] if rng.random() < p_stay else 1 - state[t - 1]
mu = np.where(state == 0, 0.16, -0.10) / 252
sd = np.where(state == 0, 0.14, 0.30) / np.sqrt(252)
rf = (0.035 + 0.015 * np.sin(np.arange(len(idx)) / 252 / 6)) / 252   # 예금 금리 2~5% 사이를 천천히 오간다
d = pd.DataFrame({"r": mu + sd * rng.standard_t(5, len(idx)) / np.sqrt(5 / 3),
                  "rf": rf, "proxy": False}, index=idx)

m = signals.monthly_frame(d)                                  # 원본: 월말 총수익지수·rv21 등
macro = pd.DataFrame({"UNRATE": 5.0}, index=m.index)           # gtt 용 더미(실업률 고정)
fc1 = pd.DataFrame(np.nan, index=m.index, columns=["weight", "y", "f", "hist_mean"])
W = signals.rule_weights(m, macro, fc1)                       # 원본 비중 함수
keys = ["buy_hold", "deposit", "mix50", "sma10", "voltarget", "tsmom12"]

def run(k, cost_bp=5.0, tax=False, exempt=0.0):
    sim = bt.simulate(d, with_dates(W[k], m), cost_bp=cost_bp, tax=tax, exempt=exempt)
    return sim, bt.monthly_returns(sim)

sims, rets = {}, {}
for k in keys:
    sims[k], rets[k] = run(k)
a = max(r.index[0] for r in rets.values())                    # 모든 규칙이 값을 갖는 공통 구간
cut = lambda r: r[r.index >= a]
rf_m = m["rf"]
ex = lambda r: (r - rf_m.reindex(r.index)).to_numpy()

print(f"[A] 합성 40년, 공통 구간 {a:%Y-%m} ~ {rets['buy_hold'].index[-1]:%Y-%m}, 편도 5bp, γ={GAMMA}")
print(f"{'규칙':10s} {'CAGR':>7s} {'변동성':>7s} {'최대낙폭':>8s} {'샤프':>6s} {'CER':>7s} {'회전/년':>7s} {'세후ΔCAGR':>9s}")
rows = {}
tax_bh = cut(run("buy_hold", tax=True, exempt=0.025)[1])
for k in keys:
    mt = st.metrics(cut(rets[k]), rf_m, sims[k], cut(rets["buy_hold"]))
    rt = cut(run(k, tax=True, exempt=0.025)[1])
    rows[k] = mt
    sh = f"{mt['샤프']:6.2f}" if mt["변동성"] > 0.01 else f"{'—':>6s}"   # 예금은 초과수익이 0이라 샤프가 뜻이 없다
    print(f"{k:10s} {mt['CAGR']:7.2%} {mt['변동성']:7.2%} {mt['최대낙폭']:8.2%} {sh} "
          f"{mt['CER']:7.2%} {mt['회전율/년']:7.2f} {st.cagr(rt) - st.cagr(tax_bh):+9.2%}")

print("\n[B] 판정 (원본 verdict, 블록 부트스트랩 2000회)")
bench_cer = {b: st.cer(ex(cut(rets[b]))) for b in BENCH_KEYS}
for k in ["sma10", "voltarget", "tsmom12"]:
    bs = st.paired_bootstrap(cut(rets[k]), cut(rets["buy_hold"]), rf_m)
    row = {**rows[k], "보유 최대낙폭": rows["buy_hold"]["최대낙폭"], "ΔCAGR": bs["point"]["ΔCAGR"]}
    v, why = verdict(k, bs, None, row, bench_cer)
    print(f"{k:10s} → {v}  | " + " · ".join(why))

print("\n[C] 편도 비용별 CER (예금 대비, %p)")
print(f"{'규칙':10s} " + " ".join(f"{c:>7.0f}bp" for c in (0, 5, 20, 50)))
for k in ["buy_hold", "mix50", "sma10", "voltarget", "tsmom12"]:
    vals = [st.cer(ex(cut(run(k, cost_bp=c)[1]))) for c in (0, 5, 20, 50)]
    print(f"{k:10s} " + " ".join(f"{v * 100:+9.2f}" for v in vals))

print("\n[D] γ를 바꾸면 순위가 바뀐다 (CER = 12·(평균 − γ/2·분산))")
for g in (2, 3, 5, 8):
    c = {k: 12 * (ex(cut(rets[k])).mean() - 0.5 * g * ex(cut(rets[k])).var(ddof=1)) for k in keys}
    top = sorted(c, key=c.get, reverse=True)[:3]
    print(f"γ={g}: " + ", ".join(f"{k} {c[k]:+.2%}" for k in top))
assert abs(st.cer(ex(cut(rets["sma10"]))) - 12 * (ex(cut(rets["sma10"])).mean() - 1.5 * ex(cut(rets["sma10"])).var(ddof=1))) < 1e-12
print("검산: γ=3 수식값 == stats.cer 값")
