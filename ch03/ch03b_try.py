"""3장 실험 b: PBO(CSCV), 확장창 회귀의 '실현된 쌍만' 규칙, 워크포워드 purge 간격.
원본 ml4t_core.metrics.pbo_cscv, ml4t_core.models.make_windows, rso.signals.expanding_univariate / rada_gate 를
읽기 전용으로 import 한다. 합성 자료.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/ml4t_portfolio_app")
sys.path.insert(0, _R + r"/risk_on_off")
import numpy as np, pandas as pd
from ml4t_core import metrics as mx
from ml4t_core.models import make_windows
from ml4t_core.features import HORIZON
from rso import signals

rng = np.random.default_rng(5)
idx = pd.bdate_range("2016-01-01", "2023-12-31")
blocks = pd.Series(idx.year, index=idx)             # 앱과 같이 '연도 = 폴드' 8개

def pbo_once(skill_sr, n=20):
    x = rng.normal(0, 0.01, (len(idx), n))
    if skill_sr:
        x[:, 0] += skill_sr / np.sqrt(252) * 0.01      # 후보 0번만 연 Sharpe skill_sr 만큼 실력
    return mx.pbo_cscv(pd.DataFrame(x, index=idx), blocks)

print("[A] PBO, 후보 20개 · 8폴드(70분할) · 30회 반복 평균")
for s in (0.0, 0.5, 1.0, 2.0):
    out = [pbo_once(s) for _ in range(30)]
    print(f"  실력 있는 후보의 연 Sharpe {s:.1f}: PBO {np.mean([o['pbo'] for o in out]):.2f}  "
          f"(분할 수 {out[0]['n_splits']}, 로짓 평균 {np.mean([o['logits'].mean() for o in out]):+.2f})")

print("\n[B] 후보 수가 많아지면 (실력 0, 30회 평균)")
for n in (5, 20, 84):
    print(f"  후보 {n:3d}개: PBO {np.mean([pbo_once(0.0, n)['pbo'] for _ in range(30)]):.2f}")

print("\n[C] 폴드가 4개 미만이면 숫자를 내지 않는다:",
      mx.pbo_cscv(pd.DataFrame(rng.normal(size=(300, 3))), pd.Series([0, 1, 2] * 100))["pbo"])

# [D] expanding_univariate: t 시점 예측이 s ≤ t-h 쌍만 쓰는지 직접 OLS 로 확인
T, h = 300, 3
x = pd.Series(rng.normal(size=T), index=pd.period_range("2000-01", periods=T, freq="M").to_timestamp("M"))
y = 0.3 * x.shift(0) + rng.normal(size=T) * 0.5
y = y.rolling(h).sum().shift(-h)                      # y_s = s+1..s+h 의 합 (t 시점엔 s+h ≤ t 만 실현)
f = signals.expanding_univariate(x, y, h, min_n=60)
t = 250
s_ok = np.arange(0, t - h + 1)
b, a = np.polyfit(x.iloc[s_ok], y.iloc[s_ok], 1)
s_bad = np.arange(0, t + 1)
b2, a2 = np.polyfit(x.iloc[s_bad][y.iloc[s_bad].notna()], y.iloc[s_bad].dropna(), 1)
print(f"\n[D] t={t}, h={h}: 원본 예측 {f.iloc[t]:+.6f} | 쌍 s≤t-h 직접 OLS {a + b * x.iloc[t]:+.6f} | "
      f"아직 실현 안 된 쌍까지 쓴 OLS {a2 + b2 * x.iloc[t]:+.6f}")

# [E] rada_gate 의 .shift(1): 끝의 한 칸 미루기를 빼면 이번 달 오차로 이번 달 비중을 정하게 된다
n = 240
fc = pd.DataFrame({"y": rng.normal(0, 0.04, n)}, index=x.index[:n])
fc["f"] = fc["y"] * 0.0 + rng.normal(0, 0.01, n)       # 예측력이 없는 예측
fc["hist_mean"] = 0.005
fc["weight"] = 1.0
g = signals.rada_gate(fc)
e_m, e_b = (fc.y - fc.f) ** 2, (fc.y - fc.hist_mean) ** 2
r2_now = 1 - e_m.rolling(60).sum() / e_b.rolling(60).sum()
print(f"[E] rada_gate: 예측 비중을 쓴 달 {int((g == 1).sum())}개 / 판정 가능 {int(g.notna().sum())}개, "
      f"shift 없이 계산한 R²와 shift 한 R²가 다른 달 {int(((r2_now > 0) != (r2_now.shift(1) > 0))[g.notna()].sum())}개")

# [F] make_windows: 8폴드 + 홀드아웃의 purge 간격(거래일)
sess = pd.bdate_range("2005-01-03", "2026-06-30")
print(f"\n[F] make_windows (HORIZON={HORIZON})")
for w in make_windows(sess)[:3] + make_windows(sess)[8:9]:
    p_end = sess.get_loc(w.train_end)
    first = sess.searchsorted(w.test_start)
    print(f"  {w.name:9s} 학습 {w.train_start:%Y-%m-%d}~ 마지막 라벨 시작 {w.train_end:%Y-%m-%d} "
          f"→ 라벨 끝 {sess[p_end + HORIZON]:%Y-%m-%d}, 평가 시작 {sess[first]:%Y-%m-%d}, 간격 {first - (p_end + HORIZON)}")
