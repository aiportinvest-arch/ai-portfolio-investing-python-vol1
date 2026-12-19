"""3장 실험: 실력이 0인 전략 N개 중 1등을 고르면 Sharpe·PSR·DSR이 어떻게 보이나.
8501 원본 ml4t_core.metrics(psr, dsr, min_trl, expected_max_sharpe)를 읽기 전용으로 import 한다. 합성 자료.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/ml4t_portfolio_app")
import numpy as np, pandas as pd
from scipy.stats import norm
from ml4t_core import metrics as mx

PPY = mx.PPY
print("[A] 실력 0인 독립 후보 N개 중 1등의 기대 Sharpe (σ_SR = 1/√8 ≈ 0.354, 8년 자료)")
for n in (10, 84, 166, 1000):
    br = (1 - mx.EULER) * norm.ppf(1 - 1 / n) + mx.EULER * norm.ppf(1 - 1 / (n * np.e))
    print(f"  N={n:5d}  대괄호 값 {br:5.2f}  기대 최고 연 Sharpe {br / np.sqrt(8):5.2f}")

def trial(n, years, rng, dist="normal"):
    T = int(252 * years)
    if dist == "normal":
        x = rng.normal(0, 0.01, (T, n))
    else:                                     # 자유도 3인 t분포를 같은 분산으로 맞춘다
        x = rng.standard_t(3, (T, n)) * 0.01 / np.sqrt(3)
    sr = x.mean(0) / x.std(0, ddof=1) * np.sqrt(PPY)
    best = pd.Series(x[:, sr.argmax()])
    p = mx.psr(best)
    q = mx.dsr(best, sr)[0] if n > 1 else p
    return sr.max(), p, q, mx.dsr(best, sr)[1] if n > 1 else 0.0

print("\n[B] 실력 0, 8년 일간, 100회 반복 평균")
print(f"  {'N':>4s} {'최고 Sharpe':>10s} {'PSR':>6s} {'DSR':>6s} {'SR*':>6s} {'PSR>0.95 비율':>12s}")
rng = np.random.default_rng(3)
for n in (1, 10, 84, 166):
    res = np.array([trial(n, 8, rng) for _ in range(100)])
    print(f"  {n:4d} {res[:, 0].mean():+10.2f} {res[:, 1].mean():6.2f} {res[:, 2].mean():6.2f} "
          f"{res[:, 3].mean():6.2f} {(res[:, 1] > 0.95).mean():12.0%}")

print("\n[C] 기록 길이를 줄이면 (N=84, 100회 평균)")
for yrs in (2, 4, 8, 16):
    res = np.array([trial(84, yrs, rng) for _ in range(100)])
    print(f"  {yrs:2d}년  최고 Sharpe {res[:, 0].mean():+.2f}  PSR {res[:, 1].mean():.2f}  DSR {res[:, 2].mean():.2f}")

print("\n[D] 같은 Sharpe, 다른 꼬리: 연 Sharpe 0.574를 맞춘 2,011일 수익 두 개")
def scaled(x, target=0.574):
    x = x - x.mean()
    return pd.Series(x + target / np.sqrt(PPY) * x.std(ddof=1))
z = scaled(rng.normal(0, 0.01, 2011))
crash = rng.normal(0, 0.01, 2011); crash[rng.choice(2011, 12, replace=False)] -= 0.06   # 가끔 큰 손실(음의 왜도)
c = scaled(crash)
from scipy.stats import skew, kurtosis
for name, x in (("정규", z), ("가끔 큰 손실", c)):
    print(f"  {name:8s} Sharpe {mx.sharpe(x):.3f}  왜도 {skew(x):+.2f}  첨도 {kurtosis(x, fisher=False):5.2f}  "
          f"PSR {mx.psr(x):.3f}  MinTRL {mx.min_trl(x):,.0f}일")

print("\n[E] 최소 트랙레코드 손계산과 원본 함수 (정규 가정, SR*=0)")
sr_d = 0.574 / np.sqrt(PPY)
print(f"  하루 Sharpe {sr_d:.4f}  손계산 1+(1.645/SR)^2 = {1 + (norm.ppf(0.95) / sr_d) ** 2:,.0f}일  "
      f"원본 min_trl(정규 표본) = {mx.min_trl(z):,.0f}일")
for star in (0.0, 0.27, 0.574):
    print(f"  SR* = {star:.3f} 일 때 min_trl = {mx.min_trl(z, star):,.4g}일")
