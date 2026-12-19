"""4장 실험 2 — 매달 들여다보기와 신뢰 수열 (합성 자료, 실제 성과 아님).

confidence_sequence() 는 한국주식 앱 pckr/models/shadow.py 의 함수를 그대로 옮겼다(rho 배수만 인자로 뺐다).
미국주식 앱 pcw2 는 같은 식에 배수 60 을 쓴다.
"""
import numpy as np
import pandas as pd


def confidence_sequence(d: pd.Series, alpha: float = 0.05, rho: float | None = None, k: float = 12) -> pd.DataFrame:
    d = d.dropna()
    if d.empty:
        return pd.DataFrame(columns=["mean", "lo", "hi"])
    t = np.arange(1, len(d) + 1)
    mean = d.expanding().mean().to_numpy()
    sig = np.maximum(d.expanding().std().fillna(d.abs().mean()).to_numpy(), 1e-6)
    rho = rho if rho is not None else float(np.median(sig) ** 2 * k)
    v = t * sig ** 2
    rad = np.sqrt(2 * (v + rho) / (t ** 2) * np.log(np.sqrt((v + rho) / rho) / alpha))
    return pd.DataFrame({"mean": mean, "lo": mean - rad, "hi": mean + rad}, index=d.index)


print("== 1. 반지름 비교 (σ=1 로 고정, ρ = kσ², α=0.05)")
print(" t   CS(k=12)  CS(k=60)  한 번 보는 95%  배율(k=12)")
for t in (1, 3, 6, 12, 24, 36, 60):
    r = {}
    for k in (12, 60):
        v, rho = t * 1.0, k * 1.0
        r[k] = np.sqrt(2 * (v + rho) / t ** 2 * np.log(np.sqrt((v + rho) / rho) / 0.05))
    z = 1.96 / np.sqrt(t)
    print(f"{t:2d}   {r[12]:6.2f}σ   {r[60]:6.2f}σ      {z:5.2f}σ        {r[12] / z:4.1f}배")

print("\n== 2. 첫 달: 표준편차를 못 구하면 |차이| 를 대신 쓴다")
cs1 = confidence_sequence(pd.Series([-0.0042]))
print(f"차이 -0.42% 한 달 -> 구간 [{cs1.lo.iloc[0]:+.2%}, {cs1.hi.iloc[0]:+.2%}], 반지름 = |차이| × {(cs1.hi.iloc[0] - cs1['mean'].iloc[0]) / 0.0042:.2f}")

print("\n== 3. 실력 0 전략을 60개월 동안 매달 들여다보기 (2,000번, 월 차이 ~ N(0, 2%))")
rng = np.random.default_rng(20261218)
N, T, SD = 2000, 60, 0.02
D = rng.normal(0.0, SD, (N, T))
csum = D.cumsum(1)
t = np.arange(1, T + 1)
mean = csum / t
# 표본 표준편차(expanding, ddof=1)
sq = (D ** 2).cumsum(1)
var = np.where(t > 1, (sq - t * mean ** 2) / np.maximum(t - 1, 1), np.nan)
S = np.sqrt(np.maximum(var, 0))


def cs_lo_at(tt, k):
    """앱처럼 매달 '그때까지의 기록'만으로 다시 계산한 마지막 하한 (모든 경로를 한꺼번에)."""
    sig = S[:, :tt].copy()
    sig[:, 0] = np.abs(D[:, :tt]).mean(1)          # fillna(d.abs().mean()) — 첫 칸만 NaN
    sig = np.maximum(sig, 1e-6)
    rho = np.median(sig, 1) ** 2 * k
    v = tt * sig[:, -1] ** 2
    rad = np.sqrt(2 * (v + rho) / tt ** 2 * np.log(np.sqrt((v + rho) / rho) / 0.05))
    return mean[:, tt - 1] - rad


# 원본 함수와 같은지 한 경로로 확인
x = pd.Series(D[7, :20])
assert abs(confidence_sequence(x).lo.iloc[-1] - cs_lo_at(20, 12)[7]) < 1e-12

for start in (1, 6):
    naive = np.zeros(N, bool)
    for tt in range(max(start, 2), T + 1):
        lo = mean[:, tt - 1] - 1.96 * S[:, tt - 1] / np.sqrt(tt)
        naive |= lo > 0
    res = {}
    for k in (12, 60):
        hit = np.zeros(N, bool)
        for tt in range(start, T + 1):
            hit |= cs_lo_at(tt, k) > 0
        res[k] = hit.mean()
    print(f"{start}개월째부터 매달 확인: 보통 95% 하한 > 0 한 번이라도 {naive.mean():6.1%} | "
          f"신뢰 수열 k=12 {res[12]:5.1%} | k=60 {res[60]:5.1%}")

once = mean[:, -1] - 1.96 * S[:, -1] / np.sqrt(T) > 0
print(f"(비교) 60개월째 한 번만 보는 보통 95% 하한 > 0: {once.mean():.1%}")

print("\n== 4. 실력이 있는 전략 (월 평균 +0.5%, sd 2%): 언제 하한이 0을 넘나")
D2 = rng.normal(0.005, SD, (N, T))
for k in (12, 60):
    first = np.full(N, np.nan)
    D, csum = D2, D2.cumsum(1)                     # cs_lo_at 이 쓰는 전역 배열을 새 자료로 바꾼다
    mean = csum / t
    sq = (D ** 2).cumsum(1)
    var = np.where(t > 1, (sq - t * mean ** 2) / np.maximum(t - 1, 1), np.nan)
    S = np.sqrt(np.maximum(var, 0))
    hit = np.zeros(N, bool)
    for tt in range(1, T + 1):
        now = cs_lo_at(tt, k) > 0
        first[now & ~hit] = tt
        hit |= now
    print(f"k={k}: 60개월 안에 우위 입증 {hit.mean():5.1%}, 입증된 경로의 첫 달 중앙값 {np.nanmedian(first):.0f}개월")
