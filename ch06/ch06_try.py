import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
# ch06_try.py — 6장 실험 1: 히스테리시스, 예측 평균 대 계층 평균, 같은 상태의 ES95
# 실제 rso 패키지의 함수를 읽기 전용으로 불러 합성 자료에 돌린다(저장소에 아무것도 쓰지 않는다).
import sys
sys.dont_write_bytecode = True                      # __pycache__ 를 만들지 않는다
sys.path.insert(0, _R + r"/risk_on_off")
import numpy as np
import pandas as pd
from rso import signals, stats, pipeline

rng = np.random.default_rng(6)
print("== 1. bucket_hysteresis: 손으로 따라가기 ==")
s = pd.Series([0.62, 0.80, 0.81, 0.82, 0.30, 0.55, 0.80, 0.55, 0.80, 0.80, 0.80, 0.80])
h = signals.bucket_hysteresis(s)
print(pd.DataFrame({"점수": s, "반올림": (s * 4).round() / 4, "히스테리시스": h}).to_string())

print("\n== 2. 잡음을 키우며: 반올림만 vs 히스테리시스 (360개월, 평균 0.6) ==")
rows = []
for sd in (0.05, 0.15, 0.30):
    ch_r, ch_h, mu_r, mu_h = [], [], [], []
    for rep in range(200):
        e = np.zeros(360)
        for t in range(1, 360):                       # 약한 지속성이 있는 잡음 AR(1) 0.5
            e[t] = 0.5 * e[t - 1] + rng.normal(0, sd)
        sc = pd.Series(np.clip(0.6 + e, 0, 1))
        r = (sc * 4).round() / 4
        hy = signals.bucket_hysteresis(sc)
        ch_r.append(int((r.diff().abs() > 0).sum())); ch_h.append(int((hy.diff().abs() > 0).sum()))
        mu_r.append(r.mean()); mu_h.append(hy.mean())
    rows.append({"점수 잡음": sd, "반올림 변경": np.mean(ch_r), "반올림 평균": np.mean(mu_r),
                 "히스 변경": np.mean(ch_h), "히스 평균": np.mean(mu_h)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== 3. combine: 20개 단순 평균 vs 4계층 평균 ==")
T = 720
idx = pd.date_range("1960-01-31", periods=T, freq="ME")
sig = np.zeros(T)
for t in range(1, T):
    sig[t] = 0.9 * sig[t - 1] + rng.normal(0, 0.004)  # 진짜 기대초과수익(월), 느리게 움직임
sizes = {"1 기대보상": 3, "2 추세·폭": 5, "3 하방위험": 6, "4 경기·정책": 5}  # 19개 + 아래 1개 = 20
X, groups = {}, {}
common = {g: rng.normal(0, 1, T) for g in sizes}    # 계층마다 공통 잡음(같은 계층 변수끼리 닮음)
for g, n in sizes.items():
    for j in range(n):
        skill = 1.0 if g == "1 기대보상" else 0.0     # 실력은 기대보상 계층에만 있다
        X[f"{g[:1]}_{j}"] = skill * sig / 0.004 + 2.0 * common[g] + rng.normal(0, 1, T)
        groups[f"{g[:1]}_{j}"] = g
X["4_extra"] = 2.0 * common["4 경기·정책"] + rng.normal(0, 1, T); groups["4_extra"] = "4 경기·정책"
X = pd.DataFrame(X, index=idx)
y = pd.Series(sig + rng.normal(0, 0.04, T), index=idx)  # 다음 달 초과수익 = 신호 + 큰 잡음
y = y.shift(-1)                                          # y_t 는 t+1 달에 실현 (h=1)
Cl = signals.combine(X, y, 1, groups)                    # 계층 평균 (원본)
Cf = signals.combine(X, y, 1, None)                      # 20개 단순 평균 (groups=None 분기)
hist = y.shift(1).expanding(180).mean()                  # 비교 기준: 그때까지의 과거 평균
true = pd.Series(sig, index=idx)                         # t 시점의 진짜 신호(다음 달 기대 = 0.9×이 값)
for name, C in (("단순 평균", Cf), ("계층 평균", Cl)):
    f = C["f"]
    r2 = stats.oos_r2(f, hist, y)
    print(f"{name}: 진짜 신호와 상관 {f.corr(true):.3f} · 표본 외 R² {r2['R2_OS']:+.4f} "
          f"(CW t {r2['CW_t']:.2f}, {r2['개월']}개월)")
L = Cl["layer"]
for g in L.columns:
    print(f"  계층 {g}: 표본 외 R² {stats.oos_r2(L[g], hist, y)['R2_OS']:+.4f}")

print("\n== 4. risk_now: 변동성 군집 합성 일간 자료에서 같은 상태의 ES95 ==")
n = 252 * 60
r = np.zeros(n); v = np.full(n, 0.01 ** 2)
for t in range(1, n):                                 # GARCH(1,1): 변동성이 몰려 다닌다
    v[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.90 * v[t - 1]
    r[t] = 0.0003 + np.sqrt(v[t]) * rng.standard_t(6) / np.sqrt(1.5)
days = pd.bdate_range("1965-01-01", periods=n)
d = pd.DataFrame({"r": r, "rf": 0.00012, "proxy": False}, index=days)
m = signals.monthly_frame(d)
A = {"m": m, "d": d}
R = pipeline.risk_now(A)                              # 원본 함수 그대로
print("오늘 상태:", R["state"], "· 같은 상태(변동성+추세) 달 수:", R["n_same"])
print(f"1개월 ES95 (예금 차감): 같은 변동성 구간 {R['ES95_1m']:.2%} · 전체 {R['ES95_1m_all']:.2%}")
print(f"12개월 앞 최대낙폭: 같은 상태 중앙값 {R['mdd12_med']:.1%}, 하위10% {R['mdd12_p10']:.1%} "
      f"· 전체 중앙값 {R['mdd12_med_all']:.1%} · 역대 최악 {R['stress_mdd12']:.1%} ({R['stress_start']} 시작)")
print(R["tail"][["기간", "표본(개월)", "ES 95%", "하위 5% 수익", "손실 확률", "역사적 최악"]].round(4).to_string(index=False))
# 상태별로 나눠 보면: 세 변동성 구간마다 1개월 ES95
ex1 = (m["r"] - m["rf"]).shift(-1)
rv = m["rv21"]; q1, q2 = rv.iloc[:-12].quantile([1 / 3, 2 / 3])
lab = pd.cut(rv, [-np.inf, q1, q2, np.inf], labels=["낮음", "중간", "높음"])
es = lambda x: x.dropna().sort_values().iloc[: max(1, int(np.ceil(0.05 * x.notna().sum())))].mean()
print("변동성 구간별 1개월 ES95:", {k: f"{es(ex1[lab == k]):.2%}" for k in ["낮음", "중간", "높음"]},
      "· 전체", f"{es(ex1):.2%}")
