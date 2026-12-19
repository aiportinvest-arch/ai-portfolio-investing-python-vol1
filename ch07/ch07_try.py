"""7장 실험 A: 신호 IC, prior_cz 할인, bayes 가중, 사후 선택 (합성 자료).

원본 함수를 읽기 전용으로 불러 쓴다: pcw2.research.evaluate(zs, ic_series, nw_t),
pcw2.research.signals(LIB, BY_NAME), pcw2.models.combine(PRIOR_CZ, bayes_weights).
저장소에는 아무것도 쓰지 않는다(바이트코드도 끔). 자료는 모두 난수로 만든 합성 자료다.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/ai_portfolio_construction2")
import numpy as np
import pandas as pd
from pcw2.research.evaluate import zs, ic_series, nw_t
from pcw2.research.signals import LIB, BY_NAME
from pcw2.models.combine import PRIOR_CZ, bayes_weights

rng = np.random.default_rng(7)

# ---------------------------------------------------------------- 0. 실력 0인 저베타 신호의 IC
def panel_of(y, dates, syms):
    idx = pd.MultiIndex.from_product([dates, syms], names=["date", "symbol"])
    end = np.repeat(dates + pd.offsets.MonthEnd(1), len(syms))
    return pd.DataFrame({"fwd_res_1": y.ravel(), "end_1": end}, index=idx)

def case0(mkt_mean, T=240, N=500):
    dates = pd.date_range("1995-01-31", periods=T, freq="ME")      # 모든 예측 창이 2023-09-01 전에 닫힌다
    syms = [f"S{i:03d}" for i in range(N)]
    beta = rng.uniform(0.5, 1.5, N)
    m = rng.normal(mkt_mean, 0.045, T)
    e = rng.normal(0, 0.08, (T, N))                               # 잔차수익: 신호와 무관
    raw = m[:, None] * beta[None, :] + e
    score = -beta + rng.normal(0, 0.05, N)                        # 베타가 낮을수록 높은 점수
    S = pd.Series(np.tile(score, T), index=pd.MultiIndex.from_product([dates, syms]))
    Z = pd.concat([zs(S.loc[d], None) for d in dates], keys=dates).to_frame("lowbeta")
    out = {}
    for lab, y in (("그냥 수익률", raw), ("잔차수익", e)):
        ic = ic_series(Z, panel_of(y, dates, syms))["lowbeta"]
        up = ic[m > 0].mean(); dn = ic[m <= 0].mean()
        out[lab] = (up, dn, nw_t(ic.to_numpy(), 0))
    return out

print("== 0. 실력 0인 저베타 신호: IC를 무엇으로 재는가 (500종목 x 240개월)")
for mm in (0.008, -0.005):
    print(f"  시장 월평균 {mm:+.3f}")
    for lab, (up, dn, t) in case0(mm).items():
        print(f"    {lab:7s}  상승 달 평균 IC {up:+.3f}  하락 달 평균 IC {dn:+.3f}  t {t:+.2f}")

# ---------------------------------------------------------------- 1. prior_cz 의 h 공식
R_MED, K = 0.378, 120
def h_of(r, n_post, k=K):
    return float(np.clip((n_post * r + k * R_MED) / (n_post + k), 0, 1))

print("\n== 1. 발표 뒤 생존 비율 r -> 할인 h (r* = (n r + 120 r_med)/(n + 120), 0~1로 자름)")
print("   r      n=60   n=120  n=360")
for r in (0.64, -0.08, 3.40):
    print(f"  {r:+.2f}  " + "  ".join(f"{h_of(r, n):.2f}" for n in (60, 120, 360)))
print("  같은 r=0.64 에서 K=360 이면:", "  ".join(f"{h_of(0.64, n, 360):.2f}" for n in (60, 120, 360)))

prior = pd.Series({s.name: s.prior_ic for s in LIB})
cz = pd.Series(PRIOR_CZ)
fam = pd.Series({s.name: s.family for s in LIB})
print(f"  사전 IC 합 {prior.sum():.3f} -> PRIOR_CZ 합 {cz.sum():.4f} (비율 {cz.sum() / prior.sum():.3f})")
print("  신호별 h = PRIOR_CZ / prior_ic (작은 순):",
      ", ".join(f"{k} {v:.2f}" for k, v in (cz / prior).sort_values().head(6).items()))
tab = pd.DataFrame({"prior": prior.groupby(fam).sum() / prior.sum(), "prior_cz": cz.groupby(fam).sum() / cz.sum()})
tab["변화(%p)"] = (tab["prior_cz"] - tab["prior"]) * 100
print((tab.sort_values("prior_cz", ascending=False) * [100, 100, 1]).round(1).to_string())

# ---------------------------------------------------------------- 2. bayes_weights: 겹치는 신호는 한 번만
print("\n== 2. bayes_weights (원본) - A와 B는 상관 0.9, C는 독립, 셋 다 참 IC 0.01, 사전 IC 0.02")
names = ["resmom", "sue", "ear"]                                  # 셋 다 원본 사전 IC 0.02
for T in (6, 24, 120):
    f = rng.normal(0, 0.06, T)
    A = 0.01 + f
    B = 0.01 + 0.9 * f + np.sqrt(1 - 0.81) * rng.normal(0, 0.06, T)
    C = 0.01 + rng.normal(0, 0.06, T)
    H = pd.DataFrame({"resmom": A, "sue": B, "ear": C})
    w = bayes_weights(H, names)
    pr = pd.Series({n: BY_NAME[n].prior_ic for n in names})
    post = (pr / 0.01 ** 2 + len(H) * H.mean() / H.std() ** 2) / (1 / 0.01 ** 2 + len(H) / H.std() ** 2)
    note = "사전값 그대로(12개월 미만)" if T < 12 else f"사후 IC 평균 {post.mean():.4f}"
    print(f"  {T:4d}개월  A {w['resmom']:.2f}  B {w['sue']:.2f}  C {w['ear']:.2f}   {note}")

# ---------------------------------------------------------------- 7. 결과를 보고 고르면
print("\n== 7. 실력 0인 결합 방식 k개 중 결과를 보고 최고를 고르면 (월 IC 120개월, 방식 간 상관 0.5, 2000회)")
def pick_best(k, reps=2000, T=120, rho=0.5):
    common = rng.normal(0, 0.05, (reps, T, 1))
    own = rng.normal(0, 0.05, (reps, T, k))
    ic = np.sqrt(rho) * common + np.sqrt(1 - rho) * own
    t = ic.mean(1) / (ic.std(1) / np.sqrt(T))                    # nw_t(lag 0)와 같은 식(분모 ddof 0)
    pre, best = t[:, 0], t.max(1)
    return pre.mean(), (pre > 2).mean(), best.mean(), (best > 2).mean()
for k in (6, 20):
    a, b, c, d = pick_best(k)
    print(f"  k={k:2d}  미리 정한 하나: 평균 t {a:+.2f}, t>2 {b:5.1%}  |  고른 최고: 평균 t {c:+.2f}, t>2 {d:5.1%}")
