"""1장 실험: 위험예산 상한(rso/policy.py)을 원본 함수 그대로 불러 합성 자료로 돌린다.

실제 사이트 자료가 아니다. 저장소에는 아무것도 쓰지 않는다(바이트코드도 끈다).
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
from rso import policy, stats
from rso.config import GAMMA, POLICY_BAND, RISK_PROFILES, SAFE_FIRST

print("RISK_PROFILES =", RISK_PROFILES, "| 순위용 GAMMA =", GAMMA, "| POLICY_BAND =", POLICY_BAND)

# [1] 위험 성향 → 비중: 지금 화면 값(μ 9.2%, σ 17.3%, 표준오차 3.2%p)과 원래 책 값(μ 9.6%)
print("\n[1] w* = clip(μ/(γσ²), 0, 1) 와 보수적 w = clip((μ−se)/(γσ²), 0, 1)")
for mu, sigma, se, tag in ((0.092, 0.173, 0.032, "지금 화면"), (0.096, 0.173, 0.032, "원래 책")):
    row = []
    for name, g in RISK_PROFILES.items():
        w = np.clip(mu / (g * sigma ** 2), 0, 1)
        wc = np.clip((mu - se) / (g * sigma ** 2), 0, 1)
        row.append(f"{name}(γ={g:g}) {w:6.1%} / {wc:5.1%}")
    print(f"  {tag:5s} μ={mu:.1%}: " + " · ".join(row))

# [2] 확실성등가 CE(w) = wμ − (γ/2)w²σ² 가 최대가 되는 비중
print("\n[2] CE(w) 곡선 (μ 9.2%, σ 17.3%)")
mu, sigma = 0.092, 0.173
for g in (3.0, 5.0, 8.0):
    ws = np.linspace(0, 1, 101)
    ce = ws * mu - 0.5 * g * ws ** 2 * sigma ** 2
    print(f"  γ={g:g}: CE(100%)={ce[-1]:+.2%}  CE 최대 w={ws[ce.argmax()]:.0%} (식 {min(mu / (g * sigma**2), 1):.1%})  CE 최대값={ce.max():+.2%}")

# 합성 자료: 30년 일간(영업일), 급락 한 번
rng = np.random.default_rng(20261218)
idx = pd.bdate_range("1995-01-02", periods=252 * 30)
r = rng.normal(0.10 / 252, 0.17 / np.sqrt(252), len(idx))
r[5000:5040] -= 0.02                                   # 40일 동안 하루 −2%씩 더: 인위적 급락 구간
rf_d = pd.Series(0.03 / 252, index=idx)
s_d = pd.Series(r, index=idx)
s_m = (1 + s_d).groupby(idx.to_period("M")).prod() - 1
rf_m = (1 + rf_d).groupby(idx.to_period("M")).prod() - 1
s_m.index = s_m.index.to_timestamp("M"); rf_m.index = rf_m.index.to_timestamp("M")
print("\n합성 자료:", len(idx), "거래일,", len(s_m), "개월 · 100% 보유 일간 최대낙폭", f"{policy.max_dd_daily(s_d):.1%}",
      "· 월말 최대낙폭", f"{policy.max_dd_monthly(s_m):.1%}")
print("  stats.cer(월 초과수익, γ=3) =", f"{stats.cer((s_m - rf_m).to_numpy()):.2%}")

# [3] strategic_weight: 손실 한도별 상한 (일간 기준)
print("\n[3] policy.strategic_weight(γ=3) — 손실 한도별")
print("  한도    w_γ    w_dd   상한   묶은 쪽        w_dd 실제 낙폭   w×MDD 근사")
for lim in (-0.20, -0.30, -0.40, -0.60):
    o = policy.strategic_weight(s_m, rf_m, 3.0, lim, s_d, rf_d)
    real = policy.max_dd_daily(o["w_dd"] * s_d + (1 - o["w_dd"]) * rf_d)
    print(f"  {lim:4.0%}  {o['w_gamma']:5.1%}  {o['w_dd']:5.1%}  {o['w_auto']:5.1%}  {o['binding']:10s}  {real:8.2%}       {o['w_dd'] * o['mdd_sleeve']:7.2%}")
o = policy.strategic_weight(s_m, rf_m, 3.0, -0.30, s_d, rf_d)
print(f"  μ={o['mu']:.2%} σ={o['sigma']:.2%} se={o['se']:.2%} → w_γ={o['w_gamma']:.1%}, 보수적 {o['w_gamma_cons']:.1%} · 기준 {o['dd_basis']}")

# [4] 월말 자료만 주면(v3.1 이전): 같은 −30% 한도가 더 많은 주식을 허용한다
om = policy.strategic_weight(s_m, rf_m, 3.0, -0.30)
real_m = policy.max_dd_daily(om["w_dd"] * s_d + (1 - om["w_dd"]) * rf_d)
print(f"\n[4] 월말 기준 w_dd={om['w_dd']:.1%} (월말 MDD {om['mdd_sleeve']:.1%}) → 그 비중의 일간 실제 낙폭 {real_m:.1%}"
      f" / 일간 기준 w_dd={o['w_dd']:.1%}")

# [5] 고정 비중과 5%p 경고: 해마다 그때까지 자료로 다시 계산하면
print("\n[5] 저장일 고정 vs 해마다 재계산 (γ=5, 한도 −30%)")
fixed, warn, line = None, 0, []
for y in range(10, 30, 2):
    end = s_m.index[min(12 * y, len(s_m)) - 1]
    k = s_m.index <= end
    w_now = policy.strategic_weight(s_m[k], rf_m[k], 5.0, -0.30, s_d[s_d.index <= end], rf_d[rf_d.index <= end])["w_auto"]
    if fixed is None:
        fixed = w_now
    flag = abs(w_now - fixed) >= POLICY_BAND
    warn += flag
    line.append(f"{y}년 {w_now:.0%}{'!' if flag else ''}")
print("  고정", f"{fixed:.0%}", "|", " ".join(line), f"| 경고 {warn}회 (! = 5%p 이상 벌어짐)")

# [6] 안전자산 위주 사다리: signals.safe_first_detail 의 올리고 내리는 고리를 그대로 옮김
def ladder(target, confirm):
    levels = SAFE_FIRST["levels"]; out, cur, cnt = [], None, 0
    for v in target:
        if cur is None:
            cur = 0.0
        if v < cur:
            cur, cnt = v, 0
        elif v > cur:
            cnt += 1
            if cnt >= confirm:
                cur, cnt = levels[levels.index(cur) + 1], 0
        else:
            cnt = 0
        out.append(cur)
    return np.array(out)
print("\n[6] 사다리: 목표가 처음부터 75% 일 때 실제 비중 경로 (confirm=2):", ladder([0.75] * 8, 2).tolist())
tg = np.clip(np.round((0.45 + np.cumsum(rng.normal(0, 0.12, 240)) * 0.15) * 4) / 4, 0, 0.75)
tg = np.where(rng.random(240) < 0.08, 0.0, tg)             # 가끔 거부권(0)
for c in (1, 2, 3):
    w = ladder(tg, c)
    print(f"  confirm={c}: 단계 변경 {int((np.diff(w) != 0).sum()):3d}회 · 평균 비중 {w.mean():.1%} · 목표 평균 {tg.mean():.1%}")
