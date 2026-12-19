"""7장 실험 B: 점수 -> 알파 -> 40종목 (원본 최적화기 그대로) 과 비용 모형 (합성 자료).

원본을 읽기 전용으로 불러 쓴다: pcw2.models.construct(SleeveParams, alpha_from_score, candidates, solve_sleeve, audit),
v0.2 pcw.models.construct(RiskModel, cost_terms, trade_cost). 저장소에는 아무것도 쓰지 않는다.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/ai_portfolio_construction2")
from dataclasses import replace
import numpy as np
import pandas as pd
import cvxpy as cp
from pcw2.models.construct import SleeveParams, alpha_from_score, candidates, solve_sleeve
from pcw.models.construct import RiskModel, cost_terms, trade_cost

rng = np.random.default_rng(11)
N, K = 300, 4
syms = [f"S{i:03d}" for i in range(N)]
secs = np.array([f"G{i % 11:02d}" for i in range(N)])
cap = pd.Series(np.exp(rng.normal(0, 1.2, N)), index=syms)
wb = cap / cap.sum()                                              # 시총가중 벤치마크
beta = pd.Series(np.clip(rng.normal(1.0, 0.3, N), 0.3, 2.2), index=syms)
res_vol = pd.Series(rng.uniform(0.008, 0.03, N), index=syms)      # 일간 잔차 변동성
z = pd.Series(rng.normal(0, 1, N), index=syms)
z += 0.6 * (res_vol - res_vol.mean()) / res_vol.std()             # 점수가 높은 종목이 변동성도 약간 크다
B = np.column_stack([beta.to_numpy(), rng.normal(0, 0.5, (N, K - 1))])
F = np.array([0.01 ** 2] + [0.004 ** 2] * (K - 1))                # 일간 요인 분산
D = res_vol.to_numpy() ** 2
spread = rng.uniform(0.0002, 0.0015, N)
adv = np.exp(rng.normal(np.log(2e8), 0.8, N))
bench_sector = wb.groupby(secs).sum()
ic, ic_se = 0.015, 0.010

def run(p, alpha_kind="median", beta_s=beta, cand_filter=None):
    A = alpha_from_score(z, res_vol, ic, ic_se)
    a = A["alpha"]
    if alpha_kind == "sigma_i":                                   # 버린 방식: Grinold 의 종목별 sigma_i
        a = ic * res_vol * np.sqrt(21) * z
    cand = candidates(z, pd.Series(0.0, index=syms), p, pd.Series(secs, index=syms), bench_sector, beta_s)
    if cand_filter is not None:
        cand = [c for c in cand if cand_filter(c)]
    ix = [syms.index(c) for c in cand]
    rm = RiskModel(cand, B[ix], F, D[ix])
    rm.b_cand, rm.y0 = wb.reindex(cand).to_numpy(), B.T @ wb.to_numpy()
    res = solve_sleeve(cand, a.loc[cand].to_numpy(), beta_s.loc[cand].to_numpy(), secs[ix], bench_sector, None, rm,
                       np.zeros(len(cand)), spread[ix], res_vol.loc[cand].to_numpy(), adv[ix], p)
    w = res["weights"].reindex(syms).fillna(0.0)
    act = (w - wb).to_numpy()
    te = np.sqrt(12 * 21 * (act @ (B * F) @ B.T @ act + act @ (D * act)))
    held = w[w > 1e-4]
    rv = float((held * res_vol[held.index]).sum() / held.sum() * np.sqrt(252))
    hs, eta = cost_terms(spread, res_vol.to_numpy(), adv, p.aum)
    return {"n": len(held), "maxw": held.max(), "beta": float(w @ beta_s), "rv": rv, "te": te,
            "status": res["status"], "maxviol": res["audit"].get("max_violation"), "ok": res["audit"].get("ok"),
            "cost_bp": trade_cost(w.to_numpy(), hs, eta) * 1e4, "w": w}

print("== 3. 원본 solve_sleeve: 300종목 합성 유니버스, 신규 구축 (직전 보유 0)")
base = SleeveParams()
cases = [("기본 (상한 6%, 위험회피 10)", base, "median", beta, None),
         ("상한 8%", replace(base, max_weight=0.08), "median", beta, None),
         ("상한 4%", replace(base, max_weight=0.04), "median", beta, None),
         ("위험회피 2", replace(base, risk_aversion=2.0), "median", beta, None),
         ("sigma_i 알파 (버린 방식)", base, "sigma_i", beta, None)]
lowb = pd.Series(rng.uniform(0.6, 0.9, N), index=syms)            # 후보 전부 저베타
cases.append(("후보 베타 0.6~0.9 뿐, 벌점 밴드", base, "median", lowb, None))
print(f"  {'설정':28s} 종목  최대비중  베타   보유잔차변동성  사전TE  해상태   감사 최대위반")
for lab, p, ak, bs, cf in cases:
    r = run(p, ak, bs, cf)
    print(f"  {lab:28s} {r['n']:3d}  {r['maxw']:6.1%}  {r['beta']:.3f}  {r['rv']:12.1%}  {r['te']:6.1%}  {r['status']:8s} "
          f"{r['maxviol']:.1e} {'PASS' if r['ok'] else 'FAIL'}")
# 같은 저베타 후보를 단단한 베타 밴드로 풀면?
w = cp.Variable(N)
prob = cp.Problem(cp.Maximize(alpha_from_score(z, res_vol, ic, ic_se)["alpha"].to_numpy() @ w),
                  [cp.sum(w) == 1, w >= 0, w <= 0.06, lowb.to_numpy() @ w >= 0.97, lowb.to_numpy() @ w <= 1.03])
prob.solve(solver=cp.CLARABEL)
print(f"  {'후보 베타 0.6~0.9 뿐, 단단한 밴드':28s} 해 상태: {prob.status} (비중 없음)")

print("\n== 4. 비용 모형 (원본 cost_terms): 거래대금 5천만 달러, 일 잔차변동성 2%, 스프레드 4bp 종목을 비중 3% 새로 살 때")
print("  운용 규모        반스프레드  충격     거래액 대비  포트폴리오 대비")
for aum, lab in ((1e6, "100만 달러"), (1e8, "1억 달러"), (1e9, "10억 달러"), (5e9, "50억 달러")):
    hs, eta = cost_terms(np.array([0.0004]), np.array([0.02]), np.array([5e7]), aum)
    dw = 0.03
    imp = eta[0] * dw ** 0.5                                      # 거래액 1단위당 충격 = eta |dw|^0.5
    tot = trade_cost(np.array([dw]), hs, eta)
    print(f"  {lab:>10s}   {hs[0] * 1e4:5.1f}bp   {imp * 1e4:5.1f}bp   {(hs[0] + imp) * 1e4:6.1f}bp   {tot * 1e4:7.3f}bp")
r = run(base)
hs, eta = cost_terms(spread, res_vol.to_numpy(), adv, base.aum)
dwv = r["w"].to_numpy()
loop = sum(hs[i] * abs(dwv[i]) + eta[i] * abs(dwv[i]) ** 1.5 for i in range(N))
print(f"  합성 포트폴리오 첫 구축 비용: 벡터식 {trade_cost(dwv, hs, eta) * 1e4:.3f}bp, 반복문 {loop * 1e4:.3f}bp, 차이 {abs(loop - trade_cost(dwv, hs, eta)):.1e}")
print(f"  결측 처리: spread NaN -> 반스프레드 {cost_terms(np.array([np.nan]), np.array([0.02]), np.array([5e7]), 1e8)[0][0] * 1e4:.1f}bp, "
      f"ADV NaN -> 1e6 으로 보고 eta {cost_terms(np.array([0.0004]), np.array([0.02]), np.array([np.nan]), 1e8)[1][0]:.4f}")
