import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
# ch08_try.py - 8장 실험 1: 원본 pckr 의 construct.solve / risk_model / audit 와 costs.sell_tax 를
# 그대로 불러(파일을 읽기만 하고 필요한 정의만 실행) 합성 KOSPI200 형 유니버스에 돌린다.
# 저장소에는 아무것도 쓰지 않는다. 결과는 합성 자료의 결과이며 실제 성과가 아니다.
import ast, sys, types
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np, pandas as pd, cvxpy as cp

SRC = Path(_R + r"/ai_portfolio_construction_kr/pckr")

def load(rel, names, ns):
    """원본 파일에서 이름이 names 인 최상위 def/class/대입문만 골라 ns 안에서 실행한다 (import 부작용 없음)."""
    tree = ast.parse((SRC / rel).read_text(encoding="utf-8"))
    def hit(n):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            return n.name in names
        if isinstance(n, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id in names for t in n.targets)
        return False
    exec(compile(ast.Module(body=[n for n in tree.body if hit(n)], type_ignores=[]), str(SRC / rel), "exec"), ns)
    return ns

sys.modules["pckr_src"] = types.ModuleType("pckr_src")
C = {"__name__": "pckr_src", "np": np, "pd": pd, "cp": cp, "dataclass": dataclass, "asdict": asdict}
load("models/costs.py", {"TAX_SCHEDULE", "COMMISSION", "sell_tax", "terms", "trade_cost"}, C)
load("models/construct.py", {"Params", "VARIANTS", "RiskModel", "risk_model", "audit", "solve"}, C)
Params, risk_model, solve, sell_tax = C["Params"], C["risk_model"], C["solve"], C["sell_tax"]

# ---- 합성 유니버스: 80종목, 8업종, 큰 두 종목이 지수의 약 30%·15%
rng = np.random.default_rng(20260914)
N, T = 80, 300
names = [f"K{i:03d}" for i in range(N)]
mcap = np.exp(rng.normal(0, 1.0, N)); mcap[0], mcap[1] = 0, 0
mcap = mcap / mcap.sum() * 0.55; mcap[0], mcap[1] = 0.30, 0.15
b = mcap / mcap.sum()
sectors = np.array([f"S{i % 8}" for i in range(N)]); sectors[0] = sectors[1] = "S0"
Bf = rng.normal(0, 0.006, (N, 5)); Bf[:, 0] = 0.009 + rng.normal(0, 0.002, N)
F = rng.normal(0, 1, (T, 5)); E = rng.normal(0, 1, (T, N)) * rng.uniform(0.008, 0.02, N)
ret = pd.DataFrame(F @ Bf.T + E, index=pd.bdate_range("2025-06-02", periods=T), columns=names)
d = ret.index[-1]
rm = risk_model(ret, names, d)                           # 원본: PCA 5요인 + 고유분산
res_vol = (ret - ret.mean()).std().to_numpy()
z = np.clip(rng.normal(0, 1, N), -3, 3)
alpha = 0.03 * res_vol * np.sqrt(21) * z               # backtest.inputs 와 같은 꼴: IC·σ_resid·√21·z
beta = np.clip(1 + rng.normal(0, 0.25, N), 0.2, 2.5); beta = beta - (b @ beta - 1)
spread, adv = np.full(N, 0.002), np.full(N, 5e10)
prev = np.zeros(N)                                       # 첫 구성 (회전율 제약·비용 없음)

def show(tag, p):
    r = solve(names, alpha, b, beta, sectors, rm, prev, spread, res_vol, adv, 0.002, p)
    w = r["weights"].to_numpy(); a = w - b
    print(f"{tag:<10} TE예산 {p.te_budget:.0%} 한도 ±{p.max_active:.0%}p 위험회피 {p.risk_aversion:>4g} | 상태 {r['status']:<8}"
          f" TE {r['te']*100:5.2f}%  {'(예산에 붙음)' if r['te'] > p.te_budget*0.995 else '(예산 안 걸림)'}"
          f" 종목 {int((w > 1e-4).sum()):>2} 액티브셰어 {0.5*np.abs(a).sum()*100:5.1f}%"
          f" 월알파 {alpha @ w * 1e4 - alpha @ b * 1e4:5.1f}bp 최대|w-b| {np.abs(a).max()*100:4.2f}%p 큰종목 {w[0]*100:5.2f}%(b {b[0]*100:.2f}%)")
    return r

print("== 1) 원본 construct.solve: 예산 3종 x 위험회피 5/1 (합성 80종목) ==")
for v, p in C["VARIANTS"].items():
    show(v, p)
for v, p in C["VARIANTS"].items():
    show(v + "_r1", Params(te_budget=p.te_budget, max_active=p.max_active, risk_aversion=1.0))
print("-- te4_a3 에서 위험회피만 낮춰 가며: TE 예산이 언제 걸리는가")
for ra in (5.0, 2.0, 1.0, 0.5, 0.25, 0.1):
    show(f"ra={ra}", Params(te_budget=0.04, max_active=0.03, risk_aversion=ra))

print("\n== 2) 미국판식 종목 절대 상한 6%: 같은 위험모형으로 도달 가능한 최소 TE ==")
w = cp.Variable(N); a = w - b
f = cp.hstack([rm.B.T @ a, cp.multiply(np.sqrt(rm.D), a)])
cp.Problem(cp.Minimize(cp.sum_squares(f)), [cp.sum(w) == 1, w >= 0, w <= 0.06]).solve(solver=cp.CLARABEL)
wv = np.clip(w.value, 0, None); wv /= wv.sum()
print(f"최소 TE {rm.te_ann(wv - b)*100:.2f}%  큰 종목 {wv[0]*100:.1f}% (벤치마크 {b[0]*100:.1f}%, {(wv[0]-b[0])*100:+.1f}%p)"
      f"  둘째 종목 {(wv[1]-b[1])*100:+.1f}%p  -> TE 4% 예산 안의 해 {'없음' if rm.te_ann(wv-b) > 0.04 else '있음'}")

print("\n== 3) 원본 sell_tax: 체결일 -> 결제일(T+2) 세율 ==")
load("data/calendar.py", {"CLOSURES"}, C)                # 원본 2026 휴장일 + 2024·2025 연말 휴장일(직접 적음)
hol = {"2024-12-25", "2024-12-31", "2025-01-01", "2025-12-25", "2025-12-31"} | set(C["CLOSURES"][2026])
sess = pd.DatetimeIndex([x for x in pd.bdate_range("2024-12-01", "2026-12-31") if str(x.date()) not in hol])
for t in ["2024-12-26", "2024-12-27", "2024-12-30", "2025-12-26", "2025-12-29", "2025-12-30", "2026-11-02"]:
    j = sess.searchsorted(pd.Timestamp(t)); st = sess[min(j + 2, len(sess) - 1)]
    naive = [r for s, r in C["TAX_SCHEDULE"] if pd.Timestamp(t) >= pd.Timestamp(s)][-1]
    print(f"체결 {t} -> 결제 {st.date()}  세율 {sell_tax(t, sess)*100:.2f}%  (체결일로 보면 {naive*100:.2f}%)")
