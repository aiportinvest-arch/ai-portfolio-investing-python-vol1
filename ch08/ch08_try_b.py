import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
# ch08_try_b.py - 8장 실험 2: 원본 signals.LIB·zscores, evaluate.ic_series·nw_t, combine.walk_forward 를
# 그대로 실행해, 신호 22개 중 4개만 진짜인 합성 패널에서 prior/bayes/admit 가 무엇을 고르는지 본다.
# 저장소에는 아무것도 쓰지 않는다. 합성 자료이며 실제 성과가 아니다.
import ast, sys, types
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

SRC = Path(_R + r"/ai_portfolio_construction_kr/pckr")

def load(rel, names, ns):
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
G = {"__name__": "pckr_src", "np": np, "pd": pd, "dataclass": dataclass}
load("research/signals.py", {"Signal", "LIB", "BY_NAME", "RESEARCH_EXCLUDED", "zscores"}, G)
load("research/evaluate.py", {"ic_series", "nw_t"}, G)
load("research/combine.py", {"METHODS", "TAU", "walk_forward"}, G)
LIB, BY_NAME, EXC = G["LIB"], G["BY_NAME"], G["RESEARCH_EXCLUDED"]

base = [s.name for s in LIB if s.name not in EXC]
print(f"== 1) 신호 라이브러리: LIB {len(LIB)}개, 연구 제외 {len(EXC)}개({', '.join(EXC)}) -> 사용 {len(base)}개 ==")
pri = pd.Series({c: max(BY_NAME[c].prior_ic, 0) for c in base})
w = (pri / pri.sum()).sort_values(ascending=False)
print("prior 방식 결합 가중치 (사전 IC 비례, 실제 사전값):")
print("  " + " · ".join(f"{BY_NAME[c].label} {x*100:.1f}%" for c, x in w.items()))

# ---- 합성 패널: 110개 월말 x 150종목, 신호 22개 중 4개(아래 TRUE)만 다음 달 잔차수익과 관계가 있다
TRUE = ["ivol", "lowvol", "strev", "dy"]
def panel_and_Z(seed, n_months=110, n=150, edge=0.06):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2014-06-30", periods=n_months + 1, freq="ME")
    idx = pd.MultiIndex.from_product([dates[:-1], [f"T{i:03d}" for i in range(n)]], names=["date", "ticker"])
    S = pd.DataFrame(rng.normal(size=(len(idx), len(base))), index=idx, columns=base)
    y = sum(edge * S[c] for c in TRUE) + rng.normal(size=len(idx))
    P = pd.DataFrame({"member": True, "px": 1.0, "resid_fwd": y.to_numpy(),
                      "end": np.repeat(dates[1:], n)}, index=idx)
    return P, G["zscores"](S, P)

P, Z = panel_and_Z(1)
ic = G["ic_series"](Z, P)
print(f"\n== 2) 합성 패널 하나의 신호별 월 IC (110개월) ==")
tab = pd.DataFrame({"IC": ic.mean(), "NW t": [G["nw_t"](ic[c]) for c in ic]}).sort_values("NW t", ascending=False)
print(tab.head(8).round(3).to_string())
print(f"진짜 4개 평균 IC {tab.loc[TRUE, 'IC'].mean():.3f} / 가짜 18개 중 NW t >= 1.5 인 것 {int((tab.drop(TRUE)['NW t'] >= 1.5).sum())}개")

print("\n== 3) 원본 walk_forward: 마지막 달 가중치와 ic_hat (반복 6회 평균) ==")
rows = []
for r in range(6):
    P, Z = panel_and_Z(100 + r)
    for m in G["METHODS"]:
        wf = G["walk_forward"](Z, P, m)
        wl = wf["weights"].iloc[-1]
        rows.append({"rep": r, "method": m, "true_w": wl[TRUE].sum(), "n_pos": int((wl > 1e-9).sum()),
                     "true_in": int((wl[TRUE] > 1e-9).sum()), "fake_in": int((wl.drop(TRUE) > 1e-9).sum()),
                     "ic_hat": float(wf["ic_hat"].iloc[-1]),
                     "first_non_prior": next((str(d.date()) for d, x in wf["weights"].iterrows()
                                              if not np.allclose(x.to_numpy(), (pri / pri.sum()).to_numpy())), "-")})
R = pd.DataFrame(rows)
out = R.groupby("method").agg(진짜비중합=("true_w", "mean"), 사용신호수=("n_pos", "mean"), 진짜통과=("true_in", "mean"),
                              가짜통과=("fake_in", "mean"), ic_hat=("ic_hat", "mean"))
print(out.round(3).to_string())
print("prior 를 벗어난 첫 달 (반복 0):", dict(R[R.rep == 0][["method", "first_non_prior"]].values))

print("\n== 4) ic_hat 축소식 (12개월 분량의 사전 0.02) ==")
for n_, m_ in ((0, 0.0), (12, 0.05), (60, 0.05), (110, 0.05)):
    print(f"실현 IC 평균 {m_:.2f}, {n_:>3}개월 -> ic_hat {(0.02 * 12 + m_ * n_) / (12 + n_):.4f}")

print("\n== 5) 시점 규칙: DART 접수일 다음 거래일, 공매도 잔고 3거래일 전 ==")
sess = pd.bdate_range("2026-03-02", "2026-04-30").drop(pd.Timestamp("2026-03-02"))   # 03-02 대체휴일
rcept = pd.Series(pd.to_datetime(["2026-03-10", "2026-03-14", "2026-03-31", None]))
j = sess.searchsorted(rcept.fillna(pd.Timestamp("2100-01-01")))                          # fundamentals.py:71-72 와 같은 두 줄
avail = [sess[min(k + 1, len(sess) - 1)] if k < len(sess) else pd.NaT for k in j]
for a, b_ in zip(rcept, avail):
    print(f"접수 {str(a.date()) if pd.notna(a) else '없음':<10} -> 사용 가능 {str(b_.date()) if pd.notna(b_) else 'NaT (영원히 안 씀)'}")
d = pd.Timestamp("2026-03-31"); jj = sess.get_loc(d)
print(f"결정일 {d.date()} -> 공매도 잔고 기준일 {sess[max(jj - 3, 0)].date()} (SHORT_LAG=3)")
