"""10장 실험 — HAR·HMM 변동성 판단을 합성 GARCH 자료로 다시 돌려 본다 (QLIKE, Sharpe, 회전율, 위성 기본값).

8660 연구 스크립트 research/candidates.py 의 har_forecast·hmm_filtered 와 8810 portal/alloc/plan.py 의
default_share 를 읽기 전용으로 불러 쓴다. 저장소에는 아무것도 쓰지 않는다.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys, time
sys.dont_write_bytecode = True
ROOT = _R + r""
sys.path[:0] = [ROOT + "/risk_on_off/research", ROOT + "/portal/alloc"]
import numpy as np
import pandas as pd
import candidates as cd                     # har_forecast, hmm_filtered (원본)
import plan                                 # default_share, PRINCIPLE_CAP, STAGE_MULT (원본)

# ---- 합성 자료: GARCH(1,1) + 두 국면(평온·위기), 12년. 실제 시장 아님
rng = np.random.default_rng(7)
n = 252 * 12
idx = pd.bdate_range("2010-01-04", periods=n)
crisis = np.zeros(n, bool)
for s in (700, 1900, 2600):                 # 위기 구간 세 번(각 80일)
    crisis[s:s + 80] = True
w0, a1, b1 = 2e-6, 0.06, 0.92                # 평온기 장기 연 변동성 약 16%
h = np.empty(n); z = rng.standard_normal(n); e = np.empty(n); h[0] = w0 / (1 - a1 - b1)
for t in range(n):
    if t:
        h[t] = w0 + a1 * e[t - 1] ** 2 + b1 * h[t - 1]
    e[t] = np.sqrt(h[t]) * z[t]
mult = np.where(crisis, 2.5, 1.0)            # 위기에는 변동성 2.5배, 평균 수익 음수
r = np.where(crisis, -0.003, 0.0004) + e * mult
r = pd.Series(r, index=idx)
true_vol = pd.Series(np.sqrt(h) * mult * np.sqrt(252), index=idx)

# ---- 1) QLIKE: 원본 har_forecast(월말 재추정, 확장 창) vs 최근 21일 vs (참값 σ 를 아는) 오라클
t0 = time.time()
fc, chk = cd.har_forecast(r)
y = r.rolling(21).std().shift(-21) * np.sqrt(252)
ok = fc.notna() & y.notna()
q = lambda f: float(np.mean(y[ok] ** 2 / f[ok] ** 2 - np.log(y[ok] ** 2 / f[ok] ** 2) - 1))
print("[1] QLIKE (낮을수록 좋음) — 원본 har_forecast")
print(f"  HAR {chk['QLIKE HAR']:.3f} · 최근 21일 {chk['QLIKE 최근 21일']:.3f} · 오라클(참 σ) {q(true_vol.clip(lower=.02)):.3f}"
      f" · 표본 {chk['표본 일수']:,}일")

# ---- 2) HMM: 원본 hmm_filtered (전년 말까지로 2상태 적합, 그 해는 전진 필터)
p_hi = cd.hmm_filtered(r)
hit = (p_hi > 0.5) == pd.Series(crisis, index=idx)
print(f"\n[2] HMM 고변동 확률 > 0.5 가 위기 구간과 맞은 비율 {hit[p_hi.notna()].mean():.1%} "
      f"(위기일 중 {((p_hi > .5) & crisis)[p_hi.notna()].sum()}/{(crisis & p_hi.notna()).sum()}일 포착)")

# ---- 3) 같은 자리에서 세 판단을 돌린다: 비중 → 다음 날 수익 (비용 5bp/편도)
tri = (1 + r).cumprod()
trend = pd.Series(np.where(tri > tri.rolling(200, min_periods=150).mean(), 1.0, 0.5), index=idx)
lr = r.expanding(756).std() * np.sqrt(252)                   # 장기 변동성(목표치)
W = {"계속 보유": pd.Series(1.0, index=idx),
     "C5식 HAR": ((lr / fc).clip(upper=1.0) * trend),
     "C6식 HMM": 1 - p_hi,
     "최근 21일 변동성": ((lr / (r.rolling(21).std() * np.sqrt(252))).clip(upper=1.0) * trend)}
start = fc.dropna().index[0]
me = idx.to_series().groupby(idx.to_period("M")).max()
print(f"\n[3] 비교 구간 {start:%Y-%m}~{idx[-1]:%Y-%m} (합성) · 매일 조정 vs 월말 조정")
print(f"  {'판단':10s} {'조정':4s} {'연수익':>7s} {'MDD':>7s} {'Sharpe':>7s} {'평균비중':>7s} {'회전율':>7s} {'바꾼 날/년':>9s}")
for name, w in W.items():
    for mode in ("매일", "월말"):
        x = w.loc[start:].ffill().fillna(0.0)
        if mode == "월말":
            x = x.where(x.index.isin(me.values)).ffill().fillna(x.iloc[0])
        turn = x.diff().abs().fillna(0)
        ret = x.shift(1).fillna(0) * r.loc[start:] - turn * 5e-4
        v = (1 + ret).cumprod(); yrs = len(ret) / 252
        print(f"  {name:10s} {mode:4s} {v.iloc[-1] ** (1 / yrs) - 1:7.1%} {(v / v.cummax() - 1).min():7.1%}"
              f" {ret.mean() / ret.std() * np.sqrt(252):7.2f} {x.mean():7.2f} {turn.sum() / yrs:7.1f}"
              f" {(turn > 0.01).sum() / yrs:9.1f}")

# ---- 4) 위성 기본값: 원본 plan.default_share = 원칙 상한 × 증거 단계 배수
print("\n[4] plan.default_share (원칙 상한 × 단계 배수)")
print("  " + " ".join(f"{s:>6s}" for s in ["대기", "관찰", "관찰⅔", "승격", "불가"]))
for pr in plan.PRINCIPLE_CAP:
    vals = [plan.default_share(pr, "대기"), plan.default_share(pr, "관찰"), plan.default_share(pr, "관찰", 2 / 3),
            plan.default_share(pr, "승격"), plan.default_share(pr, "불가")]
    print(f"  {pr}: " + " ".join(f"{v:6.1%}" for v in vals))
print(f"\n실행 {time.time() - t0:.1f}초")
