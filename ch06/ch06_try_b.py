import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
# ch06_try_b.py — 6장 실험 2: 독립 위험통제(risk_override), 안전자산 위주 사다리(safe_first_detail),
# 인하 폭 제한과 확인 횟수의 대가, sma10 변경 문턱 공식. 원본 rso 함수를 읽기 전용으로 부른다.
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, _R + r"/risk_on_off")
import numpy as np
import pandas as pd
from rso import signals

print("== 1. risk_override: 스트레스 신호 수 → 상한 ==")
k = [0, 1, 2, 3, 1, 2, 1, 1, 0, 2, 0, 1]             # 달마다 켜진 신호 수(손으로 만든 값)
ix = pd.date_range("2020-01-31", periods=len(k), freq="ME")
m = pd.DataFrame({"rv21": 0.1, "rv252": 0.1, "dd252": 0.0}, index=ix)
X = pd.DataFrame({"breadth_ma": 0.6, "credit": 1.0}, index=ix)
# 신호 수를 맞추기 위해 '변동성 급등'과 '낙폭' 두 칸만 켜고 끈다(3개 이상은 산업 확산도 켠다)
m.loc[[i for i, v in zip(ix, k) if v >= 1], "rv21"] = 0.2
m.loc[[i for i, v in zip(ix, k) if v >= 2], "dd252"] = -0.15
X.loc[[i for i, v in zip(ix, k) if v >= 3], "breadth_ma"] = 0.2
flags = signals.stress_flags(m, X)
cap = signals.risk_override(m, X)
print(pd.DataFrame({"신호 수": flags.sum(axis=1).values, "상한": cap.values}, index=ix.strftime("%Y-%m")).T.to_string())

print("\n== 2. 인하 폭 제한: 1.0에서 갑자기 0이 되면 ==")
s = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
print("bucket_hysteresis:", signals.bucket_hysteresis(s).tolist(), "(한 번에 최대 두 단계 = 0.5씩)")

def hyst(score, need=2, max_down=0.5):                # 원본과 같은 구조, 매개변수만 바꿀 수 있게 옮긴 것
    out, cur, pend = [], None, 0
    for v in score:
        b = round(v * 4) / 4
        if cur is None: cur = b
        elif b < cur: cur, pend = max(b, cur - max_down), 0
        elif b > cur:
            pend += 1
            if pend >= need: cur, pend = cur + 0.25, 0
        else: pend = 0
        out.append(cur)
    return np.array(out)

rng = np.random.default_rng(16)
print("\n== 3. 확인 횟수(need)와 평균 비중 (잡음 0.15, 360개월, 200회 평균) ==")
res = {1: [], 2: [], 3: []}
for rep in range(200):
    e = np.zeros(360)
    for t in range(1, 360): e[t] = 0.5 * e[t - 1] + rng.normal(0, 0.15)
    sc = np.clip(0.6 + e, 0, 1)
    assert np.allclose(hyst(sc), signals.bucket_hysteresis(pd.Series(sc)).to_numpy())  # 옮긴 것이 원본과 같은지
    for need in res:
        w = hyst(sc, need)
        res[need].append(((np.abs(np.diff(w)) > 0).sum(), w.mean()))
for need, v in res.items():
    a = np.array(v)
    print(f"need={need}: 변경 {a[:,0].mean():6.1f}회 · 평균 비중 {a[:,1].mean():.3f}")

print("\n== 4. safe_first_detail: 합성 일간 40년 → 월말 사다리 ==")
n = 252 * 40
r = np.zeros(n); vv = np.full(n, 0.01 ** 2)
for t in range(1, n):
    vv[t] = 2e-6 + 0.08 * r[t - 1] ** 2 + 0.90 * vv[t - 1]
    r[t] = 0.00035 + np.sqrt(vv[t]) * rng.standard_t(6) / np.sqrt(1.5)
d = pd.DataFrame({"r": r, "rf": 0.00012, "proxy": False}, index=pd.bdate_range("1980-01-01", periods=n))
mm = signals.monthly_frame(d)
tri, rf = mm["tri"], mm["rf"]
XX = pd.DataFrame({"mom6": tri / tri.shift(6) - 1 - signals._dep12(rf, 6),
                   "mom12": tri / tri.shift(12) - 1 - signals._dep12(rf, 12),
                   "breadth_ma": 0.6, "credit": 1.0}, index=mm.index)   # 산업 확산·신용은 중립으로 고정
sf = signals.safe_first_detail(mm, XX, cg_tax=0.22, cost_bp=5.0)
ok = sf["비중"].notna()
print("단계별 개월 수:", sf.loc[ok, "상태"].value_counts().to_dict())
print(f"목표 단계 평균 {sf.loc[ok, '목표 단계'].mean():.3f} · 실제 비중 평균 {sf.loc[ok, '비중'].mean():.3f} "
      f"· 실제<목표인 달 {(sf.loc[ok, '비중'] < sf.loc[ok, '목표 단계']).mean():.1%}")
print("조건 통과 비율:", {c: f"{sf.loc[ok, c].mean():.1%}" for c in ["보상", "확률", "추세 6·12", "거부권"]})
print(sf.loc[ok, ["기대 초과(세후)", "P(12개월>예금)", "목표 단계", "비중", "확인 횟수", "상태"]].tail(6).round(3).to_string())

print("\n== 5. sma10 변경 문턱: '다음 월말 10개월 평균 위' ⇔ '최근 9개 평균 위' ==")
t9 = tri.iloc[-9:]
thr = t9.mean()
for nxt in (thr * 0.999, thr * 1.001):
    w10 = pd.concat([t9, pd.Series([nxt])]).mean()
    print(f"다음 값 {nxt / thr - 1:+.1%} (문턱 대비) → 10개월 평균 위? {nxt > w10}")
