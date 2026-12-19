"""7장 실험 C: 게이트 문턱, 신뢰수열, 봉인 마감 (합성 자료 + 원본 함수).

원본을 읽기 전용으로 불러 쓴다: pcw2.models.shadow.confidence_sequence, pcw2.data.calendar.fill_close.
_gates 는 DB 와 등록부를 읽으므로 불러 쓰지 않고, 문턱만 service.py 663-715행 그대로 옮겼다.
저장소에는 아무것도 쓰지 않는다.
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
from pcw2.models.shadow import confidence_sequence
from pcw2.data.calendar import fill_close

# ---------------------------------------------------------------- 5. 게이트 문턱 (service._gates 에서 옮김)
def gates(status="optimal", audit_ok=True, ir=0.5, t=2.1, dsr=0.95, pbo=0.05, rc=0.07, post_hoc=False,
          hold_ir=None, registered=True, months=6, stale="PASS"):
    rows = [("데이터 신선도", stale),
            ("제약 준수", "PASS" if status == "optimal" else ("WARN" if status == "optimal_inaccurate" and audit_ok else "FAIL")),
            ("제약 준수", "PASS" if audit_ok else "FAIL"),
            ("통계적 유효성", "PASS" if ir > 0.3 else ("WARN" if ir > 0 else "FAIL")),
            ("통계적 유효성", "PASS" if t >= 2 else ("WARN" if t >= 1 else "FAIL")),
            ("통계적 유효성", "PASS" if dsr >= 0.9 else ("WARN" if dsr >= 0.5 else "FAIL")),
            ("통계적 유효성", "PASS" if pbo <= 0.5 else "WARN"),
            ("통계적 유효성", "PASS" if rc <= 0.1 else "WARN")]
    if post_hoc:
        rows.append(("통계적 유효성", "WARN"))
    rows.append(("홀드아웃", "WARN" if hold_ir is None else ("PASS" if hold_ir > 0 else "FAIL")))
    rows.append(("전진 검증", "PASS" if (registered and months >= 6) else "WARN"))
    df = pd.DataFrame(rows, columns=["등급", "판정"])
    g = df.groupby("등급", sort=False)["판정"].apply(lambda s: "FAIL" if (s == "FAIL").any() else ("WARN" if (s == "WARN").any() else "PASS")).to_dict()
    overall = "차단" if "FAIL" in g.values() else ("조건부" if "WARN" in g.values() else "승인 가능")
    return g, overall

print("== 5. 게이트: 한 행이 종합을 끌어내린다")
cases = {
    "A 지금 화면 (prior_cz: IR -0.08, t -0.27, DSR 0.00, 미개봉, 0개월, 신선도 WARN)":
        dict(ir=-0.08, t=-0.27, dsr=0.00, pbo=0.05, rc=0.070, months=0, stale="WARN"),
    "B 09-16 등록 dq 의 연구 값 (IR 0.38, t 1.25, DSR 0.04, 사후 구성, 홀드아웃 -0.06)":
        dict(ir=0.38, t=1.25, dsr=0.04, post_hoc=True, hold_ir=-0.06, months=0),
    "C B 에서 DSR 0.6, 홀드아웃 미개봉":
        dict(ir=0.38, t=1.25, dsr=0.60, post_hoc=True, hold_ir=None, months=0),
    "D 모두 통과 (IR 0.5, t 2.1, DSR 0.95, 홀드아웃 +0.2, 전진 6개월, 사전 구성)":
        dict(ir=0.5, t=2.1, dsr=0.95, hold_ir=0.2, months=6),
    "E D 에서 해 상태 optimal_inaccurate (감사 통과)":
        dict(status="optimal_inaccurate", ir=0.5, t=2.1, dsr=0.95, hold_ir=0.2, months=6),
    "F D 에서 dq 처럼 사후 구성":
        dict(ir=0.5, t=2.1, dsr=0.95, hold_ir=0.2, months=6, post_hoc=True),
}
for lab, kw in cases.items():
    g, o = gates(**kw)
    print(f"  {lab}\n     " + " · ".join(f"{k} {v}" for k, v in g.items()) + f"  -> {o}")

# ---------------------------------------------------------------- 6. 신뢰수열 (원본 confidence_sequence)
print("\n== 6. full - 변형 월 차이(표준편차 2%)에 원본 신뢰수열을 매달 씌울 때 (200회, 최대 240개월)")
rng = np.random.default_rng(3)
def first_cross(x):
    cs = confidence_sequence(pd.Series(x))
    hit = np.flatnonzero(cs["lo"].to_numpy() > 0)
    return hit[0] + 1 if len(hit) else None
def first_naive(x):                                # 비교: 매달 보통 t > 1.96 으로 들여다보기
    s = pd.Series(x); n = np.arange(1, len(s) + 1)
    t = s.expanding().mean() / (s.expanding().std() / np.sqrt(n))
    hit = np.flatnonzero((t.to_numpy() > 1.96) & (n >= 3))
    return hit[0] + 1 if len(hit) else None
print("  참 차이(월)  CS 우위 입증 비율  걸린 달 중앙값   | 보통 t 매달 확인: '유의' 비율")
for mu in (0.0, 0.002, 0.005, 0.010):
    cs_hits, nv_hits = [], []
    for _ in range(200):
        x = rng.normal(mu, 0.02, 240)
        cs_hits.append(first_cross(x)); nv_hits.append(first_naive(x))
    got = [h for h in cs_hits if h is not None]
    med = f"{int(np.median(got))}개월" if len(got) >= 100 else "절반 이상 못 넘음"
    print(f"  {mu:6.1%}      {len(got) / 200:6.0%}          {med:>12s}   | {np.mean([h is not None for h in nv_hits]):6.0%}")
# 화면처럼 3개월뿐일 때의 폭
x3 = pd.Series([0.012, -0.004, 0.015])
cs3 = confidence_sequence(x3).iloc[-1]
print(f"  3개월 기록 {list(x3)} -> 평균 {cs3['mean']:+.2%}, 구간 {cs3['lo']:+.2%} ~ {cs3['hi']:+.2%}")

# ---------------------------------------------------------------- 8. 봉인 마감 (원본 calendar.fill_close)
print("\n== 8. 봉인 마감: 결정일 다음 거래일 16:00 ET (원본 fill_close, 가격 파일만 읽음)")
for dd, sealed in (("2026-09-11", "2026-09-14T05:09:01+00:00"), ("2026-10-30", "2026-11-11T04:46:14+00:00")):
    fc = fill_close(dd)
    s = pd.Timestamp(sealed)
    print(f"  결정일 {dd}: 마감 {fc} | 봉인 {s} -> {'제때' if s < fc else '체결 후 봉인 (늦음)'}")
