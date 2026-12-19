"""5장 실험 2 — 증거 단계 판정, 위기 한 해의 달러 헤지, 합성 30년, 동시 기록 (합성 숫자, 실제 성과 아님).

stage_of() 는 portal/alloc/sources.py evidence() 의 판정 부분(8603·8650 경로)을 파일 읽기 없이 옮긴 것이다.
save_plan() 은 portal/alloc/app.py 의 함수를 경로만 임시 폴더로 바꿔 옮긴 것이다.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import json, os, sys, tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(_R + r"/portal/alloc")))
import plan  # 원본 (순수 함수)

PROMOTE_MONTHS, GRADE_MONTHS = 6, 3      # sources.py 와 같은 값


def stage_of(registered, opened, ir, months, bounds, cum, used_before=False):
    if not registered:
        return "대기", 0.0
    if not opened:
        return "대기", 0.0                 # 미개봉, 또는 구간을 이미 다른 명세가 씀(used_before)
    if ir is None or not ir > 0:
        return "불가", 0.0
    cs_ok = bool(bounds) and all(lo > 0 for lo in bounds)
    graded = months >= GRADE_MONTHS and cum is not None and cum > 0
    stage = "승격" if months >= PROMOTE_MONTHS and cs_ok else "관찰"
    mult = 1.0 if stage == "승격" else (2 / 3 if graded else 1 / 3)
    return stage, mult


print("== 1. 증거 단계 판정 (sources.evidence 의 규칙)")
cases = [("등록 없음", dict(registered=False, opened=False, ir=None, months=0, bounds=[], cum=None)),
         ("등록만, 미개봉 (지금 미국주식)", dict(registered=True, opened=False, ir=None, months=0, bounds=[], cum=None)),
         ("개봉, IR -0.06", dict(registered=True, opened=True, ir=-0.06, months=0, bounds=[], cum=None)),
         ("개봉, IR 0.30, 전진 0개월 (지금 한국주식)", dict(registered=True, opened=True, ir=0.30, months=0, bounds=[], cum=None)),
         ("IR 0.30, 3개월, 누적 +0.4%", dict(registered=True, opened=True, ir=0.30, months=3, bounds=[-0.01], cum=0.004)),
         ("IR 0.30, 3개월, 누적 -0.2%", dict(registered=True, opened=True, ir=0.30, months=3, bounds=[-0.01], cum=-0.002)),
         ("IR 0.30, 7개월, 하한 하나가 음수", dict(registered=True, opened=True, ir=0.30, months=7, bounds=[0.001, -0.002], cum=0.02)),
         ("IR 0.30, 7개월, 하한 모두 양수", dict(registered=True, opened=True, ir=0.30, months=7, bounds=[0.001, 0.0004], cum=0.02))]
for name, kw in cases:
    s, m = stage_of(**kw)
    print(f"{name:34s} -> {s} x{m:.3f} -> 기본값 {plan.default_share('위험자산 위주', s, m):.1%}")

print("\n== 2. 위기 한 해 (KOSPI -54%, 원/달러 +58%, 미국 주식 달러 기준 -38%) — 원래 책 비중")
L0 = {"amount": 1e8, "weights": {"SPY": 0.5856, "QQQ": 0.20, "KOSPI": 0.0687, "USDKRW": 0.0}, "cash": {"USD": 0.0144, "KRW": 0.1313}}
r_us_krw = (1 - 0.38) * 1.58 - 1           # 달러 자산을 원화로 환산한 수익
r = {"SPY": r_us_krw, "QQQ": r_us_krw, "KOSPI": -0.54, "USD": 0.58, "KRW": 0.0}
for h in (0.0, 0.25, 0.5):
    P = plan.build(L0, {"8603": 0, "8650": 0.10, "8501": 0}, h, 1350.0)
    tot = (P["core"]["SPY"] * r["SPY"] + P["core"]["QQQ"] * r["QQQ"] + (P["core"]["KOSPI"] + P["sat"]["8650"]) * r["KOSPI"]
           + P["safe"]["USD"] * r["USD"] + P["safe"]["KRW"] * r["KRW"])
    print(f"헤지 {h:4.0%}: 달러 안전 {P['safe']['USD']:.2%} 원화 안전 {P['safe']['KRW']:.2%} -> 원화 기준 한 해 {tot:+.1%}")
print(f"(미국 주식 -38% 는 원화로 {r_us_krw:+.1%})")

print("\n== 3. 합성 30년 월간 x 500경로: KOSPI 50% + 원화 안전 50%, 원화 안전의 h 만큼 달러 (평균 샤프 · 낙폭 중앙값)")
rng = np.random.default_rng(7)
N, T = 500, 360
crisis = rng.random((N, T)) < 0.06                              # 위기 달 6%: KOSPI 급락 + 원/달러 급등
k = np.where(crisis, rng.normal(-0.06, 0.08, (N, T)), rng.normal(0.012, 0.05, (N, T)))
z_fx = rng.normal(0, 1, (N, T))
dep = 0.03 / 12                                                  # 원화 예금 연 3%
for drift in (-0.002, -0.001, 0.0):                              # 평시 원/달러 기울기 (음수 = 원화 강세)
    fx = np.where(crisis, 0.035 + 0.04 * z_fx, drift + 0.022 * z_fx)
    usd = (1 + fx) * (1 + 0.02 / 12) - 1                         # 달러 단기금리 연 2% 를 원화로
    out = []
    for h in (0.0, 0.25, 0.5):
        p = 0.5 * k + 0.5 * ((1 - h) * dep + h * usd)
        ex = p - dep
        sharpe = (ex.mean(1) / ex.std(1, ddof=1) * np.sqrt(12)).mean()
        v = np.cumprod(1 + p, axis=1)
        mdd = np.median((v / np.maximum.accumulate(v, axis=1) - 1).min(1))
        out.append(f"h={h:.0%} 샤프 {sharpe:.2f} 낙폭 {mdd:+.1%}")
    print(f"평시 원/달러 월 {drift:+.1%}: " + " | ".join(out))

print("\n== 4. save_plan 동시 기록 (임시 폴더)")
with tempfile.TemporaryDirectory() as td:
    STORE = Path(td); PLANS = STORE / "plans.jsonl"

    def save_plan(rec):                         # app.py 원본과 같은 몸체
        STORE.mkdir(parents=True, exist_ok=True)
        body = (PLANS.read_text(encoding="utf-8") if PLANS.exists() else "") + json.dumps(rec, ensure_ascii=False) + "\n"
        tmp = PLANS.with_name(f".{PLANS.name}.{os.getpid()}.tmp")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, PLANS)

    save_plan({"approver": "A"})
    # 화면 B 와 C 가 거의 동시에 확인: 둘 다 A 만 있는 파일을 읽은 뒤 차례로 쓴다
    seen_b = PLANS.read_text(encoding="utf-8"); seen_c = PLANS.read_text(encoding="utf-8")
    for seen, who in ((seen_b, "B"), (seen_c, "C")):
        tmp = PLANS.with_name(f".{PLANS.name}.{who}.tmp")
        tmp.write_text(seen + json.dumps({"approver": who}) + "\n", encoding="utf-8")
        os.replace(tmp, PLANS)
    print("읽고-더하고-바꿔치기:", [json.loads(l)["approver"] for l in PLANS.read_text().splitlines()])

    Q = STORE / "plans_append.jsonl"
    for who in ("A", "B", "C"):
        with open(Q, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"approver": who}) + "\n")
    with open(Q, "a", encoding="utf-8") as fh:       # 쓰는 도중 멈춘 경우를 흉내: 줄 끝 없이 반만
        fh.write('{"approver": "D", "rows": [')
    lines = Q.read_text().splitlines()
    ok = []
    for l in lines:
        try:
            ok.append(json.loads(l)["approver"])
        except json.JSONDecodeError:
            ok.append("(깨진 줄)")
    print("덧붙이기 모드      :", ok)
