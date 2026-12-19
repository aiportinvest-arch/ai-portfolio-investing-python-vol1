"""5장 실험 1 — 원본 portal/alloc/plan.py 를 그대로 불러 화면 숫자를 다시 만든다 (순수 함수, 파일 쓰기 없음).

실행: python -B ch05_try.py
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(_R + r"/portal/alloc")))
import plan  # 원본

# 2026-12-16 기록 (8660 allocation_log.jsonl 마지막 줄의 weights·cash 값을 옮겨 적음 — 화면 표는 소수 둘째 자리 %)
L1 = {"amount": 100_000_000.0, "weights": {"SPY": 0.108228, "QQQ": 0.050914, "KOSPI": 0.033186, "USDKRW": 0.0},
      "cash": {"USD": 0.640859, "KRW": 0.166814}}
FX = 1350.0

print("== 1. 오늘 화면 재현: 한국주식 관찰(30% x 1/3 = 10%), 나머지 0")
sh = {"8603": 0.0, "8650": plan.default_share("위험자산 위주", "관찰"), "8501": 0.0}
P = plan.build(L1, sh, 0.0, FX)
print({k: round(v, 4) for k, v in P["core"].items()}, "| sat", {k: round(v, 5) for k, v in P["sat"].items()})
print(f"핵심 {sum(P['core'].values()):.2%} 위성 {sum(P['sat'].values()):.3%} 달러 {P['safe']['USD']:.2%} 원화 {P['safe']['KRW']:.2%}"
      f" | 주식 {P['equity']:.2%} | 주식 안 위성 {P['sat_of_equity']:.2%} | 합계 {P['total']:.4f}")
for r in P["rows"][:4]:
    print("   ", r["분류"], r["종목"], f"{r['비중']:.2%}", f"{r['금액(원)']:,}원", f"${r['금액($)']:,}")

print("\n== 2. 기본값 = 원칙 상한 x 증거 단계 배수 (default_share)")
print("단계        위험자산 위주   안전자산 위주")
for stage, mult in (("대기", None), ("불가", None), ("관찰", None), ("관찰 2/3", 2 / 3), ("승격", None), ("(모르는 이름)", None)):
    s = "관찰" if stage == "관찰 2/3" else stage
    a, b = plan.default_share("위험자산 위주", s, mult), plan.default_share("안전자산 위주", s, mult)
    print(f"{stage:12s} {a:8.2%}        {b:8.2%}")
print("원칙 이름이 틀리면:", f"{plan.default_share('위험 위주(오타)', '승격'):.0%}", "(PRINCIPLE_CAP.get(…, 0.10))")

print("\n== 3. 위성 슬라이더를 같이 올리면 — 주식 안 위성 비중과 상한 검사 (오늘 비중 기준)")
print("슬라이더(세 앱 같게)  위성 합계  주식 안 위성  주식 합계   30% 상한   10% 상한")
for s in (0.0, 0.05, 0.10, 0.20, 0.30):
    Q = plan.build(L1, {"8603": s, "8650": s, "8501": s}, 0.0, FX)
    ok = lambda cap: "통과" if Q["sat_of_equity"] <= cap + 1e-9 else "기록 불가"
    print(f"{s:6.0%}              {sum(Q['sat'].values()):7.2%}   {Q['sat_of_equity']:8.2%}   {Q['equity']:8.2%}   {ok(0.30):6s}   {ok(0.10)}")
print("※ 화면 슬라이더의 끝은 앱마다 원칙 상한(30%)이지만, 세 개를 모두 끝까지 올리면 합계가 상한을 넘는다.")
Q = plan.build(L1, {"8603": 0.30, "8650": 0.30, "8501": 0.30}, 0.0, FX)
print("   세 앱 모두 30%:", {k: f"{v:.3%}" for k, v in Q["sat"].items()}, "| 핵심", {k: f"{v:.3%}" for k, v in Q["core"].items()})

print("\n== 4. 원래 책(2026-09-17) 숫자로 같은 계산")
L0 = {"amount": 1e8, "weights": {"SPY": 0.5856, "QQQ": 0.20, "KOSPI": 0.0687, "USDKRW": 0.0}, "cash": {"USD": 0.0144, "KRW": 0.1313}}
P0 = plan.build(L0, {"8603": 0, "8650": 0.10, "8501": 0}, 0.0, FX)
print(f"핵심 {sum(P0['core'].values()):.2%}  위성 {sum(P0['sat'].values()):.2%}  주식 {P0['equity']:.2%}  주식 안 위성 {P0['sat_of_equity']:.2%}")

print("\n== 5. 달러 헤지 슬라이더 (원화 안전자산 중 달러 비율)")
for h in (0.0, 0.1, 0.25, 0.5):
    Q = plan.build(L1, sh, h, FX)
    print(f"헤지 {h:4.0%}: 달러 안전 {Q['safe']['USD']:.2%}  원화 안전 {Q['safe']['KRW']:.2%}  주식 {Q['equity']:.2%}")

print("\n== 6. 입력 지문 (fingerprint)과 이전 기록안 대비 차이 (diff)")
inp = {"shares": sh, "hedge": 0.0, "amount": 1e8, "fx": FX}
print("같은 입력 두 번 :", plan.fingerprint(inp), plan.fingerprint(dict(reversed(list(inp.items())))))
print("헤지 0 -> 5%    :", plan.fingerprint({**inp, "hedge": 0.05}))
D0 = plan.diff(P["rows"], None)
print("첫 기록: 행", len(D0), "개 모두", {d["주문"] for d in D0})
P2 = plan.build(L1, {**sh, "8650": 0.05}, 0.10, FX)
for d in plan.diff(P2["rows"], P["rows"]):
    if d["구분"] != "한국주식 포트폴리오":
        print("   ", d["구분"], d["종목"], f"{d['이전 비중']:.2%} -> {d['새 비중']:.2%}", f"{d['변화(원)']:+,}원", d["주문"])
