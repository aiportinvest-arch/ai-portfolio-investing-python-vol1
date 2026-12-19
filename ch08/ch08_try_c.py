import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
# ch08_try_c.py - 8장 실험 3: 원본 shadow.official(집계 규칙)·fill_close·confidence_sequence·ab_table,
# mt.strategy_digest 계산법, service.REPRO_ATOL 을 그대로 실행한다. 저장소에는 쓰지 않는다(파일 읽기만).
import ast, hashlib, json, sys, types
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

APP = Path(_R + r"/ai_portfolio_construction_kr")
SRC = APP / "pckr"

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
S = {"__name__": "pckr_src", "np": np, "pd": pd, "json": json, "datetime": datetime, "ZoneInfo": ZoneInfo}
load("models/shadow.py", {"KST", "CLOSE_KST", "fill_close", "official", "confidence_sequence", "ab_table"}, S)
load("research/mt.py", {"STRATEGY_MODULES", "EXT_MODULES"}, S)

# ---- 1) 집계 규칙: 화면의 봉인 목록 4건(그림자 추적 탭)을 그대로 넣어 본다. 봉인 시각은 KST -> UTC
reg = {"spec": {"method": "admit", "variant": "te4_a3", "strategy_digest": "f92ddf5d3e1fd8e7"},
       "registered": "2026-09-15T21:57:00+00:00"}                     # 화면: 09-16 06:57 KST
def kst(s):
    return pd.Timestamp(s, tz="Asia/Seoul").tz_convert("UTC").isoformat()
prior_spec = json.dumps({"method": "prior", "variant": "te4_a3"})
adm = json.dumps({"method": "admit", "variant": "te4_a3"})
rows = [("D-20260831-294e", "2026-08-31", kst("2026-09-14 17:48"), prior_spec, "f92ddf5d3e1fd8e7"),
        ("D-20260831-defa", "2026-08-31", kst("2026-09-15 04:04"), prior_spec, "f92ddf5d3e1fd8e7"),
        ("D-20260831-3bae", "2026-08-31", kst("2026-09-15 05:03"), prior_spec, "f92ddf5d3e1fd8e7"),
        ("D-20261030-cb4b", "2026-10-30", kst("2026-11-11 12:49"), adm, "f92ddf5d3e1fd8e7")]
# 가상의 경우: 작업자가 켜져 있어 월초에 제때 봉인했다면 (같은 달 재실행 1건 포함)
what_if = rows + [("X-20260930-0001", "2026-09-30", kst("2026-10-01 00:10"), adm, "f92ddf5d3e1fd8e7"),
                  ("X-20260930-0002", "2026-09-30", kst("2026-10-01 09:00"), adm, "f92ddf5d3e1fd8e7"),
                  ("X-20261130-0001", "2026-11-30", kst("2026-12-01 00:10"), adm, "46f05204b567d2df")]
sess = pd.DatetimeIndex([d for d in pd.bdate_range("2026-08-03", "2026-12-30")
                         if str(d.date()) not in {"2026-08-17", "2026-09-24", "2026-09-25", "2026-10-05", "2026-10-09", "2026-12-25"}])
cols = ["decision_id", "decision_date", "created", "spec_json", "strategy_digest"]
for title, data in (("화면의 봉인 4건", rows), ("가상: 제때 봉인 3건 추가", what_if)):
    S["decisions"] = lambda data=data: pd.DataFrame(data, columns=cols)
    off = S["official"](reg, sess)
    print(f"== 1) shadow.official - {title}: 집계 {int(off['counted'].sum())}개월 ==")
    for r in off.itertuples():
        fc = S["fill_close"](r.decision_date, sess).tz_convert("Asia/Seoul")
        print(f"  {r.decision_id}  결정일 {r.decision_date}  체결 마감 {fc:%m-%d %H:%M} KST  제때 {'예' if r.on_time else '아니오':<3}"
              f"  {'집계' if r.counted else '—':<3} {r.why}")

# ---- 2) 신뢰수열 반경: 월 차이 표준편차 1%p 를 가정한 고정 rho 와 원본 plug-in 의 비교
print("\n== 2) 원본 confidence_sequence: 진짜 차이 0, 월 표준편차 1%p ==")
rng = np.random.default_rng(7)
for n in (3, 6, 12, 36, 60):
    rad = []
    for _ in range(300):
        cs = S["confidence_sequence"](pd.Series(rng.normal(0, 0.01, n)))
        rad.append(float((cs["hi"] - cs["lo"]).iloc[-1] / 2))
    print(f"  {n:>2}개월: 반경 중앙값 ±{np.median(rad)*100:.2f}%p   (같은 표본 고정 95% 구간 ±{1.96*0.01/np.sqrt(n)*100:.2f}%p)")

print("\n== 3) 매달 들여다볼 때 거짓 '입증' 비율 (진짜 차이 0, 60개월, 400회) ==")
cs_hit, fx_hit = 0, 0
for _ in range(400):
    x = pd.Series(rng.normal(0, 0.01, 60))
    cs = S["confidence_sequence"](x)
    cs_hit += bool(((cs["lo"] > 0) | (cs["hi"] < 0)).iloc[2:].any())
    m, s = x.expanding().mean(), x.expanding().std()
    t = (m / (s / np.sqrt(np.arange(1, 61)))).iloc[2:]
    fx_hit += bool((t.abs() > 1.96).any())
print(f"  신뢰수열: {cs_hit/4:.1f}%   매달 고정 t 검정(|t|>1.96): {fx_hit/4:.1f}%")

print("\n== 4) 원본 ab_table: 3개월 일별 차이 -> 판정 ==")
days = pd.bdate_range("2026-08-03", "2026-10-30")
R = pd.DataFrame({"full": rng.normal(0.0004, 0.012, len(days))}, index=days)
R["benchmark"] = R["full"] - rng.normal(0.0001, 0.002, len(days))
R["te2_a1"] = R["full"] - rng.normal(0.0, 0.001, len(days))
print(S["ab_table"](R).round(4).to_string(index=False))

# ---- 5) 전략 다이제스트: 원본과 같은 방식으로 현재 파일을 해시 (읽기만)
def digest(replace=None):
    h = hashlib.sha256()
    for rel in S["STRATEGY_MODULES"]:
        p = APP / rel
        if replace and rel == replace[0]:
            p = APP / replace[1]
        h.update(rel.encode()); h.update(p.read_bytes() if p.exists() else b"")
    return h.hexdigest()[:16]
print("\n== 5) mt.strategy_digest('base') 재현 ==")
print(f"  대상 모듈 {len(S['STRATEGY_MODULES'])}개, 현재 파일 -> {digest()}")
bak = "pckr/data/krx.py.bak_krxapi_1215"
if (APP / bak).exists():
    print(f"  krx.py 만 수정 전 사본({Path(bak).name})으로 바꾸면 -> {digest(('pckr/data/krx.py', bak))}")

# ---- 6) 재실행 허용오차: REPRO_ATOL
load("service.py", {"REPRO_ATOL"}, S)
print(f"\n== 6) service.REPRO_ATOL = {S['REPRO_ATOL']:.0e} ==")
for gap in (2.3e-6, 2.2e-5, 4.9e-5, 1e-3):
    print(f"  일별 최대 차이 {gap:.1e} -> {'같은 시도 (N 그대로)' if gap <= S['REPRO_ATOL'] else '새 시도 (N + 1)'}")
