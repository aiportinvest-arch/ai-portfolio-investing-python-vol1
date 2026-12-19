"""4장 실험 1 — 명세 해시·코드 해시·전진 기록·해시 사슬 (원본은 읽기만, 쓰기는 임시 폴더에만).

실행: python -B ch04_try.py   (-B: 원본 폴더에 __pycache__ 를 만들지 않는다)
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import hashlib, json, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(_R + r"")
sys.path.insert(0, str(ROOT / "risk_on_off"))
from rso import config  # 원본 명세 (읽기 전용으로만 쓴다)

print("== 1. 원본 spec_hash()·code_hash() 를 지금 다시 계산")
sh, ch = config.spec_hash(), config.code_hash()
print("spec_hash =", sh, "| code_hash =", ch)
print("SPEC_HISTORY 에 있는가:", any(v.startswith(sh) for v in config.SPEC_HISTORY.values()),
      "| 기록된 판:", ", ".join(config.SPEC_HISTORY))

print("\n== 2. 명세 숫자 하나만 바꿔 보기 (메모리 안에서만, 곧바로 되돌림)")
old = config.GAMMA
for g in (old, 4, old):
    config.GAMMA = g
    print(f"GAMMA={g} -> {config.spec_hash()}")
config.GAMMA = old

print("\n== 3. 직렬화 규칙: sort_keys·공백·순서")
def h(obj, **kw):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, **kw).encode()).hexdigest()[:16]
a = {"gamma": 3, "cost": 5.0, "rule": "월말 총수익지수 > 10개월 평균"}
b = {"rule": "월말 총수익지수 > 10개월 평균", "cost": 5.0, "gamma": 3}       # 같은 내용, 키 순서만 다름
c = {**a, "rule": "월말 총수익지수 > 10개월 평균 "}                          # 끝에 공백 하나
print("키 순서만 다름 (sort_keys=True) :", h(a, sort_keys=True), h(b, sort_keys=True))
print("키 순서만 다름 (sort_keys 없음) :", h(a), h(b))
print("공백 하나 추가 (sort_keys=True) :", h(c, sort_keys=True))
print("cost 5.0 -> 5 (정수)            :", h({**a, "cost": 5}, sort_keys=True))

print("\n== 4. code_hash: 파일을 읽는 순서")
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    (d / "a.py").write_text("x = 1\n"); (d / "b.py").write_text("y = 2\n")
    def code_hash(files):
        m = hashlib.sha256()
        for p in files:
            m.update(p.read_bytes())
        return m.hexdigest()[:16]
    fs = list(d.glob("*.py"))
    print("정렬해서 읽음   :", code_hash(sorted(fs)))
    print("거꾸로 읽음     :", code_hash(sorted(fs, reverse=True)))
    (d / "b.py").write_text("y = 2  # 주석\n")
    print("주석 한 줄 추가 :", code_hash(sorted(d.glob("*.py"))))

print("\n== 5. record_forward 와 같은 규칙의 장부 (임시 파일)")
def record(path, asof, view, asset, spec, w):
    seen = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                j = json.loads(line); seen.add((j["asof"], j["view"], j["asset"], j["spec_hash"]))
    key = (asof, view, asset, spec)
    if key in seen:
        return 0
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"asof": asof, "view": view, "asset": asset, "spec_hash": spec, "w": w}) + "\n")
    return 1
with tempfile.TemporaryDirectory() as td:
    F = Path(td) / "forward.jsonl"
    steps = [("11-30 첫 계산", "2026-11-30", "spec_A", 0.85), ("같은 날 재계산", "2026-11-30", "spec_A", 0.60),
             ("명세 바꾼 뒤 같은 달", "2026-11-30", "spec_B", 0.70), ("다음 달", "2026-12-31", "spec_B", 0.40)]
    for label, asof, spec, w in steps:
        print(f"{label:14s} -> 덧붙인 줄 {record(F, asof, 'KRW', 'SPY', spec, w)}")
    for line in F.read_text(encoding="utf-8").splitlines():
        print("   ", line)
    # 열쇠에서 명세 해시를 빼면?
    G = Path(td) / "forward_nospec.jsonl"
    n = [record(G, asof, "KRW", "SPY", "-", w) for _, asof, spec, w in steps]
    print("열쇠에 명세 해시가 없을 때 덧붙인 줄:", n, "-> 명세를 바꾼 뒤의 첫 판단(0.70)이 빠진다")

print("\n== 6. 해시 사슬: 앞 사건 하나를 고치면")
def ev_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
GEN = "0" * 64
chain, parent = [], GEN
for t, p in (("preregister", {"spec": "a648405d", "trials_so_far": 104}), ("open_holdout", {"spec": "a648405d"}),
             ("result", {"ir": 0.30})):
    body = {"type": t, "payload": p, "parent": parent}
    e = ev_hash(body); chain.append({**body, "hash": e}); parent = e
anchor = chain[-1]["hash"]                                   # 밖에 적어 둔 마지막 해시
def verify(ch):
    parent = GEN
    for i, r in enumerate(ch):
        body = {k: r[k] for k in ("type", "payload", "parent")}
        if r["parent"] != parent or ev_hash(body) != r["hash"]:
            return f"끊김 @ 사건 {i}"
        parent = r["hash"]
    return "이어짐"
print("원래 사슬           :", verify(chain), "| 앵커 일치:", chain[-1]["hash"] == anchor)
bad = [dict(r) for r in chain]; bad[0]["payload"] = {"spec": "a648405d", "trials_so_far": 12}
print("등록의 시도 수를 104 -> 12 로 고침 :", verify(bad))
parent = GEN
for r in bad:                                                # 사슬 전체를 다시 계산해 숨기려 하면
    r["parent"] = parent; r["hash"] = ev_hash({k: r[k] for k in ("type", "payload", "parent")}); parent = r["hash"]
print("사슬 전체를 다시 계산함        :", verify(bad), "| 앵커 일치:", bad[-1]["hash"] == anchor)
