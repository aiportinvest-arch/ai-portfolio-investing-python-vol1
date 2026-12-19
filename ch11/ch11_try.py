"""11장 실험 — 원자적 쓰기, 전진 원장 중복 방지, 봉인 마감·해시 사슬, 기록 배지 (모두 임시 폴더·합성 값).

8660 rso/pipeline.record_forward 와 risk_on_off/ui/mktcal 을 읽기 전용으로 불러 쓴다.
record_forward 의 원장 경로(FORWARD)는 실행 중에만 임시 파일로 바꿔 둔다. 저장소에는 아무것도 쓰지 않는다.
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import sys, os, json, hashlib, tempfile, datetime as dt
sys.dont_write_bytecode = True
ROOT = _R + r"/risk_on_off"
sys.path[:0] = [ROOT, ROOT + "/ui"]
os.environ.setdefault("PYTEST_CURRENT_TEST", "ch11_try (no records)")
from pathlib import Path
import pandas as pd
from rso import pipeline
import mktcal

tmp = Path(tempfile.mkdtemp(prefix="ch11_"))

# ---- 1) 쓰다가 멈추면: 바로 쓰기 vs 임시 파일 + fsync + os.replace (pipeline.run 의 순서)
def write_direct(p, text, crash):
    with open(p, "w", encoding="utf-8") as f:
        f.write(text[: len(text) // 2] if crash else text)
        if crash:
            raise KeyboardInterrupt("전원 끊김 흉내")


def write_atomic(p, text, crash):
    t = p.with_suffix(".tmp")
    with open(t, "w", encoding="utf-8") as f:
        f.write(text[: len(text) // 2] if crash else text)
        if crash:
            raise KeyboardInterrupt("전원 끊김 흉내")
        f.flush(); os.fsync(f.fileno())
    os.replace(t, p)


print("[1] 9월 결과를 쓰다가 멈춤 → 남은 파일을 다시 읽으면")
for name, fn in (("바로 쓰기", write_direct), ("원자적 쓰기", write_atomic)):
    p = tmp / f"results_{name}.json"
    fn(p, json.dumps({"asof": "2026-08-31", "w": 0.62}), crash=False)
    try:
        fn(p, json.dumps({"asof": "2026-09-30", "w": 0.55}), crash=True)
    except KeyboardInterrupt:
        pass
    try:
        print(f"  {name:6s}: {json.loads(p.read_text(encoding='utf-8'))}")
    except json.JSONDecodeError as e:
        print(f"  {name:6s}: 읽기 실패 ({e.msg}) · 내용 {p.read_text(encoding='utf-8')!r}")

# ---- 2) 원본 record_forward: 같은 (월, 관점, 자산, 명세 해시)는 한 번만 붙는다
pipeline.FORWARD = tmp / "forward.jsonl"


def fake_res(asof, spec, w):
    today = {"asof": pd.Timestamp(asof), "price": 100.0, "safe_rate": 0.04, "weights": {"주식": w, "예금": 1 - w},
             "probs": {21: {"p": 0.6, "base": 0.55}}}
    return {"spec_hash": spec, "code_hash": "c0de", "created": f"{asof}T21:00:00Z",
            "views": {"KRW": {"assets": {"SPY": {"today": today, "verdicts": {"가치": "보유"}}}}}}


print("\n[2] record_forward 를 여러 번 불렀을 때 원장에 붙은 줄 수")
for label, res in [("8월 첫 실행", fake_res("2026-08-31", "aaa", .62)), ("8월 재실행(값 바뀜)", fake_res("2026-08-31", "aaa", .40)),
                   ("9월 첫 실행", fake_res("2026-09-30", "aaa", .55)), ("9월, 명세 바꾼 뒤", fake_res("2026-09-30", "bbb", .50))]:
    print(f"  {label:14s} → +{pipeline.record_forward(res)}줄")
for line in pipeline.FORWARD.read_text(encoding="utf-8").splitlines():
    j = json.loads(line); print(f"    {j['asof']} spec={j['spec_hash']} 주식 {j['weights']['주식']}")

# ---- 3) 8501 forward.seal 의 마감 규칙과 해시 사슬 (같은 식을 임시 목록에 적용)
def seal(chain, decision, fill_day, now_utc, weights):
    if any(s["decision_date"] == decision for s in chain):
        return None                                                     # 첫 봉인만 유효
    close = pd.Timestamp(fill_day).tz_localize("America/New_York") + pd.Timedelta(hours=16)
    body = {"decision_date": decision, "weights": weights, "sealed_at": now_utc, "fill_day": fill_day,
            "on_time": pd.Timestamp(now_utc) < close.tz_convert("UTC"), "prev": chain[-1]["hash"] if chain else "genesis"}
    body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    chain.append(body); return body


def verify(chain):
    prev = "genesis"
    for s in chain:
        body = {k: v for k, v in s.items() if k != "hash"}
        if s["prev"] != prev or hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16] != s["hash"]:
            return f"깨짐: {s['decision_date']}"
        prev = s["hash"]
    return "정상"


chain = []
print("\n[3] 봉인 (체결일 뉴욕 16:00 전이면 on_time)")
for dec, fill, now, w in [("2026-09-30", "2026-10-01", "2026-09-30T14:00:07Z", {"EWY": .1}),
                          ("2026-09-30", "2026-10-01", "2026-10-01T15:00:00Z", {"SPY": 1.0}),
                          ("2026-10-30", "2026-11-02", "2026-11-02T22:30:00Z", {"SMH": .1}),
                          ("2026-11-30", "2026-12-01", "2026-12-01T00:00:05Z", {"XBI": .1})]:
    s = seal(chain, dec, fill, now, w)
    print(f"  {dec} 봉인 시도 {now} → " + ("무시(이미 봉인됨)" if s is None else f"on_time={s['on_time']} hash={s['hash']}"))
print(f"  사슬 검사: {verify(chain)}")
chain[0]["weights"] = {"SPY": 1.0}
print(f"  9월 비중을 나중에 고친 뒤: {verify(chain)}")
counted = [s["decision_date"] for s in chain if s["on_time"]]
print(f"  성과에 세는 봉인(on_time만): {counted}")

# ---- 4) 원본 mktcal.badge_html: 마지막 기록이 며칠 뒤처졌나
print("\n[4] 기록 배지 (지금 시각을 바꿔 가며)")
utc = dt.timezone.utc
for last, now in [("2026-12-16", dt.datetime(2026, 12, 19, 4, 0, tzinfo=utc)),
                  ("2026-12-18", dt.datetime(2026, 12, 19, 4, 0, tzinfo=utc)),
                  ("2026-12-18", dt.datetime(2026, 12, 18, 22, 0, tzinfo=utc)),
                  ("2026-12-24", dt.datetime(2026, 12, 28, 23, 30, tzinfo=utc))]:
    exp, n = mktcal.behind(last, now)
    print(f"  기록 {last} · 지금 {now:%m-%d %H:%M}Z → 기대 거래일 {exp} · {n}거래일 전 · 주황 {'예' if n >= 1 else '아니오'}")
print(f"  예: {mktcal.badge_html('2026-12-16', 'ko', dt.datetime(2026, 12, 19, 4, 0, tzinfo=utc))}")
