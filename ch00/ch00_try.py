"""0장 실험: 포털(portal/portal.py)의 장치 네 가지를 원본 함수 그대로 떼어 와 시험한다.

portal.py 를 import 하면 피드백·안내원·뉴스레터 모듈까지 함께 불려 오므로, 여기서는 ast 로
alive · _ask_takes_host · Handler._book_lang 세 함수의 소스만 읽어 새 이름공간에서 실행한다(저장소에는 아무것도 쓰지 않는다).
"""
import os
_R = os.environ.get("AIPORT_ROOT", ".")   # 앱 원본 소스가 있는 폴더 (README 참조)
if not any(os.path.isdir(os.path.join(_R, d)) for d in ("risk_on_off", "portal", "ml4t_portfolio_app", "ai_portfolio_construction2", "ai_portfolio_construction_kr")):
    raise SystemExit("앱 원본 소스 폴더를 환경 변수 AIPORT_ROOT 로 알려 주세요. 소스가 없으면 같은 폴더의 out/ 에서 실행 결과를 읽으세요.")
import ast, inspect, json, os, socket, sys, tempfile, threading, time, types, importlib
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

SRC = Path(_R + r"/portal/portal.py")
tree = ast.parse(SRC.read_text(encoding="utf-8"))
want = {"alive", "_ask_takes_host"}
ns = {"socket": socket, "os": os, "Path": Path, "_ASK_SIG": {}}
code = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in want:
        code.append(ast.get_source_segment(SRC.read_text(encoding="utf-8"), node))
    if isinstance(node, ast.ClassDef) and node.name == "Handler":
        for m in node.body:
            if isinstance(m, ast.FunctionDef) and m.name == "_book_lang":
                seg = ast.get_source_segment(SRC.read_text(encoding="utf-8"), m)
                code.append("\n".join(l[4:] if l.startswith("    ") else l for l in seg.splitlines()))
exec("from __future__ import annotations\n" + "\n\n".join(code), ns)
alive, ask_takes_host, book_lang = ns["alive"], ns["_ask_takes_host"], ns["_book_lang"]
print("원본에서 읽은 함수:", ", ".join(k for k in ("alive", "_ask_takes_host", "_book_lang") if k in ns))

# 1) alive(): 띄운 포트와 띄우지 않은 포트 -----------------------------------------
class Q(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
srv = ThreadingHTTPServer(("127.0.0.1", 0), Q)
up = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
s = socket.socket(); s.bind(("127.0.0.1", 0)); down = s.getsockname()[1]; s.close()
print("\n[1] alive(port) — 소켓 연결만 본다")
for label, port in (("띄운 포트", up), ("닫힌 포트", down)):
    t0 = time.perf_counter(); ok = alive(port); ms = (time.perf_counter() - t0) * 1000
    print(f"  {label:6s} {port:5d} → {'up' if ok else 'down'}  {ms:6.1f} ms")
t0 = time.perf_counter(); ok = alive(9, host="10.255.255.1", timeout=0.5); ms = (time.perf_counter() - t0) * 1000
print(f"  응답 없는 주소(timeout=0.5) → {'up' if ok else 'down'}  {ms:6.1f} ms")
srv.shutdown()

# 2) /status 가 돌려주는 모양과 화면의 '연속 3회' 판정 ---------------------------------
APPS = [{"port": 8810}, {"port": 8660}, {"port": 8870, "static": True}]
fake = {8810: True, 8660: False}
body = {str(a["port"]): (True if a.get("static") else fake[a["port"]]) for a in APPS}
print("\n[2] /status 본문 예:", json.dumps(body))
raw_seq = [True, False, False, True, False, False, False, False]   # 15초마다 받은 8660 의 원값
fails, status, shown = 0, None, []
for raw in raw_seq:                       # index.html refresh() 의 판정을 그대로 옮김
    fails = 0 if raw else fails + 1
    live = raw or (fails < 3 and status is not False)
    status = live
    shown.append("on" if live else "off")
print("  원값 :", " ".join("T" if r else "F" for r in raw_seq))
print("  화면 :", " ".join(shown))

# 3) 선택 모듈 try-import -----------------------------------------------------------
print("\n[3] 선택 기능 불러오기")
try:
    import xcheck_api_not_here  # noqa: F401
except Exception:
    xcheck_api_not_here = None
print("  없는 모듈 → ", xcheck_api_not_here, "(그 기능만 꺼지고 나머지는 계속)")

# 4) _ask_takes_host(): 배포 순서가 어긋났을 때 --------------------------------------
print("\n[4] _ask_takes_host()")
tmp = Path(tempfile.mkdtemp(prefix="a01_ch00_"))
sys.path.insert(0, str(tmp))
mod = tmp / "askapi_demo.py"
mod.write_text("def ask(body, who, cc):\n    return 200, {'v': 'old'}\n", encoding="utf-8")
askapi = importlib.import_module("askapi_demo")
ns["askapi"] = askapi
try:
    askapi.ask({}, "-", "", host="x")
except TypeError as e:
    print("  옛 ask 에 host= 를 넘기면:", type(e).__name__, "-", str(e)[:60])
print("  옛 판   → takes_host =", ask_takes_host(), "| 캐시:", {Path(k).name: v[1] for k, v in ns["_ASK_SIG"].items()})
calls = 0
real_sig = inspect.signature
def counting(f):
    global calls; calls += 1; return real_sig(f)
inspect.signature = counting
for _ in range(5):
    ask_takes_host()
print("  같은 파일로 5번 더 물으면 signature 다시 본 횟수 =", calls)
time.sleep(0.05)
mod.write_text("def ask(body, who, cc, host=''):\n    return 200, {'v': 'new', 'host': host}\n", encoding="utf-8")
os.utime(mod, (time.time() + 5, time.time() + 5))
importlib.reload(askapi)
print("  새 판   → takes_host =", ask_takes_host(), "| signature 다시 본 횟수 =", calls)
inspect.signature = real_sig

# 5) _book_lang(): 언어 고르기 ------------------------------------------------------
print("\n[5] _book_lang()")
root = tmp / "book"
for lg in ("ko", "en"):
    (root / lg).mkdir(parents=True)
    (root / lg / "index.html").write_text("x", encoding="utf-8")
ns["BOOK_DIR"] = root
cases = [("/book/?lang=es", ""), ("/book/", "fr,de"), ("/book/", "es-MX,es;q=0.9,en;q=0.8"),
         ("/book/", "en;q=0.1, ko;q=0.9"), ("/book/", "en;q=0, ko;q=0.5"), ("/book/?lang=ko", "en")]
for path, al in cases:
    me = types.SimpleNamespace(path=path, headers={"Accept-Language": al})
    print(f"  {path:16s} Accept-Language={al!r:28s} → {book_lang(me, root)}")
