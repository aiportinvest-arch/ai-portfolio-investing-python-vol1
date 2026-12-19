# AI 포트폴리오 투자: 증거가 비중을 정한다 — 파이썬 코드판 1권의 코드

지은이 Jason Lee. 책에 실린 실험 스크립트와 실행 결과를 장별로 모은 저장소입니다.

## 구성

| 폴더 | 장 | 스크립트 | 실행 결과 |
|---|---|---|---|
| `ch00/` | 0장 포털과 다섯 화면 | ch00_try.py | out/ |
| `ch01/` | 1장 예금보다 충분히 보상되지 않으면 위험을 지지 않는다 | ch01_try.py, ch01b_try.py | out/ |
| `ch02/` | 2장 무엇과 비교할 것인가 | ch02_try.py, ch02b_try.py | out/ |
| `ch03/` | 3장 백테스트는 왜 거짓말을 하는가 | ch03_try.py, ch03b_try.py | out/ |
| `ch04/` | 4장 규칙을 먼저 적고 결과를 나중에 본다 | ch04_try.py, ch04b_try.py | out/ |
| `ch05/` | 5장 통합 배분 | ch05_try.py, ch05b_try.py | out/ |
| `ch06/` | 6장 자산배분 On-Off | ch06_try.py, ch06_try_b.py | out/ |
| `ch07/` | 7장 미국주식 포트폴리오 | ch07_try.py, ch07_try_b.py, ch07_try_c.py | out/ |
| `ch08/` | 8장 한국 주식 | ch08_try.py, ch08_try_b.py, ch08_try_c.py | out/ |
| `ch09/` | 9장 ETF 크로스에셋 | ch09_try.py, ch09_try_b.py | out/ |
| `ch10/` | 10장 결과 공개 | ch10_try.py | out/ |
| `ch11/` | 11장 운영 루틴과 한계 | ch11_try.py | out/ |

## 실행

```
pip install -r requirements.txt
export AIPORT_ROOT=/path/to/apps      # Windows PowerShell: $env:AIPORT_ROOT = "D:/path/to/apps"
python -B ch01/ch01_try.py
```

- 환경: Python 3.10 이상, numpy, pandas 2.2 이상(`freq="ME"`), scipy. 저자는 Python 3.13, pandas 2.3, numpy 2.3, scipy 1.16에서 돌렸습니다.
- 스크립트가 만드는 합성 자료만으로 도는 것은 `ch04/ch04b_try.py` 하나입니다. 나머지는 책이 다루는 앱의 원본 소스를 읽기 전용으로 불러 쓰며, 그 소스는 이 저장소에 들어 있지 않습니다.
- 앱 소스가 없으면 스크립트는 안내 문구를 내고 멈춥니다. 그때는 각 장의 `out/` 폴더에서 실행 결과를 읽으세요(책 본문에도 같은 값이 실려 있습니다).
- 앱 소스가 있으면 `AIPORT_ROOT` 에 그 폴더(`risk_on_off/`, `portal/`, `ml4t_portfolio_app/` 등이 들어 있는 상위 폴더)를 알려 줍니다.
- 숫자 자료는 합성 자료이거나 설명용 가정입니다. 실제 수익률이나 종목 비중이 아니며 투자 권유가 아닙니다.
- 스크립트는 저장소나 앱의 파일에 쓰지 않도록 짰습니다.
- 라이선스는 MIT입니다(`LICENSE`).
