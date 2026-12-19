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
python -B ch01/ch01_try.py
```

- 숫자 자료는 스크립트가 만드는 합성 자료이거나 설명용 가정입니다. 실제 수익률이나 종목 비중이 아니며 투자 권유가 아닙니다.
- 책에서 다룬 앱의 원본 소스는 이 저장소에 들어 있지 않습니다. 원본 함수를 읽어 돌리는 스크립트는 앱 소스가 있는 폴더를 환경 변수 `AIPORT_ROOT` 로 알려 주어야 실행됩니다. 그 소스가 없으면 해당 스크립트는 실행되지 않습니다.
- `out/` 의 파일은 저자의 PC에서 실제로 돌려 얻은 출력입니다.
- 스크립트는 저장소나 앱의 파일에 쓰지 않도록 짰습니다.
