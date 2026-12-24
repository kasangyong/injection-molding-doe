# 사출 성형 DOE: 성형 가능성·무게·에너지 최적화와 사전 등록 검증

[![CI](https://github.com/kasangyong/injection-molding-doe/actions/workflows/ci.yml/badge.svg)](https://github.com/kasangyong/injection-molding-doe/actions/workflows/ci.yml)

공개 사출 성형 실험 데이터(PP 부품, 인자 6개, 1,000배치)로 6시그마 DMAIC를 진행했다. 앞 768배치(혼합 수준 완전 요인 배치)로 모형과 운전 조건을 정하고, 뒤 232배치는 판정 기준을 먼저 커밋한 뒤 한 번만 열어 검증했다.

## 결과 한눈에

- **무게를 정하는 인자:** 보압 > 사출 온도 > 사출 시간 > 사출 압력. 배압·보압 시간은 효과 없음
- **성형 가능성:** 사출 압력과 온도로 거의 완벽하게 예측된다(검증 AUC 0.985)
- **검증:** 주 판정 5개 중 4개 통과. 95% 예측 구간 포함률은 0.910으로 근소하게 실패. 사후 진단(같은 데이터)으로는 구간 폭보다 0.07 g 치우침이 주된 원인으로 보인다(판정은 실패 그대로)
- **핵심 발견:** 검증 배치가 예측보다 평균 0.07 g 무거웠다(회차 이동인지 보간 편향인지는 구분 불가). 운전 창은 성형 가능성은 맞혔지만 무게 ±0.05 g 공차는 맞히지 못했다
- **무게 정의와 CAD:** 무게 1개는 샷 1회(원판 2개 + 러너·스프루)다. CAD 부피 × PP 밀도는 5.17 g로 목표 5.645 g보다 가볍다. CAD 공급계가 일부만 들어 있는 것으로 보여(가설) 목표를 CAD로 독립 확인하지는 못했다
- **공정능력:** 같은 조건 배치 평균 SD 0.033 g. ±0.05 g 공차(가정)에서 배치 평균 기준 Cpk 최대 0.50. 산포를 나눠 보면 배치 안 흔들림을 0으로 만들어도 배치 간 SD 0.028 g만으로 샷 기준 상한이 0.59라, 인자 최적화만으로는 1.33에 닿지 않는다(배치 간 SD가 조건과 무관하다는 가정 아래)
- **계산 확인:** 같은 입력 표로 R에서 모형 적합부터 다시 계산해 ANOVA·RSM 숫자 459개가 상대 차이 3×10⁻¹⁰ 이하로 일치했다. 데이터 준비, 최적화, 예측 구간은 대상이 아니다(Minitab 대조는 아직)
- **원 논문과 비교(사후):** 무게 인자 순서와 좋은 조건의 자리가 저자들의 논문과 같다. 논문이 새로 찍은 재현 배치 7개도 이 프로젝트 모형이 평균 0.076 g 가볍게 예측해, 검증 때와 같은 치우침이 다시 나왔다
- **다음 단계:** 시작 보정이 작동하는지, 같은 치우침이 다시 나오는지 보는 확인 실험을 사전 등록했다
- **권장:** 시작 조건(Tinj 185 °C, tinj 0.625 s, Pinj 35 bar, Ph 10 bar, Bp 30 bar, th 4 s)에서 무게를 재고 보압으로 재조정하는 절차

전체 내용: [docs/final-report.md](docs/final-report.md) · 흐름 요약: [docs/project-summary.md](docs/project-summary.md) · 한 장 요약: [docs/a3-report.md](docs/a3-report.md) · 용어: [docs/study-notes.md](docs/study-notes.md)

## 그림으로 보기

| 무게에 효과가 있는 항 | 운전 창 (겹친 등고선도) | 검증: 예측 대 실제 |
|---|---|---|
| ![표준화 효과의 파레토 차트](reports/figures/analyze_pareto_w_mean.png) | ![겹친 등고선도](reports/figures/improve_overlaid_contour.png) | ![검증 산점도](reports/figures/validate_weight_pred.png) |
| 보압(Ph)과 사출 온도(Tinj)가 가장 크고, 배압·보압 시간 항은 기준선 아래 | 초록 영역이 운전 창: 세 조건을 모두 만족하는 좁은 띠 | 검증 배치가 예측보다 평균 0.07 g 무거움 |

그래프마다 읽는 법은 [docs/figures.md](docs/figures.md)에 있다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/project-summary.md](docs/project-summary.md) | 결과 요약: 방법, 진행, 해석, 결론의 강도 |
| [docs/study-notes.md](docs/study-notes.md) | 공부 노트: 나온 개념 22개 |
| [docs/a3-report.md](docs/a3-report.md) | A3 과제 완료 보고 (한 장) |
| [docs/design/2026-12-23-plan.md](docs/design/2026-12-23-plan.md) | 분석 계획과 변경 기록 |
| [docs/phases/define.md](docs/phases/define.md) | 차터, SIPOC, CTQ |
| [docs/phases/measure.md](docs/phases/measure.md) | 데이터 점검, 측정 해상도, 기준선 |
| [docs/phases/analyze.md](docs/phases/analyze.md) | ANOVA, 반응표면, 로지스틱, 적합 결여 |
| [docs/phases/improve.md](docs/phases/improve.md) | 최적화, 운전 창, 판정 기준 |
| [docs/phases/validate.md](docs/phases/validate.md) | 판정 결과와 사후 탐색 |
| [docs/phases/control.md](docs/phases/control.md) | 관리 계획, 공차 민감도, 산포 분해, 다음 실험 |
| [docs/phases/confirmation-protocol.md](docs/phases/confirmation-protocol.md) | 확인 실험 사전 등록 |
| [docs/phases/paper-comparison.md](docs/phases/paper-comparison.md) | 원 논문과 비교, 외부 재현 배치 7개 점검 |
| [docs/appendix-minitab.md](docs/appendix-minitab.md) | Minitab 대조 절차, R 교차 검증 결과 |
| [docs/figures.md](docs/figures.md) | 그림 모음(대표 19장, 같은 형식 5장은 파일명 안내)과 그래프 읽는 법 |

## 대시보드

배포: https://injection-molding-doe.streamlit.app/ (첫 접속 시 데이터를 받고 모형을 적합하느라 30초~1분 걸린다)

![조건 시뮬레이터 화면](docs/img/dashboard_simulator.png)

| 반응 최적화 도구 (조건 시뮬레이터) | 공정능력 Sixpack 중 네 칸 (I-MR 관리도 화면, 모의 데이터) |
|---|---|
| ![반응 최적화 도구](docs/img/dashboard_optimizer.png) | ![공정능력 Sixpack](docs/img/dashboard_sixpack.png) |

```bash
.venv/Scripts/python -m pip install -e ".[dashboard]"
streamlit run app/dashboard.py
```

| 화면 | 용도 |
|---|---|
| 개요 · 요인 효과 · 검증 결과 | 결과 보고 (커밋된 표만 읽음). 요인 효과는 표준화 효과 파레토 차트, ANOVA, 주효과도 |
| 조건 시뮬레이터 | 조건별 P(G)·무게·에너지 예측, Minitab 형식 반응 최적화 도표(반응별 만족도 d와 종합 D) |
| 운전 창 지도 | 두 인자를 동시에 움직일 때의 겹친 등고선도(흰 영역 = 운전 창) 또는 무게 색 지도 |
| 시작 보정 계산기 | 첫 3배치 평균으로 보압 조정량 계산 |
| I-MR 관리도 | 배치 평균 무게 입력(CSV 또는 표), 판정 규칙 1~3, ±1σ·±2σ 구역, 공정능력 Sixpack(Cpk/Ppk) |

- 모형 화면은 `data/raw/Dataset.csv`가 없으면 Zenodo에서 한 번 받아 md5를 확인한다. 처음 모형 적합에 약 30초 걸린다
- Streamlit Community Cloud에 이 저장소를 연결하면 그대로 배포된다. 메인 파일은 `app/dashboard.py`, 의존성은 `requirements.txt`

## 재현

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # Linux/macOS: .venv/bin/python

# 데이터: https://zenodo.org/records/20309380 에서 Dataset.csv를 받아 data/raw/에 둔다
# md5 59bd6dacadbabc8de01eb2d73f36179a

python scripts/run_measure.py
python scripts/run_analyze.py        # GP 교차 검증 때문에 15~20분
python scripts/run_improve.py
python scripts/run_lack_of_fit.py
python scripts/run_control.py
python scripts/run_minitab.py
python scripts/run_cad.py            # CAD 대조: pip install -e ".[cad]" 필요, STEP 파일은 자동으로 받음
python scripts/run_dispersion.py     # 산포 분해
python scripts/run_crosscheck.py     # R 교차 검증: R과 car 패키지 필요
python scripts/run_confirmation.py   # 확인 실험 판정: 기록 파일이 생기기 전에는 실험할 점만 출력
python scripts/run_confirmation_oc.py  # 확인 실험 기준의 작동 특성 모의 실험 (약 3분)
python scripts/run_paper_compare.py    # 원 논문 Table 8 재현 배치로 본 외부 점검 (사후)
pytest && ruff check . && mypy
```

- `scripts/run_validate.py`는 이미 한 번 실행됐다. 결과는 `reports/validation_result.json`에 있고, 스크립트는 다시 실행되지 않게 막혀 있다(`--dry-run`은 분석 배치로만 돈다). 새로 받은 저장소에서는 `reports/validation_unlock`이 없으므로 검증 배치가 잠긴 상태로 시작한다
- 사후 탐색: `python scripts/run_validate_explore.py`, `python scripts/run_v3_posthoc.py`, `python scripts/run_validate_figures.py`, `python scripts/run_tolerance.py` (검증 결과 파일 필요, 판정은 바꾸지 않음)
- CI(GitHub Actions)가 push마다 원자료를 받아 md5를 확인한 뒤 ruff, mypy, pytest(대시보드 화면 실행 포함)를 돌린다

## 구조

```
src/doe/        config, io(검증 잠금 로더), design, models, fit, optimize, spc, confirm, plotting
app/            Streamlit 대시보드
scripts/        단계별 실행 스크립트
tests/          로더 잠금, 설계 구조, 모형, NIST 2³ 대조, 관리 규칙, 확인 실험 판정, 대시보드
docs/           계획, 단계별 문서, 최종 보고서
reports/        그림, 표, 검증 결과
```

## 데이터 출처와 라이선스

원본 `Dataset.csv`는 이 저장소에 포함하지 않는다. 다만 `reports/tables/validate_predictions.csv`(검증 배치와 예측값)와 `reports/minitab/*.csv`(분석 배치)에는 원 데이터가 가공되어 들어 있다. 원 데이터 라이선스(CC BY 4.0)에 따라 아래 출처를 표기한다.

> Pérez-González, J., Sánchez-Calleja, I., Fernandez-Gorgojo, A., Ferrero-Guillén, R., Martínez-Gutiérrez, A., & Díez-González, J. (2026). Injection-Molded Polypropylene Parts: Experimental Process Dataset with Part Weights, Energy Consumption and CAD Geometry [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20309380 (CC BY 4.0)

NIST 2³ 사례 데이터(`tests/data/SPLETT3.DAT`): NIST/SEMATECH e-Handbook of Statistical Methods, https://www.itl.nist.gov/div898/handbook/

코드: MIT ([LICENSE](LICENSE)).
