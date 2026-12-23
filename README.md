# 사출 성형 DOE: 성형 가능성·무게·에너지 최적화와 사전 등록 검증

공개 사출 성형 실험 데이터(PP 부품, 인자 6개, 1,000배치)로 6시그마 DMAIC를 진행했다. 앞 768배치(혼합 수준 완전 요인 배치)로 모형과 운전 조건을 정하고, 뒤 232배치는 판정 기준을 먼저 커밋한 뒤 한 번만 열어 검증했다.

## 결과 한눈에

- **무게를 정하는 인자:** 보압 > 사출 온도 > 사출 시간 > 사출 압력. 배압·보압 시간은 효과 없음
- **성형 가능성:** 사출 압력과 온도로 거의 완벽하게 예측된다(검증 AUC 0.985)
- **검증:** 주 판정 5개 중 4개 통과. 95% 예측 구간 포함률은 0.910으로 근소하게 실패
- **핵심 발견:** 검증 배치가 예측보다 평균 0.07 g 무거웠다(회차 이동인지 보간 편향인지는 구분 불가). 운전 창은 성형 가능성은 맞혔지만 무게 ±0.05 g 공차는 맞히지 못했다
- **공정능력:** 같은 조건 배치 간 SD 0.033 g. ±0.05 g 공차(가정)에서 배치 평균 기준 Cpk 최대 0.50. 인자 최적화만으로는 1.33에 도달하기 어렵다
- **권장:** 시작 조건(Tinj 185 °C, tinj 0.625 s, Pinj 35 bar, Ph 10 bar, Bp 30 bar, th 4 s)에서 무게를 재고 보압으로 재조정하는 절차

전체 내용: [docs/final-report.md](docs/final-report.md)

## 문서

| 문서 | 내용 |
|---|---|
| [docs/design/2026-12-23-plan.md](docs/design/2026-12-23-plan.md) | 분석 계획과 변경 기록 |
| [docs/phases/define.md](docs/phases/define.md) | 차터, SIPOC, CTQ |
| [docs/phases/measure.md](docs/phases/measure.md) | 데이터 점검, 측정 해상도, 기준선 |
| [docs/phases/analyze.md](docs/phases/analyze.md) | ANOVA, 반응표면, 로지스틱, 적합 결여 |
| [docs/phases/improve.md](docs/phases/improve.md) | 최적화, 운전 창, 판정 기준 |
| [docs/phases/validate.md](docs/phases/validate.md) | 판정 결과와 사후 탐색 |
| [docs/phases/control.md](docs/phases/control.md) | 관리 계획, 다음 실험 |
| [docs/appendix-minitab.md](docs/appendix-minitab.md) | Minitab 대조 절차 |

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
pytest && ruff check . && mypy
```

- `scripts/run_validate.py`는 이미 한 번 실행됐다. 결과는 `reports/validation_result.json`에 있고, 스크립트는 다시 실행되지 않게 막혀 있다(`--dry-run`은 분석 배치로만 돈다). 새로 받은 저장소에서는 `reports/validation_unlock`이 없으므로 검증 배치가 잠긴 상태로 시작한다
- 사후 탐색: `python scripts/run_validate_explore.py` (검증 결과 파일 필요)

## 구조

```
src/doe/        config, io(검증 잠금 로더), design, models, fit, optimize, plotting
scripts/        단계별 실행 스크립트
tests/          로더 잠금, 설계 구조, 모형, NIST 2³ 대조
docs/           계획, 단계별 문서, 최종 보고서
reports/        그림, 표, 검증 결과
```

## 데이터 출처와 라이선스

원본 `Dataset.csv`는 이 저장소에 포함하지 않는다. 다만 `reports/tables/validate_predictions.csv`(검증 배치와 예측값)와 `reports/minitab/*.csv`(분석 배치)에는 원 데이터가 가공되어 들어 있다. 원 데이터 라이선스(CC BY 4.0)에 따라 아래 출처를 표기한다.

> Pérez-González, J., Sánchez-Calleja, I., Fernandez-Gorgojo, A., Ferrero-Guillén, R., Martínez-Gutiérrez, A., & Díez-González, J. (2026). Injection-Molded Polypropylene Parts: Experimental Process Dataset with Part Weights, Energy Consumption and CAD Geometry [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20309380 (CC BY 4.0)

NIST 2³ 사례 데이터(`tests/data/SPLETT3.DAT`): NIST/SEMATECH e-Handbook of Statistical Methods, https://www.itl.nist.gov/div898/handbook/

코드: MIT ([LICENSE](LICENSE)).
