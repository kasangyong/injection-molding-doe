# 부록: Minitab 대조 방법

Python 결과가 Minitab과 같은지 확인하는 절차다. 대조는 Minitab이 있는 사람이 직접 해야 하고, 아직 하지 않았다. 대신 독립 구현인 R로 같은 계산을 다시 해서 맞춰 봤다(5절).

## 1. 이미 확인한 것

- 회귀·효과 계산 코드를 NIST/SEMATECH e-Handbook의 와전류 2³ 사례로 검증했다(`tests/test_nist.py`). 계수 8개(평균, X1 1.55125, X2 −0.43375, X3 0.10625, 교호작용 4개)와 축소 모형(평균 + X1 + X2)의 잔차 SD 0.30429가 소수점 아래 5~9자리까지 일치한다
- 출처: https://www.itl.nist.gov/div898/handbook/pri/section6/pri615.htm , pri616.htm

## 2. 파일 만들기

```bash
python scripts/run_minitab.py
```

| 파일 | 내용 |
|---|---|
| `reports/minitab/minitab_g_batches.csv` | 분석 G 배치 513개: 인자 6개, `w_mean`, `ln_s`, `energy_clean` |
| `reports/minitab/minitab_all_batches.csv` | 분석 768배치: 인자 6개, 라벨, `is_G` |
| `reports/minitab/python_reference.json` | 비교할 Python 숫자 |

## 3. Minitab 절차와 비교할 숫자

### 3.1 일반 완전 요인 ANOVA

1. 통계분석 > DOE > 요인 > 사용자 정의 요인 설계 정의: 인자 6개를 모두 "일반 완전 요인"으로 지정
2. 통계분석 > DOE > 요인 > 요인 설계 분석: 반응 `w_mean`, 항 = 차수 2까지
3. ANOVA 표의 `Adj SS`, `DF`, `F`를 `python_reference.json`의 `anova_type3_w_mean`과 비교

주의: G 배치는 불균형이라 Minitab의 Adj SS(Type III)와 본문의 Type II 값이 다르다. 비교는 `anova_type3_*`로 한다. 셀이 비어 있는 조합(예: Tinj 180 °C·Pinj 15 bar의 G가 2개뿐)이 있어 Minitab이 일부 교호작용을 추정할 수 없다고 경고할 수 있다. 그 경우 경고 내용을 그대로 기록한다.

### 3.2 반응 표면 (코딩 단위)

1. 통계분석 > DOE > 반응 표면 > 사용자 정의 반응 표면 설계 정의: 연속 인자 6개, 낮음/높음 = Tinj 180/240, tinj 0.5/2.0, Pinj 5/35, Ph 5/35, Bp 15/30, th 4/6
2. 반응 표면 설계 분석: 항 = 1차 6개 + 제곱 4개(Tinj, tinj, Pinj, Ph) + 2인자 교호작용 15개. Bp, th의 제곱항은 넣지 않는다(2수준)
3. "코딩된 계수" 표를 `rsm_full_coded_coef_w_mean`과, 모형 요약(S, R-sq, R-sq(adj), R-sq(pred))을 `rsm_full_summary_w_mean`과 비교

### 3.3 기록

일치하면 차이의 최댓값과 함께 이 문서 4절에 적는다. 다르면 다른 숫자와 Minitab 설정 화면을 적는다.

## 4. 대조 결과

(Minitab 대조는 아직 없음. R 교차 검증은 5절)

## 5. R 교차 검증 (2026-12-24)

Minitab이 없어 R 4.6.2와 car 3.1.5로 같은 계산을 처음부터 다시 했다. R 스크립트는 Python의 모형 결과를 읽지 않는다. 입력은 위 2절의 CSV와 설정값 두 개(축소 무게 모형에 남긴 항 목록, 로지스틱 벌점 세기 C = 3)다. 다만 CSV 자체가 Python 로더의 산출물이다. 파생 열(`w_mean`, `ln_s`, `energy_clean`, `is_G`)과 G 선별, 기록 오류 처리가 모두 Python에서 왔다. 그래서 이 대조가 확인하는 범위는 **같은 입력 표에서 모형 적합 이후의 계산**이다. 데이터 준비, 항 선택 과정, 운전 창, desirability, GP, 예측 구간 계산은 대상이 아니다. 비교는 R 실행이 끝난 뒤 따로 한다.

```bash
Rscript -e 'install.packages("car", repos = "https://cloud.r-project.org")'   # R 설치 뒤 한 번
python scripts/run_crosscheck.py   # scripts/crosscheck.R을 실행하고 숫자 1,227개를 비교
```

결과: `reports/crosscheck/comparison.csv`(숫자별), `crosscheck_summary.json`(요약).

| 비교 대상 | R 구현 | 숫자 수 | 최대 상대 차이 |
|---|---|---|---|
| 일반 완전 요인 ANOVA Type II (SS, DF, F), 반응 3개 | `lm` + `car::Anova(type = 2)` | 195 | 4×10⁻¹¹ |
| 같은 모형 Type III (Minitab Adj SS 방식, 합이 0인 코딩) | `contr.sum` + `car::Anova(type = 3)` | 135 | 3×10⁻¹⁰ |
| 전체 RSM 코딩 계수, 반응 3개 | `lm`, 코딩 단위 | 78 | 5×10⁻¹² |
| S, R², 수정 R², 예측 R²(PRESS) | `summary.lm`, `hatvalues` | 12 | 1×10⁻¹⁴ |
| 축소 무게 모형의 계수, SE, t | `lm` | 39 | 2×10⁻¹⁴ |
| 벌점 로지스틱의 배치별 G 확률 (768배치) | 같은 목적 함수를 `optim`(BFGS)으로 직접 최소화 | 768 | 확률 차이 최대 0.007 |

- 선형 모형은 모두 부동소수점 반올림 수준에서 같다. Type III를 Minitab 방식으로 계산하는 부분(합이 0인 코딩)도 R과 같다
- 로지스틱만 0.007 차이가 났다. scikit-learn의 기본 수렴 기준(tol 1e-4)에서 일찍 멈췄기 때문이다. 기준을 1e-10으로 조이면 R과 차이가 5×10⁻⁷로 줄었다. 즉 모형은 같고 최적화를 멈춘 지점만 다르다
- 배포한 모형은 바꾸지 않았다. 사전 등록 검증에 쓴 모형이기 때문이다. 조인 모형과 비교하면 768배치 중 1배치에서 "G 확률 0.9 이상" 판단이 바뀐다. G 확률이 0.9 경계 근처인 한 배치다(분석 배치로 비교했고, 운전 창 격자로는 확인하지 않았다)
- 이 대조로 "Minitab과 같다"고 말할 수는 없다. "같은 입력 표에서 독립 구현(R)과 같다"까지다. Minitab의 후진 제거 기본 α 같은 설정 차이는 3절 절차로 직접 확인해야 한다
