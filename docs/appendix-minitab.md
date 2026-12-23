# 부록: Minitab 대조 방법

Python 결과가 Minitab과 같은지 확인하는 절차다. 대조는 Minitab이 있는 사람이 직접 해야 한다. 아직 대조하지 않았다.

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

(아직 없음)
