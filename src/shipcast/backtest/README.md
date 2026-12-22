# backtest: 방법과 가정

## 1. Rolling-origin 평가
기간을 $1, \dots, T$, 예측 지평을 $H$, 첫 학습 길이를 $m$, 이동 간격을 $s$라 한다. 예측 시점(origin)은

$$o_k = m + (k-1)s, \qquad o_k + H \le T$$

이고, 각 $o_k$에서 $\{1,\dots,o_k\}$로 학습해 $\{o_k+1,\dots,o_k+H\}$를 예측한다. `max_train`을 주면 최근 구간만 학습에 쓴다. 지평이 완전히 들어가지 않는 시점은 제외한다.

분할은 행이 아니라 **기간** 단위다. scikit-learn의 `TimeSeriesSplit`은 행 순서로 나누므로, 여러 계열이 쌓인 표에 그대로 쓰면 같은 달이 학습과 평가에 나뉘어 들어갈 수 있다. 계열이 하나일 때 두 방식이 일치함을 테스트로 확인한다.

## 2. 미래 정보 차단
모델은 `forecast(history, future)` 함수이며 받는 정보가 제한된다.

| 입력 | 내용 |
|---|---|
| `history` | origin까지의 모든 컬럼 |
| `future` | 키, `known_future`로 선언한 컬럼, 해당 시점의 계획 |

실적과 선언하지 않은 컬럼은 `future`에 들어가지 않는다. 계획은 키마다 발행 시각이 $\text{as\_of}(o_k)$ 이하인 버전 중 가장 최근 것을 쓴다.

`as_of`에는 기본값이 없다. 월초 날짜(`2026-07-01`)로 7월을 나타내는 데이터라면 origin 7월은 보통 "7월 마감 후"를 뜻하므로, 실제 예측 업무 시점에 맞게 지정해야 한다.

**막지 못하는 것**: backtest 바깥에서 전체 기간으로 미리 계산한 피처(전체 평균으로 스케일링한 값 등)가 `history`에 들어 있으면 누수를 감지할 수 없다. 사후에 정정된 실적도 마찬가지다.

## 3. 기준선
계절 길이를 $L$이라 하면 seasonal naive는

$$\hat y_{o+h} = y_{\,o+h-L\lceil h/L \rceil}$$

이고, naive는 $L=1$인 경우다. 참조할 실적이 없는 계열(신규 품목 등)은 NaN이다. `from_column`은 계획 값을 그대로 예측으로 쓴다.

## 4. 지표
$$\text{MAE}=\frac{1}{n}\sum|\hat y-y|,\qquad \text{WAPE}=\frac{\sum|\hat y-y|}{\sum|y|},\qquad \text{Bias}=\frac{\sum(\hat y-y)}{\sum|y|}$$

- WAPE는 물량이 큰 계열의 영향이 크다. 소량 품목이 중요하면 `by`로 나누어 본다.
- Bias가 양수면 과대 예측이다.
- MAPE는 실적이 0이면 정의되지 않아 넣지 않았다.
- **모든 모델이 예측한 행만** 채점한다. `n_scored`가 `n_total`보다 많이 작으면, 어떤 모델이 어떤 계열을 예측하지 못했는지 먼저 확인한다.

## 5. 가정과 한계
- 계열·기간마다 한 행이고, 기간은 `freq` 간격으로 빠짐없이 이어진다. 특정 계열에만 없는 행은 오류가 아니며 평가에서 빠지므로, 수요가 없던 기간은 0으로 채워야 한다.
- origin마다 모델을 다시 학습하므로 실행 시간은 origin 수에 비례한다.
- 겹치는 지평의 오차는 서로 상관되어 있다. 독립 표본을 가정한 유의성 검정을 그대로 적용하면 안 된다.

## 참고 문헌
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
