# backtest: 방법과 가정

## 1. Rolling-origin 평가
기간을 $1, \dots, T$, 예측 지평을 $H$, 첫 학습 길이를 $m$, 이동 간격을 $s$라 한다. 예측 시점(origin)은

$$o_k = m + (k-1)s, \qquad o_k + H \le T$$

이고, 각 $o_k$에서 $\{1,\dots,o_k\}$로 학습해 $\{o_k+1,\dots,o_k+H\}$를 예측한다. `max_train`을 주면 최근 최대 `max_train`개 기간만 학습에 쓴다. 이 값은 $m$ 이상이어야 한다. 지평이 완전히 들어가지 않는 시점은 제외한다.

분할은 행이 아니라 **기간** 단위다. scikit-learn의 `TimeSeriesSplit`은 행 순서로 나누므로, 여러 계열이 쌓인 표에 그대로 쓰면 같은 달이 학습과 평가에 나뉘어 들어갈 수 있다. 계열이 하나이고 $s=H$이며 마지막 평가 구간이 $T$에서 끝나면 두 방식이 일치함을 테스트로 확인한다.

## 2. 미래 정보 차단
모델은 `forecast(history, future)` 함수이며 받는 정보가 제한된다.

| 입력 | 내용 |
|---|---|
| `history` | origin에서 끝나는 학습 구간의 모든 컬럼 |
| `future` | 키, `known_future`로 선언한 컬럼, 해당 시점의 계획 |

실적과 선언하지 않은 컬럼은 `future`에 들어가지 않는다. 계획은 키마다 발행 시각이 $\text{as\_of}(o_k)$ 이하인 버전 중 가장 최근 것을 쓴다.

`as_of`에는 기본값이 없다. 월초 날짜(`2026-07-01`)로 7월을 나타내는 데이터라면 origin 7월은 보통 "7월 마감 후"를 뜻하므로, 실제 예측 업무 시점에 맞게 지정해야 한다.

**막지 못하는 것**: backtest 바깥에서 전체 기간으로 미리 계산한 피처(전체 평균으로 스케일링한 값 등)가 `history`에 들어 있으면 누수를 감지할 수 없다. 사후에 정정된 실적도 마찬가지다. 원본의 `DataFrame.attrs`도 모델에 전달될 수 있으므로 미래 실적을 담지 않는다.

범주형 컬럼의 범주 목록에는 아직 나타나지 않은 값도 남는다. `history`와 `future`의 범주 코드가 어긋나면 코드를 그대로 쓰는 모델이 틀린 예측을 내므로, 목록을 줄이지 않고 그대로 넘긴다.

## 3. 기준선
계절 길이를 $L$이라 하면 seasonal naive는

$$\hat y_{o+h} = y_{\,o+h-L\lceil h/L \rceil}$$

이고, naive는 $L=1$인 경우다. 참조 기간이 학습 구간 밖이거나 해당 계열에 그 기간의 실적이 없으면 NaN이다. `from_column`은 계획 등 예측 시점에 알려진 컬럼 값을 그대로 예측으로 쓴다.

## 4. 지표
$$\text{MAE}=\frac{1}{n}\sum|\hat y-y|,\qquad \text{WAPE}=\frac{\sum|\hat y-y|}{\sum|y|},\qquad \text{Bias}=\frac{\sum(\hat y-y)}{\sum|y|}$$

- WAPE는 물량이 큰 계열의 영향이 크다. 소량 품목이 중요하면 `by`로 나누어 본다.
- Bias가 양수면 과대 예측이다.
- MAPE는 실적이 0이면 정의되지 않아 넣지 않았다.
- **모든 모델의 예측이 유한한 행만** 채점한다. 한 모델이라도 행이 없거나 예측이 NaN 또는 무한대이면 모두 제외한다. 같은 행에 같은 모델의 예측이 중복되면 오류다.
- $n$은 그룹별 공통 채점 행 수(`n_scored`)이고, `n_total`은 해당 그룹에서 모델별로 들어온 행 수다. 두 값의 차이가 크면 어떤 모델이 어떤 계열을 예측하지 못했는지 확인한다.
- $n=0$이면 세 지표 모두 NaN이다. 채점한 실적이 모두 0이면 WAPE와 Bias는 NaN이다.

## 5. 가정과 한계
- 계열·기간마다 한 행이고, 기간은 `freq` 간격으로 빠짐없이 이어진다. 특정 계열에만 없는 행은 오류가 아니며 평가에서 빠지므로, 수요가 없던 기간은 0으로 채워야 한다.
- origin마다 모델을 다시 학습하므로 실행 시간은 origin 수에 비례한다.
- 겹치는 지평의 오차는 서로 상관되어 있다. 독립 표본을 가정한 유의성 검정을 그대로 적용하면 안 된다.

## 참고 문헌
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450.
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts.
