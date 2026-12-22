# shipcast

여러 품목·고객군의 수요나 출하량을 예측할 때, **미래 정보가 새지 않게** 모델을 비교하는 파이썬 패키지입니다.

- 예측 시점을 한 칸씩 옮기며 반복 평가하는 rolling-origin backtest
- 계획 데이터는 예측 시점에 알려져 있던 버전만 사용
- naive, seasonal naive, 기존 계획을 같은 조건에서 비교

## 설치
Python 3.11 이상이 필요합니다.
```
pip install .             # 핵심 기능 (pandas, numpy)
pip install ".[models]"   # scikit-learn, xgboost, statsmodels, prophet 포함
pip install -e ".[dev]"   # 개발용
```

## 사용 예
```python
from shipcast.backtest import PanelSchema, naive, run_backtest, score, seasonal_naive

schema = PanelSchema(time="month", target="shipped", series=("product",), freq="MS")
predictions = run_backtest(
    panel,
    {"naive": naive(schema), "seasonal": seasonal_naive(schema, season_length=12)},
    schema,
    horizon=3,
    min_train=24,
)
print(score(predictions, by=["lead"]))
```
계획 버전까지 포함한 전체 예시는 [`examples/backtest_synthetic.py`](examples/backtest_synthetic.py), 방법과 수식은 [`src/shipcast/backtest/README.md`](src/shipcast/backtest/README.md)를 보세요. 저장소의 데이터는 모두 가상(synthetic)입니다.
