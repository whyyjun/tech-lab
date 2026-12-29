# < Polynomial Regression 다항회귀 >
# 2차 다항 회귀의 식: 예측값 = 계수₁ × x + 계수₂ × x² + 절편
# 차수가 높을 수록 과적합 될 수 있음 (차수 높일 수록 데이터에 더 맞게 회귀선 만듬)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression

poly = PolynomialFeatures(degree=2, include_bias=False)
# degree=2 : 2차 다항 특성 변환
# include_bias = False : 값이 전부 1인 열을 만들지 않겠다. (이미 절편이 그 역할을 하고있어서)

model = make_pipeline(StandardScaler(),
                      PolynomialFeatures(degree=2, include_bias=False),
                      LinearRegression())
model.fit(X_train, y_train)
pred = model.predict(X_test)
# LinearRegression 자리에는 Ridge()나 Lasso() 같은 다른 회귀 모델 사용 가능
# polynomialfeatures()는 다항으로 사용할 수 있게 형태만 바꿔주는것, 선형회귀에 넣어야 다항회귀 됨

# 하이퍼파라미터 종류 정리
# degree (다항식 차수)
# include_bias (상수항 추가 여부)
# interaction_only (변수 간 곱 항 생성 여부)
# 다항 회귀 + Ridge(alpha) (L2 규제 강도)
# 다항 회귀 + Lasso(alpha) (L1 규제 강도)
# 다항 회귀 + ElasticNet(alpha) (L1 규제 비율)