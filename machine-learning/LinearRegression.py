# < Linear Regresstion 선형회귀 >
# 단순선형회귀의 식: ŷ = wx + b
# 최소제곱법: 잔차 제곱합이 가장 작은 직선을 선택
# 직선의 계수와 절편을 활용

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)

print(lr.coef_)  # 회귀 계수  <-> 상관계수(.corr()): 선형 관계의 방향과 강도(-1~1)
print(lr.intercept_) # y절편


# < Multiple Linear Regression 다중 선형 회귀 >
# 다중선형회귀의 식:  ŷ= w₁x₁+ w₂x₂+ … + wₙxₙ+ b  (독립변수마다 계수w가하나씩)
# 계수의 의미: 해당 변수 1단위 증가시 예측값이 얼마나 변하는지(수치형에서)
# (범주형에서는 1단위 증가가 계수와 크게 연관이 있는것은 아님)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

num_cols = ["경력", "나이"]
cat_cols = ["지역"]

preprocess = ColumnTransformer([("num", StandardScaler(), num_cols),
                                ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)])

model = make_pipeline(preprocess, LinearRegression())

# 다중공선성: 독립변수끼리 강하게 관련되어 있어 변수의 영향을 구분하기 어려운 현상
# (데이터가 조금만 바뀌어도 계수가 크게 달라질 수 있음)
# 활용: statistics/Orthogonalization.py 




