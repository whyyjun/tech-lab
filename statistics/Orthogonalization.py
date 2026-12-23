# <직교화>
# 분석 전에 변수를 다듬는 전처리 기법 
# 한 변수에서 다른 변수와 겹치는 부분을 걷어내는 작업
# 서로 (선형적)상관이 없게 만든다는 뜻

# 회귀식에서 잔차를 구한다는 것은 회귀선으로 설명할 수 없는 부분을 남긴다
# ex) 직교화할 변수: 공공지출, 걷어낼 요소: 1인당 GDP, 직교결과: GDP 영향을 뺀 공공지출

# 잔차는 회귀식에 포함된 요소를 걷어낸 결과값(직교화)


# 개념
import numpy as np
from scipy import stats

gdp = np.array([5, 10, 20, 40, 60])                 # x: 걷어낼 요소
spend = np.array([300, 700, 1000, 2500, 2800])      # y: 직교화할 변수

# 1. 단순선형회귀
result = stats.linregress(gdp, spend)

# 2. 예측값
pred = result.intercept + result.slope * gdp 

# 3. 잔차 = 직교화된 지출
resid = spend - pred

print(f"기울기: {result.slope:.2f}")          
print(f"절편: {result.intercept:.2f}")      
print(f"상관계수 r: {result.rvalue:.3f}")   
print("잔차:", resid.round(1))               
print("직교화 후 r:", np.corrcoef(gdp, resid)[0, 1])   # 0에 가까움


# 실무적 활용 
import numpy as np
import statsmodels.api as sm  # 통계분석 라이브러

gdp = np.array([5, 10, 20, 40, 60])
spend = np.array([300, 700, 1000, 2500, 2800])

X = sm.add_constant(gdp)        # 걷어낼 변수 (여러 개도 가능) - gdp자리
resid = sm.OLS(spend, X).fit().resid # 잔차 가져오는 모델
print(resid.round(1))           # [-108.7   52.4 -125.5  418.7 -237. ]

# OLS(spend, X): 지출 = a + b × GDP라는 모델을 세웁니다.
# .fit(): a ≈ 169.71, b ≈ 47.79를 계산합니다.
# .resid: 실제 지출에서 예측값을 뺀 잔차를 가져옵니다.