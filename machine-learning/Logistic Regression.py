# < Logistic Regression 로지스틱 회귀 >
# 독립변수로 선형점수를 계산하고, 0~1 사이의 확률로 바꿔 클래스를 분류하는 모델
# 최대우도추정법 (우도: 현재 계수와 절편을 가진 모델이 실제로 관측한 결과에 부여한 확률)
# 
# .decision_function(X) : 선형 점수(로짓) = 계수₁ × 독립변수₁ + 계수₂ × 독립변수₂ + … + 절편
# .predict_proba(X) : 클래스별 확률 =  1 / (1 + e^(−선형 점수)) (시그모이드 함수)
# .predict : 확률이 분류 임계값 보다 크면 1, 아니면 0

from sklearn.linear_model import LogisticRegression

logit_model = LogisticRegression()
logit_model.fit(X_train, y_train)











# 로지스틱 회귀 하이퍼파라미터 종류 정리
# C (규제 강도의 역수)
# penalty (규제 종류) : l1, l2, elasticnet, None
# l1_ratio (L1 규제 비율) : ElasticNet 사용 시 
# solver (최적화 알고리즘) : lbfgs, liblinear, saga등
# max_iter (최대 반복 횟수)
# class_weight (클래스별 가중치) : balanced(클래스 불균형 보정)
