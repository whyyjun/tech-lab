# k-최근접 이웃(K-Nearest Neighbors, KNN)
# 새 관측값과 거리 기준으로 가까운 훈련 관측 K개를 선택하여 예측하는 알고리즘

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

model_class = KNeighborsClassifier(n_neighbors=5)
model_class.fit(X_train, y_train)

pred_test_class = model_class.predict(X_test)

print(accuracy_score(y_test, pred_test_class))


# KNN회귀기 : KNeighborsRegressor()
model_regress = KNeighborsRegressor(n_neighbors=5)
model_regress.fit(X_train, y_train)

pred_test_regress = model_regress.predict(X_test)

print(r2_score(y_test,pred_test_regress))

# 하이퍼파라미터 종류 정리
# KNN분류기 : KNeighborsClassifier(n_neighbors=이웃 수, weights= "", p=2)
# weights = "uniform"(이웃마다 한표), "distance"(가까운 이웃에 가중치)
# p=1 (맨해튼 거리- 절댓값의 합) / p=2 (유클리드 거리- 제곱의 합의 제곱근 > 직선거리)