# -*- coding: utf-8 -*-
# 운동 정보와 칼로리 소모량을 이용해 Calories를 예측하는 회귀 모델 학습 코드

# 데이터 처리와 배열 연산에 필요한 라이브러리
import pandas as pd
import numpy as np

# 시각화를 위한 라이브러리
import matplotlib.pyplot as plt
import seaborn as sns

# 머신러닝 모델과 데이터 분리 도구
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 최종 모델을 파일로 저장하기 위한 라이브러리
import joblib


# =========================
# 1. 데이터 불러오기 및 병합
# =========================
print("=" * 60)
print("1. 데이터 불러오기 및 병합")
print("=" * 60)

# CSV 파일을 데이터프레임으로 읽어옵니다.
exercise = pd.read_csv("exercise.csv")
calories = pd.read_csv("calories.csv")

print("exercise.csv 크기:", exercise.shape)
print("calories.csv 크기:", calories.shape)

# 두 데이터프레임을 User_ID를 기준으로 내부 병합(inner merge)합니다.
# 기준이 되는 User_ID가 양쪽에 모두 존재하는 행만 남습니다.
data = exercise.merge(calories, on="User_ID", how="inner")

print("병합 후 데이터 크기:", data.shape)
print("병합에 사용된 공통 열: User_ID")
print("병합된 데이터 미리보기:")
print(data.head())


# =========================
# 2. 데이터 크기, 결측치, 중복, 기초 통계량 확인
# =========================
print("\n" + "=" * 60)
print("2. 데이터 품질 및 기초 통계량 확인")
print("=" * 60)

print("\n[병합 전 exercise.csv 크기]", exercise.shape)
print("[병합 전 calories.csv 크기]", calories.shape)
print("[병합 후 최종 데이터 크기]", data.shape)

print("\n[각 열의 결측치 개수]")
print(data.isnull().sum())
print("전체 결측치 개수:", int(data.isnull().sum().sum()))

print("\n[완전히 동일한 중복 행 개수]")
print("병합 전 exercise.csv 중복 행:", int(exercise.duplicated().sum()))
print("병합 전 calories.csv 중복 행:", int(calories.duplicated().sum()))
print("병합 후 전체 중복 행:", int(data.duplicated().sum()))

# 보통의 머신러닝 분석에서는 분석 목적에 맞는 중복 행을 제거합니다.
# 동일한 행이 여러 번 있으면 모델이 한 패턴을 과도하게 학습할 수 있습니다.
if data.duplicated().sum() > 0:
    data = data.drop_duplicates()
    print("중복 행 제거 후 데이터 크기:", data.shape)

print("\n[수치형 열의 기초 통계량]")
print(data.describe(include="number").T)


# =========================
# 3. 입력 변수와 예측 대상 설정
# =========================
print("\n" + "=" * 60)
print("3. 입력 변수와 예측 대상 설정")
print("=" * 60)

# Gender는 문자열이므로 머신러닝에서 사용할 수 있도록 숫자로 변환합니다.
# 요청된 규칙에 따라 male은 0, female은 1로 변환합니다.
# 공백이나 대소문자 차이가 있더라도 .strip().str.lower()로 정리한 뒤 변환합니다.
data["Gender"] = (
    data["Gender"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"male": 0, "female": 1})
)

# 변환되지 않은 성별 값이 남았는지 확인합니다.
# 남아 있다면 올바르지 않은 값이므로 학습을 시작하지 않고 오류를 발생시킵니다.
if data["Gender"].isnull().any():
    unknown_values = sorted(set(data["Gender"].dropna().astype(str)))
    raise ValueError(
        "Gender에는 male 또는 female만 있어야 합니다. "
        "알 수 없는 값이 포함되어 숫자로 변환할 수 없습니다."
    )

# Calories는 우리가 맞히고 싶은 결과(타깃 변수)입니다.
y = data["Calories"]

# User_ID는 개인 식별자이므로 예측에 도움이 되지 않아 입력 변수에서 제외합니다.
# 또한 Calories는 정답이므로 입력 변수에서도 제외하고 타깃으로만 사용합니다.
X = data.drop(columns=["User_ID", "Calories"])

# 실제 모델에 전달하기 직전에 모든 입력 열을 숫자형으로 강제 변환합니다.
# pd.to_numeric(errors="raise")는 숫으로 변환할 수 없는 문자열이 발견되면 즉시 오류를 냅니다.
X = X.apply(pd.to_numeric, errors="raise")

# 모델 학습에 문자형 열이 하나도 남지 않았는지 최종 확인합니다.
text_columns = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
if text_columns:
    raise TypeError(
        "모델 학습에 사용할 수 없는 문자형 입력 열이 남아 있습니다: "
        + ", ".join(text_columns)
    )

print("Gender 변환 규칙: male -> 0, female -> 1")
print("입력 변수(X):", X.columns.tolist())
print("입력 변수 자료형:")
print(X.dtypes)
print("예측 대상(y): Calories")
print("입력 변수 행렬 크기:", X.shape)
print("예측 대상 벡터 크기:", y.shape)


# =========================
# 4. 시각화
# =========================
print("\n" + "=" * 60)
print("4. 시각화 그래프 생성")
print("=" * 60)

# 한글 환경에서도 그래프 레이블이 잘 보이도록 한글 폰트를 설정합니다.
# macOS의 기본 한글 폰트 후보를 순서대로 적용하고, 없으면 기본 폰트를 사용합니다.
plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

# 4-1. 상관관계 히트맵
# 수치형 열만 골라 열 간의 상관계수를 계산합니다.
correlation_data = data.drop(columns=["User_ID"]).corr(numeric_only=True)

plt.figure(figsize=(10, 8))
sns.heatmap(
    correlation_data,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)
plt.title("변수 간 상관관계 히트맵")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()
print("상관관계 히트맵 저장 완료: correlation_heatmap.png")

# 4-2. 운동 시간(Duration)에 따른 칼로리 소모량(Calories) 산점도
plt.figure(figsize=(9, 6))
sns.scatterplot(data=data, x="Duration", y="Calories", alpha=0.55)
sns.regplot(data=data, x="Duration", y="Calories", scatter=False, color="red")
plt.title("운동 시간과 칼로리 소모량의 관계")
plt.xlabel("운동 시간(Duration, 분)")
plt.ylabel("칼로리 소모량(Calories)")
plt.tight_layout()
plt.savefig("duration_calories_scatter.png", dpi=300, bbox_inches="tight")
plt.close()
print("운동 시간-칼로리 산점도 저장 완료: duration_calories_scatter.png")


# =========================
# 5. 학습 데이터와 테스트 데이터 분리
# =========================
print("\n" + "=" * 60)
print("5. 학습 데이터와 테스트 데이터 분리")
print("=" * 60)

# 전체의 80%는 학습용, 나머지 20%는 테스트용으로 나눕니다.
# random_state=42는 실험을 항상 같은 방식으로 재현할 수 있게 합니다.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("학습 데이터 크기:", X_train.shape)
print("테스트 데이터 크기:", X_test.shape)
print("학습 데이터 비율:", round(len(X_train) / len(X) * 100, 2), "%")
print("테스트 데이터 비율:", round(len(X_test) / len(X) * 100, 2), "%")


# =========================
# 6. 세 모델을 GridSearchCV로 튜닝하고 비교
# =========================
print("\n" + "=" * 60)
print("6. GridSearchCV를 통한 하이퍼파라미터 튜닝")
print("=" * 60)

# 각 모델별로 시험해 볼 하이퍼파라미터 후보를 사전으로 정의합니다.
model_candidates = {
    "Linear Regression": {
        "model": LinearRegression(),
        "params": {
            "fit_intercept": [True, False]
        }
    },
    "Decision Tree Regressor": {
        "model": DecisionTreeRegressor(random_state=42),
        "params": {
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 5]
        }
    },
    "Random Forest Regressor": {
        "model": RandomForestRegressor(random_state=42),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5]
        }
    }
}

# 각 모델의 교차검증 결과를 저장할 딕셔너리입니다.
search_results = {}

for model_name, candidate in model_candidates.items():
    print("\n---", model_name, "튜닝 시작 ---")

    # cv=5: 학습 데이터 5개로 나누어 5번 검증합니다.
    # scoring='neg_root_mean_squared_error': RMSE가 작을수록 점수가 좋습니다.
    grid_search = GridSearchCV(
        estimator=candidate["model"],
        param_grid=candidate["params"],
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        return_train_score=False
    )

    # 학습 데이터에만 fit하여 교차검증과 하이퍼파라미터 선택을 수행합니다.
    grid_search.fit(X_train, y_train)

    # 결과를 저장합니다.
    search_results[model_name] = {
        "grid_search": grid_search,
        "best_model": grid_search.best_estimator_,
        "best_params": grid_search.best_params_,
        "best_cv_rmse": -grid_search.best_score_
    }

    print("최적 하이퍼파라미터:", grid_search.best_params_)
    print("교차검증 최적 평균 RMSE:", round(-grid_search.best_score_, 4))


# 교차검증 RMSE가 가장 작은 모델을 최종 최적 모델로 선택합니다.
best_model_name = min(search_results, key=lambda name: search_results[name]["best_cv_rmse"])
best_model = search_results[best_model_name]["best_model"]

print("\n교차검증 기준 최적 모델:", best_model_name)
print("최적 모델 하이퍼파라미터:", search_results[best_model_name]["best_params"])


# =========================
# 7. 테스트 데이터 성능 평가
# =========================
print("\n" + "=" * 60)
print("7. 테스트 데이터 최종 성능 평가")
print("=" * 60)

# 최적 모델로 테스트 데이터의 칼로리 소모량을 예측합니다.
y_pred = best_model.predict(X_test)

# R2, MAE, RMSE를 계산합니다.
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("모델:", best_model_name)
print("R2 (설명력):", round(r2, 4))
print("MAE (평균 절대 오차):", round(mae, 4))
print("RMSE (평균 제곱근 오차):", round(rmse, 4))

print("\n세 모델의 교차검증 결과 비교:")
for model_name, result in search_results.items():
    print(
        model_name,
        "| 최적 RMSE:", round(result["best_cv_rmse"], 4),
        "| 최적 파라미터:", result["best_params"]
    )


# =========================
# 8. 최종 모델 저장
# =========================
print("\n" + "=" * 60)
print("8. 최적 모델 저장")
print("=" * 60)

# 최적 모델을 joblib 형식으로 저장합니다.
joblib.dump(best_model, "model.joblib")
print("최적 모델 저장 완료: model.joblib")


# =========================
# 9. 실제값과 예측값 비교 그래프
# =========================
# 완벽한 예측이라면 모든 점이 y=x 대각선 위에 놓입니다.
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, alpha=0.55, edgecolors="none")

# 실제값과 예측값이 같은 위치를 나타내는 대각선 기준선입니다.
min_value = min(float(y_test.min()), float(np.min(y_pred)))
max_value = max(float(y_test.max()), float(np.max(y_pred)))
plt.plot([min_value, max_value], [min_value, max_value], "r--", linewidth=2, label="완벽 예측선")

plt.title("실제값과 예측값 비교")
plt.xlabel("실제 칼로리 소모량")
plt.ylabel("예측 칼로리 소모량")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.close()
print("실제값-예측값 비교 그래프 저장 완료: actual_vs_predicted.png")

print("\n모든 처리가 완료되었습니다.")
