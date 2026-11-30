# -*- coding: utf-8 -*-
# 운동 칼로리 소모량 예측용 Streamlit 웹 애플리케이션

import joblib
import pandas as pd
import streamlit as st


# 웹 페이지의 기본 설정을 지정합니다.
st.set_page_config(
    page_title="운동 칼로리 소모량 예측",
    page_icon="🔥",
    layout="centered",
)


@st.cache_resource
def load_model():
    """model.joblib 파일을 한 번만 불러오도록 캐시하는 함수입니다."""
    return joblib.load("model.joblib")


# 학습 데이터(train.py)에서 사용한 입력 열 순서와 완전히 동일하게 둡니다.
FEATURE_NAMES = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "Duration",
    "Heart_Rate",
    "Body_Temp",
]


def make_input_row(gender, age, height, weight, duration, heart_rate, body_temp):
    """사용자 입력을 train.py의 입력 열 순서로 하나의 데이터프레임으로 만듭니다."""
    gender_number = 0 if gender == "male" else 1

    return pd.DataFrame(
        [[gender_number, age, height, weight, duration, heart_rate, body_temp]],
        columns=FEATURE_NAMES,
    )


st.title("운동 칼로리 소모량 예측")
st.write("운동 관련 정보를 입력하여 칼로리 소모량을 예측하거나 목표 달성 시간을 확인합니다.")

# 기능 A, 기능 B, 기능 C를 서로 다른 탭으로 구분합니다.
tab_a, tab_b, tab_c = st.tabs([
    "기능 A: 칼로리 예측",
    "기능 B: 목표 달성 시간",
    "기능 C: 운동 시간별 비교",
])


# ==========================================================
# 기능 A: 입력한 운동 시간에 대한 칼로리 소모량 예측
# ==========================================================
with tab_a:
    st.subheader("운동 시간별 칼로리 소모량 예측")

    # 입력값 범위는 학습 데이터 범위를 고려하여 설정했습니다.
    left_column, right_column = st.columns(2)

    with left_column:
        gender_a = st.selectbox(
            "성별",
            options=["male", "female"],
            key="gender_a",
            help="male은 0, female은 1로 변환하여 모델에 입력합니다.",
        )

        age_a = st.number_input(
            "나이 (세)",
            min_value=20,
            max_value=79,
            value=30,
            step=1,
            key="age_a",
        )

        height_a = st.number_input(
            "키 (cm)",
            min_value=123.0,
            max_value=222.0,
            value=170.0,
            step=0.1,
            key="height_a",
        )

        weight_a = st.number_input(
            "몸무게 (kg)",
            min_value=36.0,
            max_value=132.0,
            value=70.0,
            step=0.1,
            key="weight_a",
        )

    with right_column:
        duration_a = st.number_input(
            "운동 시간 (분)",
            min_value=1.0,
            max_value=30.0,
            value=20.0,
            step=1.0,
            key="duration_a",
        )

        heart_rate_a = st.number_input(
            "심박수 (bpm)",
            min_value=67.0,
            max_value=128.0,
            value=100.0,
            step=1.0,
            key="heart_rate_a",
        )

        body_temp_a = st.number_input(
            "체온 (°C)",
            min_value=37.1,
            max_value=41.5,
            value=39.5,
            step=0.1,
            key="body_temp_a",
        )

    # 예측하기 버튼을 누르면 입력값을 학습 시와 같은 순서의 표로 만듭니다.
    if st.button("예측하기", type="primary", use_container_width=True, key="predict_a"):
        input_data = make_input_row(
            gender_a,
            age_a,
            height_a,
            weight_a,
            duration_a,
            heart_rate_a,
            body_temp_a,
        )

        model = load_model()
        predicted_calories = float(model.predict(input_data)[0])

        # 예측값이 음수로 나오지 않도록 0 이상의 값으로 표시합니다.
        predicted_calories = max(0.0, predicted_calories)

        st.success("예측이 완료되었습니다.")
        st.metric(
            label="예상 칼로리 소모량",
            value=f"{predicted_calories:.2f} kcal",
        )


# ==========================================================
# 기능 B: 목표 칼로리를 달성하는 최소 운동 시간 계산
# ==========================================================
with tab_b:
    st.subheader("목표 칼로리 달성에 필요한 운동 시간")

    left_column, right_column = st.columns(2)

    with left_column:
        gender_b = st.selectbox(
            "성별",
            options=["male", "female"],
            key="gender_b",
            help="male은 0, female은 1로 변환하여 모델에 입력합니다.",
        )

        age_b = st.number_input(
            "나이 (세)",
            min_value=20,
            max_value=79,
            value=30,
            step=1,
            key="age_b",
        )

        height_b = st.number_input(
            "키 (cm)",
            min_value=123.0,
            max_value=222.0,
            value=170.0,
            step=0.1,
            key="height_b",
        )

        weight_b = st.number_input(
            "몸무게 (kg)",
            min_value=36.0,
            max_value=132.0,
            value=70.0,
            step=0.1,
            key="weight_b",
        )

    with right_column:
        heart_rate_b = st.number_input(
            "심박수 (bpm)",
            min_value=67.0,
            max_value=128.0,
            value=100.0,
            step=1.0,
            key="heart_rate_b",
        )

        body_temp_b = st.number_input(
            "체온 (°C)",
            min_value=37.1,
            max_value=41.5,
            value=39.5,
            step=0.1,
            key="body_temp_b",
        )

        target_calories = st.number_input(
            "목표 칼로리 (kcal)",
            min_value=1.0,
            max_value=2000.0,
            value=300.0,
            step=10.0,
            key="target_calories",
        )

    st.caption("※ 심박수와 체온은 운동 시간 동안 일정하다고 가정한 추정치입니다.")

    if st.button("필요 운동 시간 계산", type="primary", use_container_width=True, key="calculate_b"):
        # 1분부터 30분까지의 운동 시간을 각각 별도의 입력 행으로 구성합니다.
        duration_rows = []
        for duration in range(1, 31):
            duration_rows.append(
                make_input_row(
                    gender_b,
                    age_b,
                    height_b,
                    weight_b,
                    duration,
                    heart_rate_b,
                    body_temp_b,
                )
            )

        # 30개의 입력 행을 하나로 합친 후 한 번에 예측합니다.
        input_data = pd.concat(duration_rows, ignore_index=True)

        model = load_model()
        predicted_calories = model.predict(input_data)

        # 음수 예측값이 있으면 화면에는 0으로 표시되도록 보정합니다.
        predicted_calories = [max(0.0, float(value)) for value in predicted_calories]

        # 목표 칼로리 이상이 되는 첫 번째 시간을 찾습니다.
        minimum_duration = None
        calories_at_minimum = None

        for duration, calories in zip(range(1, 31), predicted_calories):
            if calories >= target_calories:
                minimum_duration = duration
                calories_at_minimum = calories
                break

        if minimum_duration is None:
            st.warning(
                "목표 달성이 불가능합니다. "
                "입력된 조건에서 30분 운동해도 목표 칼로리에 도달하지 못합니다."
            )
            st.metric(
                label="30분 운동 예상 소모량",
                value=f"{predicted_calories[-1]:.2f} kcal",
            )
        else:
            st.success("목표 칼로리 달성에 필요한 운동 시간을 찾았습니다.")
            st.metric(
                label="최소 운동 시간",
                value=f"약 {minimum_duration}분",
            )
            st.write(f"해당 시간의 예상 칼로리 소모량: **{calories_at_minimum:.2f} kcal**")


# ==========================================================
# 기능 C: 운동 시간 1~30분의 칼로리 소모량 비교
# ==========================================================
with tab_c:
    st.subheader("운동 시간별 칼로리 소모량 비교")

    left_column, right_column = st.columns(2)

    with left_column:
        gender_c = st.selectbox(
            "성별",
            options=["male", "female"],
            key="gender_c",
            help="male은 0, female은 1로 변환하여 모델에 입력합니다.",
        )

        age_c = st.number_input(
            "나이 (세)",
            min_value=20,
            max_value=79,
            value=30,
            step=1,
            key="age_c",
        )

        height_c = st.number_input(
            "키 (cm)",
            min_value=123.0,
            max_value=222.0,
            value=170.0,
            step=0.1,
            key="height_c",
        )

        weight_c = st.number_input(
            "몸무게 (kg)",
            min_value=36.0,
            max_value=132.0,
            value=70.0,
            step=0.1,
            key="weight_c",
        )

    with right_column:
        heart_rate_c = st.number_input(
            "심박수 (bpm)",
            min_value=67.0,
            max_value=128.0,
            value=100.0,
            step=1.0,
            key="heart_rate_c",
        )

        body_temp_c = st.number_input(
            "체온 (°C)",
            min_value=37.1,
            max_value=41.5,
            value=39.5,
            step=0.1,
            key="body_temp_c",
        )

    st.caption("※ 심박수와 체온은 운동 시간 동안 일정하다고 가정한 모델의 추정치입니다.")

    if st.button("운동 시간별 비교 보기", type="primary", use_container_width=True, key="compare_c"):
        # 1분부터 30분까지의 운동 시간을 모두 예측 입력 데이터로 만듭니다.
        duration_rows = []
        for duration in range(1, 31):
            duration_rows.append(
                make_input_row(
                    gender_c,
                    age_c,
                    height_c,
                    weight_c,
                    duration,
                    heart_rate_c,
                    body_temp_c,
                )
            )

        input_data = pd.concat(duration_rows, ignore_index=True)

        # 기존 모델을 이용해 운동 시간별 칼로리 소모량을 한 번에 예측합니다.
        model = load_model()
        predicted_calories = [
            max(0.0, float(value))
            for value in model.predict(input_data)
        ]

        # 선 그래프에 사용할 데이터프레임을 만듭니다.
        # Duration은 X축, Calories는 Y축으로 사용합니다.
        chart_data = pd.DataFrame({
            "운동 시간(분)": list(range(1, 31)),
            "예상 칼로리 소모량(kcal)": predicted_calories,
        })

        st.subheader("운동 시간과 예상 칼로리 소모량")
        st.line_chart(
            chart_data,
            x="운동 시간(분)",
            y="예상 칼로리 소모량(kcal)",
            use_container_width=True,
        )

        # 10분, 20분, 30분의 예측값을 별도의 카드로 표시합니다.
        metric_column_10, metric_column_20, metric_column_30 = st.columns(3)

        with metric_column_10:
            st.metric(
                label="10분 운동",
                value=f"{predicted_calories[9]:.2f} kcal",
            )

        with metric_column_20:
            st.metric(
                label="20분 운동",
                value=f"{predicted_calories[19]:.2f} kcal",
            )

        with metric_column_30:
            st.metric(
                label="30분 운동",
                value=f"{predicted_calories[29]:.2f} kcal",
            )
