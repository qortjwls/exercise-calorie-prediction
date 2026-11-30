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


st.title("운동 칼로리 소모량 예측")
st.write("운동 관련 정보를 입력하면 예상 칼로리 소모량을 예측합니다.")

# 입력값 범위는 일반적인 학습 데이터 범위를 고려하여 설정했습니다.
# 사용자가 보기에 깔끔하도록 입력 항목을 두 열로 나눕니다.
left_column, right_column = st.columns(2)

with left_column:
    gender_label = st.selectbox(
        "성별",
        options=["male", "female"],
        help="male은 0, female은 1로 변환하여 모델에 입력합니다.",
    )

    age = st.number_input(
        "나이 (세)",
        min_value=20,
        max_value=79,
        value=30,
        step=1,
    )

    height = st.number_input(
        "키 (cm)",
        min_value=123.0,
        max_value=222.0,
        value=170.0,
        step=0.1,
    )

    weight = st.number_input(
        "몸무게 (kg)",
        min_value=36.0,
        max_value=132.0,
        value=70.0,
        step=0.1,
    )

with right_column:
    duration = st.number_input(
        "운동 시간 (분)",
        min_value=1.0,
        max_value=30.0,
        value=20.0,
        step=1.0,
    )

    heart_rate = st.number_input(
        "심박수 (bpm)",
        min_value=67.0,
        max_value=128.0,
        value=100.0,
        step=1.0,
    )

    body_temp = st.number_input(
        "체온 (°C)",
        min_value=37.1,
        max_value=41.5,
        value=39.5,
        step=0.1,
    )


# 예측하기 버튼을 누르면 입력값을 학습 시와 같은 순서의 표로 만듭니다.
if st.button("예측하기", type="primary", use_container_width=True):
    # male은 0, female은 1로 변환합니다.
    gender_number = 0 if gender_label == "male" else 1

    # 모델에 전달할 입력 데이터를 train.py와 같은 열 이름 및 순서로 구성합니다.
    input_data = pd.DataFrame(
        [[
            gender_number,
            age,
            height,
            weight,
            duration,
            heart_rate,
            body_temp,
        ]],
        columns=FEATURE_NAMES,
    )

    # 기존에 학습해 저장한 최적 모델을 불러옵니다.
    model = load_model()

    # 입력값을 이용해 칼로리 소무량을 예측합니다.
    predicted_calories = float(model.predict(input_data)[0])

    # 예측값이 음수로 나오지 않도록 0 이상의 값으로 표시합니다.
    predicted_calories = max(0.0, predicted_calories)

    st.success("예측이 완료되었습니다.")
    st.metric(
        label="예상 칼로리 소모량",
        value=f"{predicted_calories:.2f} kcal",
    )
