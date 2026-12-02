import streamlit as st
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

from preprocessing import predict

@st.cache_resource
def load_models():
    model_path = Path(__file__).resolve().parent / "car_price_model.pickle"

    with open(model_path, "rb") as f:
        return pickle.load(f)


models = load_models()
model = models["model"]
encoder = models["encoder"]

st.title("Прогнозирование цены автомобиля")

tab_names = ["Прогноз", "EDA", "Коэффициенты"]
prediction, eda, coeffs = st.tabs(tab_names)

# Получаем допустимые категории из encoder
categories = dict(zip(
    models["cat_features"],
    encoder.categories_
))

prediction.header("Характеристики автомобиля")

year = prediction.selectbox(
    "Год выпуска", range(1990, 2025)
)

brand = prediction.selectbox(
    "Марка", categories["brand"]
)

km_driven = prediction.number_input(
    "Пробег, км", min_value=0
)

mileage = prediction.number_input(
    "Экономичность топлива, км/л", min_value=0.0
)

power = prediction.number_input(
    "Мощность, л. с.", min_value=0.0
)

engine = prediction.number_input(
    "Объём двигателя, см³", min_value=0
)

torque = prediction.number_input(
    "Крутящий момент, Нм", min_value=0.0
)

torque_rpm = prediction.number_input(
    "Обороты максимального момента", min_value=0
)

fuel = prediction.selectbox(
    "Топливо", categories["fuel"]
)

transmission = prediction.selectbox(
    "Коробка передач", categories["transmission"]
)

seller_type = prediction.selectbox(
    "Тип продавца", categories["seller_type"]
)

owner = prediction.selectbox(
    "Количество владельцев", categories["owner"]
)

seats = prediction.selectbox(
    "Количество мест", categories["seats"]
)

if prediction.button("Рассчитать стоимость"):

    X = pd.DataFrame({
        "year": [year],
        "name": [brand],
        "km_driven": [km_driven],
        "mileage": [mileage],
        "max_power": [power],
        "engine": [engine],
        "torque": [f"{torque}Nm@ {torque_rpm}rpm"],
        "fuel": [fuel],
        "transmission": [transmission],
        "seller_type": [seller_type],
        "owner": [owner],
        "seats": [seats]
    })

    result = predict(X, models)

    prediction.metric(
        "Стоимость автомобиля",
        f"{result[0]:,.0f}"
    )


eda.header("Исследовательский анализ данных")

coeffs.header("Интерпретация модели")