import pickle
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import predict

BASE_DIR = Path(__file__).resolve().parent
DATA_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'

@st.cache_resource
def load_models():
    with (BASE_DIR / 'car_price_model.pickle').open('rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    with urlopen(DATA_URL, timeout=10) as source:
        df = pd.read_csv(source)
    df = df.drop_duplicates(subset=df.columns.drop('selling_price')).copy()
    df['max_power'] = pd.to_numeric(df['max_power'].str.split().str[0], errors='coerce')
    return df

st.set_page_config(page_title='Прогноз цены автомобиля')
st.title('Прогнозирование цены автомобиля')
section = st.radio('Раздел', ['Прогноз', 'EDA', 'Коэффициенты'], horizontal=True)

if section != 'EDA':
    try:
        models = load_models()
    except FileNotFoundError:
        st.error('Поместите car_price_model.pickle рядом с app.py.')
        st.stop()
    except (ImportError, AttributeError, ValueError, pickle.UnpicklingError, EOFError) as exc:
        st.error(f'Не удалось загрузить модель. Проверьте зависимости и файл модели. {exc}')
        st.stop()

if section == 'Прогноз':
    encoder = models['encoder']
    medians = models['medians']
    categories = dict(zip(models['cat_features'], encoder.categories_))
    st.header('Характеристики автомобиля')
    st.caption('Модель обучена на исторических данных; результат — оценка цены в индийских рупиях (INR).')
    with st.form('car_features'):
        year = st.selectbox('Год выпуска', range(1983, 2021), index=31)
        brand = st.selectbox('Марка', categories['brand'])
        km_driven = st.number_input('Пробег, км', min_value=0, value=70000)
        mileage = st.number_input('Экономичность топлива, км/л (км/кг для газового топлива)', min_value=0.1, value=max(0.1, float(medians['mileage'])))
        power = st.number_input('Мощность, л. с.', min_value=0.1, value=max(0.1, float(medians['max_power'])))
        engine = st.number_input('Объём двигателя, см³', min_value=1, value=max(1, int(medians['engine'])))
        torque = st.number_input('Крутящий момент, Нм', min_value=0.1, value=max(0.1, float(medians['torque'])))
        torque_rpm = st.number_input('Обороты максимального момента', min_value=1, value=max(1, int(medians['max_torque_rpm'])))
        fuel = st.selectbox('Топливо', categories['fuel'])
        transmission = st.selectbox('Коробка передач', categories['transmission'])
        seller_type = st.selectbox('Тип продавца', categories['seller_type'])
        owner = st.selectbox('История владения', categories['owner'])
        seats = st.selectbox('Количество мест', categories['seats'], index=list(categories['seats']).index(5) if 5 in categories['seats'] else 0)

        submitted = st.form_submit_button('Рассчитать стоимость')

    if submitted:
        X = pd.DataFrame({
            'year': [year], 'name': [brand], 'km_driven': [km_driven],
            'mileage': [mileage], 'max_power': [power], 'engine': [engine],
            'torque': [f'{torque}Nm@ {torque_rpm}rpm'], 'fuel': [fuel],
            'transmission': [transmission], 'seller_type': [seller_type],
            'owner': [owner], 'seats': [seats]
        })
        result = predict(X, models)
        st.metric('Стоимость автомобиля', f'{result[0]:,.0f} ₹')
        if result[0] <= 0:
            st.warning('Модель вернула неположительную цену. Проверьте параметры автомобиля.')

elif section == 'EDA':
    st.header('Исследовательский анализ данных')
    try:
        df = load_data()
    except (OSError, ValueError) as exc:
        st.error(f'Не удалось загрузить данные EDA: {exc}')
    else:
        st.caption('Тренировочная выборка после удаления повторных объектов; графики не используют тестовые данные.')
        st.subheader('Распределение цены')
        counts, edges = np.histogram(df['selling_price'], bins=40)
        histogram = pd.DataFrame({'price': (edges[:-1] + edges[1:]) / 2, 'count': counts})
        st.bar_chart(histogram, x='price', y='count', x_label='Цена, INR', y_label='Число автомобилей')
        st.subheader('Цена и год выпуска')
        st.scatter_chart(df, x='year', y='selling_price')
        st.subheader('Цена и мощность')
        st.scatter_chart(df.dropna(subset=['max_power']), x='max_power', y='selling_price')

else:
    model = models['model']
    st.header('Интерпретация модели')
    # При обучении числовые признаки получили строковые имена «0», «1», ...
    numeric_names = dict(enumerate(models['num_features']))
    names = [numeric_names.get(int(x), x) if str(x).isdigit() else x for x in models['feature_names']]
    weights = pd.DataFrame({'feature': names, 'coefficient': np.asarray(model.coef_).ravel()})
    weights['abs_weight'] = weights['coefficient'].abs()
    weights = weights.sort_values('abs_weight', ascending=False)
    top = st.slider('Количество отображаемых признаков', 1, len(weights), min(20, len(weights)))
    st.bar_chart(
        weights.head(top), x='coefficient', y='feature', horizontal=True,
        x_label='Коэффициент, INR', y_label='Признак',
        sort='-abs_weight',
    )
    st.dataframe(weights[['feature', 'coefficient']], hide_index=True)
    st.caption('Знак коэффициента отражает направление условного вклада. Числовые признаки стандартизованы, OHE — нет; их абсолютные веса не полностью сопоставимы.')
