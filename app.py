import tensorflow as tf
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pickle
import streamlit as st

model = tf.keras.models.load_model('model.h5', compile=False)

## load encoders and scaler
with open('label_encoder_gender.pkl','rb') as file:
    LE_gender = pickle.load(file)

with open('onehot_encoder_geography.pkl','rb') as file:
    OE_geo = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

## streamlit app
st.title('Customer Churn Prediction')

geography = st.selectbox('Geography', OE_geo.categories_[0])
gender = st.selectbox('Gender', LE_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_cred = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

input_data = pd.DataFrame({
    'CreditScore':[credit_score],
    ##'Geography':[OE_geo.transfor([geography])[0]],
    'Gender':[LE_gender.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[num_of_products],
    'HasCrCard':[has_cr_cred],
    'IsActiveMember':[is_active_member],
    'EstimatedSalary':[estimated_salary]
})

geo_encoded = OE_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded,columns=OE_geo.get_feature_names_out(['Geography']))

ip_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

ip_data_scaled = scaler.transform(ip_data)

pred = model.predict(ip_data_scaled)
pred_probab = pred[0][0]

st.write(f'Churn Prediction : {pred_probab:.2f}')

if pred_probab > 0.5 :
    st.write('the customer is likely to churn')
else:
    st.write('the customer is not likely to churn')