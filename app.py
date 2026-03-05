import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# Page config
st.set_page_config(
    page_title="Delhi NCR Rain Predictor",
    page_icon="🌧️",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    model = joblib.load("rain_classifier_model.pkl")
    features = joblib.load("model_features.pkl")
    return model, features

try:
    model, feature_names = load_model()
    model_loaded = True
except:
    model_loaded = False
    st.error("Model files not found! Make sure rain_classifier_model.pkl and model_features.pkl are in the same folder.")

# Title and description
st.title("Delhi NCR Rain Prediction System")
st.markdown("**Predicting Tomorrow's Weather Using Machine Learning**")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("Model Information")
    st.metric("Accuracy", "86.19%")
    st.metric("F1-Score", "81.64%")
    st.metric("ROC-AUC", "92.47%")
    
    st.markdown("---")
    st.subheader("About")
    st.info("""
    This model predicts rain for tomorrow in Delhi NCR region based on today's weather conditions.
    
    **Data:** 2014-2024 (10 years)
    **Cities:** Delhi, Noida, Ghaziabad, Gurugram, Faridabad
    **Model:** Random Forest Classifier
    """)

# Main content
tab1, tab2, tab3 = st.tabs(["Prediction", "Model Insights", "How It Works"])

with tab1:
    st.header("Enter Today's Weather Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        temp_min = st.number_input(
            "Minimum Temperature (°C)",
            min_value=-10.0,
            max_value=50.0,
            value=24.1,
            step=0.1,
            help="Today's minimum temperature"
        )
        
        temp_max = st.number_input(
            "Maximum Temperature (°C)",
            min_value=-10.0,
            max_value=50.0,
            value=31.2,
            step=0.1,
            help="Today's maximum temperature"
        )
        
        rain_today = st.number_input(
            "Rainfall Today (mm)",
            min_value=0.0,
            max_value=500.0,
            value=5.0,
            step=0.1,
            help="Total rainfall received today"
        )
    
    with col2:
        humidity = st.slider(
            "Average Humidity (%)",
            min_value=0,
            max_value=100,
            value=78,
            help="Today's average relative humidity"
        )
        
        precip_hours = st.number_input(
            "Precipitation Hours",
            min_value=0.0,
            max_value=24.0,
            value=3.0,
            step=0.5,
            help="Hours of precipitation today"
        )
        
        wind_speed = st.number_input(
            "Max Wind Speed (km/h)",
            min_value=0.0,
            max_value=150.0,
            value=14.0,
            step=0.5,
            help="Today's maximum wind speed"
        )
    
    st.markdown("---")
    
    if st.button("Predict Tomorrow's Weather", type="primary", use_container_width=True):
        if model_loaded:
            # Prepare input data
            input_data = {
                'temperature_2m_min': temp_min,
                'rain_sum': rain_today,
                'temperature_2m_max': temp_max,
                'relative_humidity_2m_mean': humidity,
                'precipitation_hours': precip_hours,
                'wind_speed_10m_max': wind_speed
            }
            
            df = pd.DataFrame([input_data])[feature_names]
            
            # Make prediction
            prediction = model.predict(df)[0]
            probability = model.predict_proba(df)[0, 1]
            
            # Display results
            st.markdown("---")
            st.header("Prediction Results")
            
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                if prediction == 1:
                    st.success("### RAIN EXPECTED TOMORROW")
                else:
                    st.info("### NO RAIN EXPECTED TOMORROW")
            
            with col2:
                st.metric("Rain Probability", f"{probability:.1%}")
            
            with col3:
                if probability > 0.8 or probability < 0.2:
                    confidence = "High"
                    color = "green"
                elif probability > 0.65 or probability < 0.35:
                    confidence = "Medium"
                    color = "orange"
                else:
                    confidence = "Low"
                    color = "red"
                st.metric("Confidence", confidence)
            
            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = probability * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Rain Probability", 'font': {'size': 24}},
                delta = {'reference': 50, 'increasing': {'color': "blue"}},
                gauge = {
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "darkblue"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 30], 'color': 'lightgreen'},
                        {'range': [30, 70], 'color': 'lightyellow'},
                        {'range': [70, 100], 'color': 'lightcoral'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Input summary
            with st.expander("Input Summary"):
                input_df = pd.DataFrame([input_data]).T
                input_df.columns = ['Value']
                st.dataframe(input_df, use_container_width=True)
        else:
            st.error("Model not loaded. Please check model files.")

with tab2:
    st.header("Model Performance Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Performance Metrics")
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Score': [0.8619, 0.8203, 0.8125, 0.8164, 0.9247]
        })
        
        fig = px.bar(
            metrics_df, 
            x='Metric', 
            y='Score',
            color='Score',
            color_continuous_scale='Blues',
            text='Score'
        )
        fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Feature Importance")
        importance_df = pd.DataFrame({
            'Feature': ['Min Temp', 'Rain Today', 'Max Temp', 'Humidity', 'Precip Hours', 'Wind Speed'],
            'Importance': [0.289, 0.235, 0.198, 0.145, 0.089, 0.044]
        })
        
        fig = px.bar(
            importance_df,
            y='Feature',
            x='Importance',
            orientation='h',
            color='Importance',
            color_continuous_scale='Reds'
        )
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Model Comparison")
    comparison_df = pd.DataFrame({
        'Model': ['Random Forest', 'XGBoost', 'LightGBM', 'Logistic Reg'],
        'Accuracy': [0.8619, 0.8593, 0.8565, 0.8234],
        'F1-Score': [0.8164, 0.8134, 0.8105, 0.7698],
        'ROC-AUC': [0.9247, 0.9235, 0.9221, 0.9005]
    })
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

with tab3:
    st.header("How Does It Work?")
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Methodology")
        st.markdown("""
        **1. Data Collection**
        - 10 years of daily weather data (2014-2024)
        - 6 cities in Delhi NCR region
        - 24,107 data points
        
        **2. Feature Engineering**
        - Selected top 6 most important features
        - Used Random Forest feature importance
        - Removed multicollinearity
        
        **3. Model Training**
        - Algorithm: Random Forest Classifier
        - Trees: 300 estimators
        - Handled class imbalance (65:35 ratio)
        - Cross-validation: 5-fold
        
        **4. Model Selection**
        - Tested 4 algorithms
        - Random Forest won with highest F1-score
        - Validated on temporal split (2023-2024)
        """)
    
    with col2:
        st.subheader("Dataset Info")
        st.metric("Total Records", "24,107")
        st.metric("Time Period", "2014-2024")
        st.metric("Cities Covered", "6")
        st.metric("Features Used", "6")
        
        st.markdown("---")
        st.subheader("Key Features")
        features = [
            "Temperature (Min/Max)",
            "Rainfall Amount",
            "Humidity",
            "Precipitation Duration",
            "Wind Speed"
        ]
        for f in features:
            st.markdown(f"- {f}")
    
    st.markdown("---")
    st.subheader("Limitations")
    st.warning("""
    - Trained on Delhi NCR data only
    - Predicts binary outcome (rain/no rain), not amount
    - Requires all 6 weather parameters
    - May not perform well on extreme weather outside training data
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Machine Learning Project | Delhi NCR Rain Prediction</p>
    <p>Built with Random Forest Classifier • 86.19% Accuracy • 92.47% ROC-AUC</p>
</div>
""", unsafe_allow_html=True)