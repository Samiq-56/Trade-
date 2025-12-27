import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Set Page Layout
st.set_page_config(page_title="ADANIPORTS Analysis", layout="wide")

# Helper function to load model artifacts
def load_artifacts():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('label_encoder.pkl', 'rb') as f:
        le = pickle.load(f)
    return model, scaler, le

# Load Dataset
@st.cache_data
def load_data():
    data = pd.read_csv('ADANIPORTS.csv')
    data['Date'] = pd.to_datetime(data['Date'])
    return data

df = load_data()

# Navigation Sidebar
st.sidebar.title("Project Sections")
selection = st.sidebar.radio("Go to", ["Introduction", "EDA Section", "Model Section", "Conclusion"])

# --- SECTION 1: INTRODUCTION ---
if selection == "Introduction":
    st.title("🚢 ADANIPORTS Stock Market Analysis")
    st.write("---")
    
    st.header("Project Overview")
    st.write("""
    This project focuses on the historical stock performance of **ADANIPORTS** (Adani Ports and Special Economic Zone Limited). 
    The primary goal is to perform a comprehensive Exploratory Data Analysis (EDA) and develop a Machine Learning 
    solution to predict the daily 'Close' price based on intra-day trading indicators.
    """)
    
    st.subheader("Project Goals:")
    st.markdown("""
    - **Analyze Trends:** Understand how stock prices have evolved since 2007.
    - **Visual Insights:** Identify correlations between volume, turnover, and price.
    - **Predictive Modeling:** Build a Random Forest model for real-time price prediction.
    """)

# --- SECTION 2: EDA SECTION ---
elif selection == "EDA Section":
    st.title("📊 Exploratory Data Analysis")
    st.write("Detailed insights into ADANIPORTS market behavior.")

    # Show raw data
    if st.checkbox("Show Raw Data Table"):
        st.dataframe(df.tail(10))

    # Analysis 1 & 2: Basic Trends & Correlation
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Price Trend & Moving Averages")
        # Pre-calculating MAs for the plot
        df['MA50'] = df['Close'].rolling(window=50).mean()
        df['MA200'] = df['Close'].rolling(window=200).mean()
        
        fig1, ax1 = plt.subplots()
        ax1.plot(df['Date'], df['Close'], label='Close Price', alpha=0.5)
        ax1.plot(df['Date'], df['MA50'], label='50-Day MA', color='orange')
        ax1.plot(df['Date'], df['MA200'], label='200-Day MA', color='green')
        ax1.legend()
        st.pyplot(fig1)
        st.info("Analysis: Moving Average crossovers (Golden/Death Cross) help identify long-term trends.")

    with col2:
        st.subheader("2. Correlation Heatmap")
        fig2, ax2 = plt.subplots(figsize=(10, 8)) 
        numeric_df = df.select_dtypes(include=[np.number])
        sns.heatmap(numeric_df.corr(), 
                    annot=True, 
                    fmt='.2f', 
                    cmap='YlGnBu', 
                    annot_kws={"size": 10},
                    ax=ax2)
        
        st.pyplot(fig2)
        st.info("Analysis: VWAP and Close price show nearly 1.0 correlation, indicating high trading efficiency.")
    st.write("---")
    
    # Analysis 3 & 4: Distributions
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("3. Daily Returns (Volatility)")
        df['Returns'] = df['Close'].pct_change()
        fig3, ax3 = plt.subplots()
        sns.histplot(df['Returns'].dropna(), bins=100, color='purple', kde=True, ax=ax3)
        ax3.set_title("Distribution of Daily Returns")
        st.pyplot(fig3)
        st.info("Analysis: Most daily returns are centered around 0%, indicating a stable but risky equity.")

    with col4:
        st.subheader("4. Volume vs. Turnover Scatter")
        fig4, ax4 = plt.subplots()
        sns.scatterplot(data=df, x='Volume', y='Turnover', hue='Series', alpha=0.5, ax=ax4)
        st.pyplot(fig4)
        st.info("Analysis: Linear relationship confirms that turnover is directly driven by sheer volume.")

    st.write("---")

    # Analysis 5 & 6: Market Spreads & Seasonality
    col5, col6 = st.columns(2)
    with col5:
        st.subheader("5. Daily High-Low Spread")
        df['HL_Spread'] = df['High'] - df['Low']
        fig5, ax5 = plt.subplots()
        ax5.fill_between(df['Date'], df['HL_Spread'], color="skyblue", alpha=0.4)
        ax5.plot(df['Date'], df['HL_Spread'], color="Slateblue", alpha=0.6)
        ax5.set_ylabel("Spread (High - Low)")
        st.pyplot(fig5)
        st.info("Analysis: Spikes in the spread indicate periods of high market uncertainty/volatility.")

    with col6:
        st.subheader("6. Yearly Average Closing Price")
        # Extracting year for aggregation
        df['Year'] = df['Date'].dt.year
        yearly_avg = df.groupby('Year')['Close'].mean().reset_index()
        fig6, ax6 = plt.subplots()
        sns.barplot(data=yearly_avg, x='Year', y='Close', palette='viridis', ax=ax6)
        plt.xticks(rotation=45)
        st.pyplot(fig6)
        st.info("Analysis: Bar chart shows the steady year-on-year growth of the Adani Ports valuation.")

    # Analysis 7: Missing Value Analysis (As requested in requirements)
    st.write("---")
    st.subheader("7. Data Completeness (Missing Value Check)")
    fig7, ax7 = plt.subplots(figsize=(10, 2))
    sns.heatmap(df.isnull().T, cbar=False, xticklabels=False, cmap='viridis', ax=ax7)
    st.pyplot(fig7)
    st.write("Yellow lines indicate missing data (primarily found in the 'Trades' column for older records).")

# --- SECTION 3: MODEL SECTION ---
elif selection == "Model Section":
    st.title("🤖 Machine Learning Model")
    st.write("We used a **Random Forest Regressor** to predict the Closing Price.")
    
    # Show Metrics
    st.subheader("Model Performance")
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("MAE", "3.50")
    m_col2.metric("RMSE", "7.35")
    m_col3.metric("R² Score", "0.9986")
    
    st.write("---")
    
    st.subheader("Make a Real-Time Prediction")
    try:
        model, scaler, le = load_artifacts()
        
        # User Input Form
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                symbol = st.selectbox("Symbol", le.classes_)
                open_p = st.number_input("Open Price", value=float(df['Open'].iloc[-1]))
                high_p = st.number_input("High Price", value=float(df['High'].iloc[-1]))
            with c2:
                low_p = st.number_input("Low Price", value=float(df['Low'].iloc[-1]))
                volume = st.number_input("Volume", value=int(df['Volume'].iloc[-1]))
                prev_close = st.number_input("Previous Close", value=float(df['Prev Close'].iloc[-1]))
            
            submit = st.form_submit_button("Predict Closing Price")
            
        if submit:
            symbol_enc = le.transform([symbol])[0]
            features = np.array([[open_p, high_p, low_p, volume, prev_close, symbol_enc]])
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)
            
            st.success(f"### Predicted Closing Price: ₹{prediction[0]:.2f}")
            st.balloons()
            
    except Exception as e:
        st.warning("Model files not found. Please run the model notebook first.")

# --- SECTION 4: CONCLUSION ---
elif selection == "Conclusion":
    st.title("🏁 Conclusion")
    st.write("""
    ### Key Takeaways:
    1. **Data Quality:** The ADANIPORTS dataset is highly reliable with very few missing values in core price columns.
    2. **Market Indicators:** High trading volumes and the 52-week price range are crucial for predicting stock movement.
    3. **Model Accuracy:** The Random Forest Regressor proved to be extremely accurate with a **99.8% R² score**, meaning it captures almost all the variance in the stock price.
    4. **Interactive Dashboard:** Using Streamlit, we've created a tool that can assist traders in making data-driven decisions.
    """)