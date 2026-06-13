import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 1. Set Page Configuration & Title
st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject Custom CSS for an Attractive, Modern Look
st.markdown("""
<style>
    .main-title {
        font-size: 3rem;
        color: #1E3A8A;
        font-weight: 800;
        text-align: center;
        margin-bottom: 10px;
    }
    .subtitle {
        font-size: 1.2rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 40px;
    }
    .welcome-card {
        background-color: #F3F4F6;
        padding: 35px;
        border-radius: 15px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.05);
        text-align: center;
        margin: auto;
        max-width: 750px;
    }
    .prediction-box {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: white;
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
        box-shadow: 0 10px 20px -5px rgba(37, 99, 235, 0.4);
        margin-top: 20px;
    }
    .prediction-value {
        font-size: 3.8rem;
        font-weight: 900;
        margin-top: 10px;
    }
</style>
""", unsafe_html=True)

# 3. Load, Clean Outliers, and Train Models (Cached for Performance)
@st.cache_resource
def load_and_train_pipelines():
    # Read raw data
    df = pd.read_csv('student_study_hour_dataset.csv')
    
    # Preprocess & filter records to drop missing values and explicit dataset errors
    df = df.dropna(subset=['Course', 'Study_Hours', 'Sleep_Hours', 'Attendance_Percentage', 'Screen_Time_Hours', 'Marks'])
    df = df[(df['Age'] >= 15) & (df['Age'] <= 35)]
    df = df[(df['Study_Hours'] >= 0) & (df['Study_Hours'] <= 24)]
    df = df[(df['Sleep_Hours'] >= 0) & (df['Sleep_Hours'] <= 24)]
    df = df[(df['Attendance_Percentage'] >= 0) & (df['Attendance_Percentage'] <= 100)]
    df = df[(df['Screen_Time_Hours'] >= 0) & (df['Screen_Time_Hours'] <= 24)]
    df = df[(df['Marks'] >= 0) & (df['Marks'] <= 100)]
    
    features = ['Course', 'Study_Hours', 'Sleep_Hours', 'Attendance_Percentage', 'Screen_Time_Hours']
    X = df[features]
    y = df['Marks']
    
    # Construct preprocessing transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['Course']),
            ('num', StandardScaler(), ['Study_Hours', 'Sleep_Hours', 'Attendance_Percentage', 'Screen_Time_Hours'])
        ])
    
    # Form separate pipelines to prevent data leakage during scaling/encoding
    lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', LinearRegression())])
    knn_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', KNeighborsRegressor(n_neighbors=5))])
    
    # Fit models
    lr_pipeline.fit(X, y)
    knn_pipeline.fit(X, y)
    
    # Grab distinct clean courses for input select boxes
    courses = sorted(df['Course'].unique().tolist())
    
    return lr_pipeline, knn_pipeline, courses

# Safety fallback block if file reading fails
try:
    lr_model, knn_model, course_list = load_and_train_pipelines()
except Exception as e:
    st.error(f"⚠️ Error locating file. Check that 'student_study_hour_dataset.csv' is saved alongside app.py. Details: {e}")
    course_list = ['BCom', 'BBA', 'BCA', 'BA English', 'BSc CS', 'BTech']

# 4. Initialize Multi-Page View Controller via State Management
if 'page' not in st.session_state:
    st.session_state.page = 'welcome'

def navigate_to(page_name):
    st.session_state.page = page_name

# =========================================================
# PAGE A: WELCOME LANDING SCREEN
# =========================================================
if st.session_state.page == 'welcome':
    st.markdown("<div style='height: 60px;'></div>", unsafe_html=True)
    st.markdown("<div class='main-title'>🎓 Student Performance Predictor</div>", unsafe_html=True)
    st.markdown("<div class='subtitle'>Leveraging Predictive Analytics to Forecast Academic Outcomes</div>", unsafe_html=True)
    
    st.markdown("""
    <div class='welcome-card'>
        <h3 style='color: #1E3A8A;'>Welcome to the Smart Prediction Portal! 🚀</h3>
        <p style='color: #4B5563; font-size: 1.1rem; line-height: 1.7; text-align: justify; margin-top: 15px;'>
            This advanced analytics dashboard evaluates key performance metrics and daily routines—such as study intervals, 
            sleep trends, attendance percentages, and digital consumption. By processing data with 
            <b>Linear Regression</b> and <b>K-Nearest Neighbors (KNN)</b> models, it projects expected exam results instantly.
        </p>
        <p style='font-weight: 700; margin-top: 25px; color: #2563EB;'>Click the button below to initialize models and input metrics.</p>
    </div>
    """, unsafe_html=True)
    
    st.markdown("<div style='text-align: center; margin-top: 35px;'>", unsafe_html=True)
    if st.button("🚀 Go to Dashboard", type="primary"):
        navigate_to('dashboard')
        st.sidebar.markdown("") # Force update side bar initialization
        st.rerun()
    st.markdown("</div>", unsafe_html=True)

# =========================================================
# PAGE B: PREDICTIONS INTERACTIVE DASHBOARD
# =========================================================
elif st.session_state.page == 'dashboard':
    # Sidebar control center
    with st.sidebar:
        st.markdown("### 🛠️ Navigation")
        if st.button("⬅️ Return to Welcome Screen", use_container_width=True):
            navigate_to('welcome')
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 🤖 Model Algorithm")
        model_choice = st.radio(
            "Select Pipeline Engine:",
            ["Linear Regression", "K-Nearest Neighbors (KNN)"]
        )
        st.markdown("---")
        st.caption("Designed with Streamlit & Scikit-Learn Ecosystem")

    # Main Dashboard layout headers
    st.markdown("<div class='main-title' style='text-align: left; font-size: 2.3rem; color: #1E3A8A;'>📊 Predictive Dashboard</div>", unsafe_html=True)
    st.markdown("Adjust lifestyle and routine variables below to evaluate targeted exam grades.")
    st.markdown("---")
    
    # Left and Right Split column grids
    col_input, col_result = st.columns([1.8, 1.2], gap="large")
    
    with col_input:
        st.markdown("#### 📝 Step 1: Input Student Profiles")
        
        selected_course = st.selectbox("🎯 Academic Stream / Course:", course_list)
        
        study_hours = st.slider("📚 Daily Targeted Study (Hours):", min_value=0.0, max_value=16.0, value=5.0, step=0.5)
        
        sleep_hours = st.slider("🛌 Average Sleep Routine (Hours):", min_value=3.0, max_value=12.0, value=7.5, step=0.5)
        
        attendance_pct = st.slider("📉 Expected Class Attendance (%):", min_value=0, max_value=100, value=85, step=1)
        
        screen_time = st.slider("📱 Entertainment Screen Time (Hours):", min_value=0.0, max_value=16.0, value=3.0, step=0.5)
        
    with col_result:
        st.markdown("#### 🎯 Step 2: Live Inference Prediction")
        
        # Build query record dataframe matching expected format
        input_record = pd.DataFrame([{
            'Course': selected_course,
            'Study_Hours': study_hours,
            'Sleep_Hours': sleep_hours,
            'Attendance_Percentage': float(attendance_pct),
            'Screen_Time_Hours': screen_time
        }])
        
        # Select active pipeline
        if model_choice == "Linear Regression":
            raw_prediction = lr_model.predict(input_record)[0]
            engine_label = "Linear Regression"
        else:
            raw_prediction = knn_model.predict(input_record)[0]
            engine_label = "K-Nearest Neighbors"
            
        # Constrain boundary logic between [0, 100]
        final_score = max(0.0, min(100.0, raw_prediction))
        
        # Display Prediction Cards
        st.markdown(f"""
        <div class='prediction-box'>
            <div>Estimated Mark Projection ({engine_label})</div>
            <div class='prediction-value'>{final_score:.2f}%</div>
        </div>
        """, unsafe_html=True)
        
        st.markdown("<br>", unsafe_html=True)
        
        # Performance Indicators Context Cards
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            ratio = study_hours / (screen_time + 0.1)
            st.metric(label="Productivity Ratio", value=f"{ratio:.1f}x", delta="Study vs Screen")
        with metric_col2:
            status = "Sufficient" if attendance_pct >= 75 else "Shortage Risk"
            st.metric(label="Attendance Status", value=status, delta=f"{attendance_pct}%")
            
        # Contextual Student Recommendations
        st.markdown("#### 💡 Tailored Action Insight:")
        if final_score < 50:
            st.error("⚠️ **Risk Assessment:** Immediate changes needed! Reallocate entertainment screen time to focus hours and raise attendance above 75% to hit passing performance.")
        elif final_score < 78:
            st.warning("📈 **Optimization Potential:** Solid base structure. Adding an extra 45 minutes of targeted study per day can bump scores into high-honors tiers.")
        else:
            st.success("🌟 **Outstanding Habit Alignment:** Your metrics match top performing students. Maintain this healthy balance to sustain high academic ranks!")