import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

# Set page configuration
st.set_page_config(page_title="Housing Price Predictor", layout="wide")

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_data
def load_and_preprocess_data():
    house_data = pd.read_csv('Housing.csv')
    
    # Target and Features
    Y = house_data['price']
    X_raw = house_data.drop(['price', 'mainroad', 'prefarea'], axis=1)
    
    # Preprocess categorical features (for training)
    X = pd.get_dummies(X_raw, columns=['furnishingstatus'], drop_first=True)
    
    binary_columns = ['guestroom', 'basement', 'hotwaterheating', 'airconditioning']
    for col in binary_columns:
        X[col] = X[col].map({'yes': 1, 'no': 0})
        
    return house_data, X, Y, binary_columns

def perform_feature_engineering(X):
    original_numerical_cols = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
    
    X_fe = X.copy()
    
    # Apply Polynomial Features
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_poly_features = poly.fit_transform(X_fe[original_numerical_cols])
    
    poly_feature_names = poly.get_feature_names_out(original_numerical_cols)
    X_poly_df = pd.DataFrame(X_poly_features, columns=poly_feature_names, index=X_fe.index)
    
    # Drop original and concat
    X_fe = X_fe.drop(columns=original_numerical_cols)
    X_fe = pd.concat([X_fe, X_poly_df], axis=1)
    
    # Interaction Terms
    X_fe['area_x_bedrooms'] = X_fe['area'] * X_fe['bedrooms']
    X_fe['bathrooms_x_stories'] = X_fe['bathrooms'] * X_fe['stories']
    X_fe['aircon_x_guestroom'] = X_fe['airconditioning'] * X_fe['guestroom']
    
    return X_fe, poly

def main():
    st.title("🏡 Advanced Housing Price Predictor")
    st.markdown("This app uses a Linear Regression model with **Polynomial Features** and **Interaction Terms** to predict house prices.")

    # Load data
    try:
        hd, X, Y, binary_cols = load_and_preprocess_data()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return

    # Feature Engineering
    X_fe, poly = perform_feature_engineering(X)
    
    # Model Training
    X_train, X_test, Y_train, Y_test = train_test_split(X_fe, Y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, Y_train)
    
    # Sidebar for inputs
    st.sidebar.header("User Input Features")
    
    def user_input_features():
        area = st.sidebar.slider('Area (sq ft)', int(hd['area'].min()), int(hd['area'].max()), int(hd['area'].mean()))
        bedrooms = st.sidebar.selectbox('Bedrooms', sorted(hd['bedrooms'].unique()))
        bathrooms = st.sidebar.selectbox('Bathrooms', sorted(hd['bathrooms'].unique()))
        stories = st.sidebar.selectbox('Stories', sorted(hd['stories'].unique()))
        parking = st.sidebar.selectbox('Parking', sorted(hd['parking'].unique()))
        
        furnishingstatus = st.sidebar.selectbox('Furnishing Status', hd['furnishingstatus'].unique())
        guestroom = st.sidebar.selectbox('Guestroom', ['yes', 'no'])
        basement = st.sidebar.selectbox('Basement', ['yes', 'no'])
        hotwaterheating = st.sidebar.selectbox('Hot Water Heating', ['yes', 'no'])
        airconditioning = st.sidebar.selectbox('Air Conditioning', ['yes', 'no'])
        
        data = {
            'area': area,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'stories': stories,
            'parking': parking,
            'guestroom': 1 if guestroom == 'yes' else 0,
            'basement': 1 if basement == 'yes' else 0,
            'hotwaterheating': 1 if hotwaterheating == 'yes' else 0,
            'airconditioning': 1 if airconditioning == 'yes' else 0,
            'furnishingstatus_semi-furnished': 1 if furnishingstatus == 'semi-furnished' else 0,
            'furnishingstatus_unfurnished': 1 if furnishingstatus == 'unfurnished' else 0
        }
        return pd.DataFrame(data, index=[0])

    input_df = user_input_features()

    # Layout: Top Row Metrics, Middle Row Data/Model, Bottom Prediction
    col1, col2, col3, col4 = st.columns(4)
    
    # Evaluate model for display
    Y_pred = model.predict(X_test)
    r2 = r2_score(Y_test, Y_pred)
    mae = mean_absolute_error(Y_test, Y_pred)
    
    col1.metric("R² Score", f"{r2:.4f}")
    col2.metric("MAE", f"${mae:,.0f}")
    col3.metric("Data Points", len(hd))
    col4.metric("Features", X_fe.shape[1])

    tab1, tab2 = st.tabs(["Prediction", "Model Insights"])

    with tab1:
        st.subheader("Predict Your House Price")
        st.write("Adjust the features in the sidebar to see the predicted price.")
        
        # Prepare input for prediction (apply same feature engineering)
        input_numerical = input_df[['area', 'bedrooms', 'bathrooms', 'stories', 'parking']]
        input_poly = poly.transform(input_numerical)
        input_poly_df = pd.DataFrame(input_poly, columns=poly.get_feature_names_out(['area', 'bedrooms', 'bathrooms', 'stories', 'parking']))
        
        # Combine everything
        # Columns in X_fe are: furnishingstatus_..., binary_cols, poly_features, interactions
        # We need to reassemble in the EXACT same order as X_fe.columns
        
        input_processed = input_df.copy()
        input_processed = input_processed.drop(columns=['area', 'bedrooms', 'bathrooms', 'stories', 'parking'])
        input_processed = pd.concat([input_processed, input_poly_df], axis=1)
        
        # Interaction Terms for input
        input_processed['area_x_bedrooms'] = input_processed['area'] * input_processed['bedrooms']
        input_processed['bathrooms_x_stories'] = input_processed['bathrooms'] * input_processed['stories']
        input_processed['aircon_x_guestroom'] = input_processed['airconditioning'] * input_processed['guestroom']
        
        # Reorder columns to match training data
        input_processed = input_processed[X_fe.columns]
        
        prediction = model.predict(input_processed)
        
        st.markdown(f"""
            <div class="prediction-box">
                <h2 style="color: #6c757d;">Estimated Price</h2>
                <h1 style="color: #28a745;">${prediction[0]:,.2f}</h1>
            </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.subheader("Feature Engineering Details")
        st.write("The model uses Polynomial Features (degree 2) and manual interaction terms to capture non-linear relationships.")
        
        st.write("**Top 10 Most Influential Features (Coefficients):**")
        coef_df = pd.DataFrame({'Feature': X_fe.columns, 'Coefficient': model.coef_})
        coef_df['Abs_Coefficient'] = coef_df['Coefficient'].abs()
        st.write(coef_df.sort_values(by='Abs_Coefficient', ascending=False).head(10))

        st.subheader("Raw Data Preview")
        st.dataframe(hd.head())

if __name__ == "__main__":
    main()
