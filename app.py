import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re

# Page configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# Constants
CURRENT_YEAR = 2025
LUXURY_BRANDS = ['BMW', 'Mercedes-Benz', 'Audi', 'Lexus', 'Porsche',
                 'Tesla', 'Land Rover', 'Jaguar', 'Cadillac', 'Lincoln',
                 'Maserati', 'Bentley', 'Rolls-Royce', 'Lamborghini', 'Ferrari']

# Median values for missing data imputation (from training)
MEDIAN_VALUES = {
    'horsepower': 329.0,
    'engine_displacement': 3.5,
    'cylinder_count': 6.0
}

# Feature extraction functions
def extract_horsepower(engine_str):
    """Extract horsepower from engine string"""
    if pd.isna(engine_str) or not engine_str:
        return np.nan
    match = re.search(r'([0-9.]+)\s*HP', str(engine_str), re.IGNORECASE)
    if match:
        return float(match.group(1))
    return np.nan

def extract_engine_displacement(engine_str):
    """Extract engine displacement (liters) from engine string"""
    if pd.isna(engine_str) or not engine_str:
        return np.nan
    match = re.search(r'([0-9.]+)\s*L', str(engine_str), re.IGNORECASE)
    if match:
        return float(match.group(1))
    return np.nan

def extract_cylinder_count(engine_str):
    """Extract number of cylinders from engine string"""
    if pd.isna(engine_str) or not engine_str:
        return np.nan
    match = re.search(r'([0-9]+)\s*Cylinder', str(engine_str), re.IGNORECASE)
    if match:
        return int(match.group(1))
    return np.nan

# Load model artifacts
@st.cache_resource
def load_model_artifacts():
    """Load pre-trained model and preprocessing objects"""
    try:
        lgb_model = joblib.load('lightgbm_model.pkl')
        scaler = joblib.load('scaler.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        feature_names = joblib.load('feature_names.pkl')
        return lgb_model, scaler, label_encoders, feature_names
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        st.stop()

# Load artifacts
lgb_model, scaler, label_encoders, feature_names = load_model_artifacts()

# Extract dropdown options from label encoders
brands = sorted(label_encoders['brand'].classes_.tolist())
models = sorted(label_encoders['model'].classes_.tolist())
fuel_types = sorted(label_encoders['fuel_type'].classes_.tolist())
transmissions = sorted(label_encoders['transmission'].classes_.tolist())
ext_colors = sorted(label_encoders['ext_col'].classes_.tolist())
int_colors = sorted(label_encoders['int_col'].classes_.tolist())

# App header
st.title("🚗 Used Car Price Prediction")
st.markdown("""
This app predicts the price of used cars using a **LightGBM machine learning model**.
Enter the car details below to get an estimated price.
""")

st.divider()

# Create input form
with st.form("prediction_form"):
    st.subheader("📋 Car Information")

    # Section 1: Basic Car Information
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Basic Details")
        brand = st.selectbox(
            "Brand *",
            options=brands,
            index=brands.index("Toyota") if "Toyota" in brands else 0,
            help="Select the car manufacturer"
        )

        model = st.selectbox(
            "Model *",
            options=models,
            help="Select the car model (searchable - start typing to filter)"
        )

        model_year = st.number_input(
            "Model Year *",
            min_value=1957,
            max_value=2025,
            value=2020,
            step=1,
            help="Year the car was manufactured"
        )

        milage = st.number_input(
            "Mileage (miles) *",
            min_value=0,
            max_value=999999,
            value=50000,
            step=1000,
            help="Total miles driven"
        )

    with col2:
        st.markdown("#### Engine & Performance")
        engine = st.text_area(
            "Engine Description *",
            value="252.0HP 3.9L 8 Cylinder Engine Gasoline Fuel",
            height=100,
            help="Full engine specification string. Features will be auto-extracted."
        )
        st.caption("Example: '252.0HP 3.9L 8 Cylinder Engine Gasoline Fuel'")

        fuel_type = st.selectbox(
            "Fuel Type *",
            options=fuel_types,
            index=fuel_types.index("Gasoline") if "Gasoline" in fuel_types else 0
        )

        transmission = st.selectbox(
            "Transmission *",
            options=transmissions,
            index=transmissions.index("A/T") if "A/T" in transmissions else 0
        )

    st.divider()

    # Section 2: Colors and Condition
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### Colors")
        ext_col = st.selectbox(
            "Exterior Color *",
            options=ext_colors,
            index=ext_colors.index("Black") if "Black" in ext_colors else 0
        )

        int_col = st.selectbox(
            "Interior Color *",
            options=int_colors,
            index=int_colors.index("Black") if "Black" in int_colors else 0
        )

    with col4:
        st.markdown("#### Condition")
        accident = st.radio(
            "Accident History *",
            options=["None reported", "At least 1 accident or damage reported"],
            index=0,
            help="Has the car been in any accidents?"
        )

        clean_title = st.radio(
            "Clean Title *",
            options=["Yes", "No"],
            index=0,
            help="Does the car have a clean title?"
        )

    st.divider()

    # Submit button
    submitted = st.form_submit_button("🔮 Predict Price", use_container_width=True, type="primary")

# Process prediction when form is submitted
if submitted:
    try:
        # Feature engineering
        st.subheader("⚙️ Processing Features...")

        # Extract engine features
        horsepower = extract_horsepower(engine)
        engine_displacement = extract_engine_displacement(engine)
        cylinder_count = extract_cylinder_count(engine)

        # Handle missing values from engine extraction
        if pd.isna(horsepower):
            horsepower = MEDIAN_VALUES['horsepower']
            st.warning(f"⚠️ Could not extract horsepower from engine string. Using median value: {horsepower} HP")

        if pd.isna(engine_displacement):
            engine_displacement = MEDIAN_VALUES['engine_displacement']
            st.warning(f"⚠️ Could not extract engine displacement. Using median value: {engine_displacement}L")

        if pd.isna(cylinder_count):
            cylinder_count = MEDIAN_VALUES['cylinder_count']
            st.warning(f"⚠️ Could not extract cylinder count. Using median value: {cylinder_count} cylinders")

        # Calculate derived features
        car_age = CURRENT_YEAR - model_year
        hp_per_cylinder = horsepower / (cylinder_count + 1)
        is_high_performance = int((horsepower > 300) or (cylinder_count >= 8))
        depreciation_indicator = milage * car_age
        mileage_per_year = milage / (car_age + 1)

        # Binary indicators
        is_luxury = int(brand in LUXURY_BRANDS)
        has_accident = int(accident == "At least 1 accident or damage reported")
        is_clean_title = int(clean_title == "Yes")

        # Create feature dictionary (numerical features)
        features = {
            'model_year': model_year,
            'milage': milage,
            'car_age': car_age,
            'mileage_per_year': mileage_per_year,
            'horsepower': horsepower,
            'engine_displacement': engine_displacement,
            'cylinder_count': cylinder_count,
            'hp_per_cylinder': hp_per_cylinder,
            'depreciation_indicator': depreciation_indicator,
            'is_luxury': is_luxury,
            'is_high_performance': is_high_performance,
            'has_accident': has_accident,
            'is_clean_title': is_clean_title
        }

        # Add categorical features (to be encoded)
        categorical_features = {
            'brand': brand,
            'model': model,
            'fuel_type': fuel_type,
            'transmission': transmission,
            'ext_col': ext_col,
            'int_col': int_col
        }

        # Label encode categorical features
        for col, value in categorical_features.items():
            encoder = label_encoders[col]
            try:
                encoded_value = encoder.transform([value])[0]
            except ValueError:
                # Handle unknown category (shouldn't happen with dropdowns, but just in case)
                st.warning(f"⚠️ Unknown {col}: '{value}'. Using default encoding.")
                encoded_value = 0
            features[f'{col}_encoded'] = encoded_value

        # Create DataFrame with features in correct order
        feature_list = [
            'model_year', 'milage', 'car_age', 'mileage_per_year',
            'horsepower', 'engine_displacement', 'cylinder_count',
            'hp_per_cylinder', 'depreciation_indicator',
            'is_luxury', 'is_high_performance', 'has_accident', 'is_clean_title',
            'brand_encoded', 'model_encoded', 'fuel_type_encoded',
            'transmission_encoded', 'ext_col_encoded', 'int_col_encoded'
        ]

        X = pd.DataFrame([features])[feature_list]

        # Apply standard scaling
        X_scaled = scaler.transform(X)

        # Make prediction
        prediction = lgb_model.predict(X_scaled)[0]

        # Display results
        st.success("✅ Prediction Complete!")

        # Show predicted price prominently
        st.markdown("---")
        col_a, col_b, col_c = st.columns([1, 2, 1])
        with col_b:
            st.metric(
                label="Estimated Car Price",
                value=f"${prediction:,.2f}",
                delta=None
            )
        st.markdown("---")

        # Show some computed features
        with st.expander("📊 View Computed Features"):
            col_x, col_y = st.columns(2)
            with col_x:
                st.write(f"**Car Age:** {car_age} years")
                st.write(f"**Mileage per Year:** {mileage_per_year:,.0f} miles/year")
                st.write(f"**Horsepower:** {horsepower} HP")
                st.write(f"**Engine Displacement:** {engine_displacement}L")
                st.write(f"**Cylinder Count:** {int(cylinder_count)}")
            with col_y:
                st.write(f"**HP per Cylinder:** {hp_per_cylinder:.2f}")
                st.write(f"**Luxury Brand:** {'Yes' if is_luxury else 'No'}")
                st.write(f"**High Performance:** {'Yes' if is_high_performance else 'No'}")
                st.write(f"**Depreciation Indicator:** {depreciation_indicator:,.0f}")

    except Exception as e:
        st.error(f"❌ Error making prediction: {str(e)}")
        st.exception(e)

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: gray;'>
    <small>Powered by LightGBM | Model trained on used car price data</small>
</div>
""", unsafe_allow_html=True)
