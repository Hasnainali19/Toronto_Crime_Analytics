import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Toronto Crime Risk Prediction App",
    page_icon="🚔",
    layout="wide"
)


# -----------------------------
# LOAD FILES
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("CSI_Clean_Dataset.csv")

@st.cache_resource
def load_model():
    with open("crime_xgb_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    with open("offence_categories.pkl", "rb") as f:
        offence_categories = pickle.load(f)
    with open("dow_categories.pkl", "rb") as f:
        dow_categories = pickle.load(f)
    return model, feature_columns, offence_categories, dow_categories

df = load_data()
model, feature_columns, offence_categories, dow_categories = load_model()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Home",
        "Explore Data",
        "Hotspot Map",
        "Predict Crime Risk",
        "Model Performance",
        "Optimization"
    ]
)

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "Home":
    st.title("🚔 Toronto Crime Risk Prediction System")
    st.subheader("Capstone Project")

    st.write("""
    This Streamlit application was developed as part of the capstone solution to analyze
    historical crime patterns and predict crime risk levels in Toronto.

    The system supports:
    - Crime trend analysis
    - Time-based crime pattern analysis
    - Geographic hotspot exploration
    - Crime risk prediction using machine learning
    - Model comparison and optimization discussion
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("Dataset Columns", df.shape[1])
    with col3:
        if "OFFENCE" in df.columns:
            st.metric("Crime Categories", df["OFFENCE"].nunique())

    st.markdown("### Sample Data")
    st.dataframe(df.head())

# -----------------------------
# EXPLORE DATA PAGE
# -----------------------------
elif page == "Explore Data":
    st.title("Explore Crime Data")

    st.write("This section provides exploratory insights into crime patterns.")

    # Crime category distribution
    if "OFFENCE" in df.columns:
        st.markdown("### Crime Category Distribution")
        offence_counts = df["OFFENCE"].value_counts().head(10)

        fig, ax = plt.subplots(figsize=(10, 5))
        offence_counts.plot(kind="bar", ax=ax)
        ax.set_title("Top 10 Crime Categories")
        ax.set_xlabel("Crime Category")
        ax.set_ylabel("Count")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    # Crime by hour
    if "REPORT_HOUR" in df.columns:
        st.markdown("### Crimes by Hour")
        hour_counts = df["REPORT_HOUR"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(10, 5))
        hour_counts.plot(kind="line", marker="o", ax=ax)
        ax.set_title("Crime Occurrence by Hour")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    # Crime by day of week
    if "REPORT_DOW" in df.columns:
        st.markdown("### Crimes by Day of Week")
        dow_counts = df["REPORT_DOW"].value_counts()

        fig, ax = plt.subplots(figsize=(10, 5))
        dow_counts.plot(kind="bar", ax=ax)
        ax.set_title("Crime Count by Day of Week")
        ax.set_xlabel("Day of Week")
        ax.set_ylabel("Count")
        plt.xticks(rotation=45)
        st.pyplot(fig)

    # Crime by month
    if "REPORT_MONTH" in df.columns:
        st.markdown("### Crimes by Month")
        month_counts = df["REPORT_MONTH"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(10, 5))
        month_counts.plot(kind="bar", ax=ax)
        ax.set_title("Crime Count by Month")
        ax.set_xlabel("Month")
        ax.set_ylabel("Count")
        st.pyplot(fig)

# -----------------------------
# HOTSPOT MAP PAGE
# -----------------------------

elif page == "Hotspot Map":
    st.title("Geospatial Crime Hotspot Analysis")

    offence_filter = st.selectbox(
        "Filter by Crime Type",
        ["All"] + list(df["OFFENCE"].dropna().unique())
    )

    if offence_filter != "All":
        map_df = df[df["OFFENCE"] == offence_filter].copy()
    else:
        map_df = df.copy()

    if "LAT_WGS84" in map_df.columns and "LONG_WGS84" in map_df.columns:
        map_df = map_df[["LAT_WGS84", "LONG_WGS84"]].dropna().copy()
        map_df = map_df.rename(columns={"LAT_WGS84": "lat", "LONG_WGS84": "lon"})

        st.write("Heatmap visualization of historical crime density based on geospatial coordinates.")

        st.markdown("""
        ### Key Insights
        - The highest crime density appears in central Toronto.
        - Moderate hotspot activity is visible across surrounding regions.
        - Outer areas generally show lower crime concentration.
        """)

        import pydeck as pdk

        layer = pdk.Layer(
            "HeatmapLayer",
            data=map_df.head(5000),
            get_position='[lon, lat]',
            radiusPixels=60,
        )

        view_state = pdk.ViewState(
            latitude=43.7,
            longitude=-79.4,
            zoom=10,
        )

        st.pydeck_chart(
            pdk.Deck(
                layers=[layer],
                initial_view_state=view_state
            )
        )
    else:
        st.warning("Latitude and Longitude columns not found in dataset.")

# -----------------------------
# PREDICTION PAGE
# -----------------------------

# elif page == "Predict Crime Risk":
#     st.title("🤖 Predict Crime Risk")

#     st.write("Enter crime-related details to predict the risk level.")

#     col1, col2 = st.columns(2)

#     with col1:
#         offence = st.selectbox("Select Crime Type", offence_categories)
#         report_hour = st.slider("Select Report Hour", 0, 23, 12)
#         report_month = st.slider("Select Report Month", 1, 12, 6)

#     with col2:
#         report_dow = st.selectbox("Select Day of Week", dow_categories)
#         lat = st.number_input("Latitude", value=43.7000, format="%.6f")
#         lon = st.number_input("Longitude", value=-79.4000, format="%.6f")

#     if st.button("Predict Risk Level"):
#         input_df = pd.DataFrame({
#             "OFFENCE": [offence],
#             "REPORT_HOUR": [report_hour],
#             "REPORT_DOW": [report_dow],
#             "REPORT_MONTH": [report_month],
#             "LAT_WGS84": [lat],
#             "LONG_WGS84": [lon]
#         })

#         # one-hot encode categorical columns
#         input_encoded = pd.get_dummies(input_df)

#         # align with training columns
#         input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

#         prediction = model.predict(input_encoded)[0]

#         risk_map = {
#             0: "Low Risk",
#             1: "Medium Risk",
#             2: "High Risk"
#         }

#         predicted_label = risk_map.get(prediction, "Unknown")

#         st.subheader("Prediction Result")

#         if predicted_label == "Low Risk":
#             st.success(f"Predicted Risk Level: {predicted_label}")
#         elif predicted_label == "Medium Risk":
#             st.warning(f"Predicted Risk Level: {predicted_label}")
#         elif predicted_label == "High Risk":
#             st.error(f"Predicted Risk Level: {predicted_label}")
#         else:
#             st.info(f"Predicted Risk Level: {predicted_label}")
elif page == "Predict Crime Risk":
    st.title("Crime Risk Prediction Tool")
    st.write("Use crime type, time, and location inputs to estimate the predicted crime risk level.")

    st.info(
        "This tool uses the trained XGBoost model to predict crime risk based on "
        "historical crime patterns in Toronto."
    )

    # -----------------------------
    # LOCATION INPUT METHOD
    # -----------------------------
    st.markdown("### Location Input")
    location_method = st.radio(
        "Choose how you want to provide location:",
        ["Select Area Name", "Enter Coordinates Manually"],
        horizontal=True
    )

    # -----------------------------
    # MAIN INPUTS
    # -----------------------------
    col1, col2 = st.columns(2)

    with col1:
        offence = st.selectbox("Select Crime Type", offence_categories)
        report_hour = st.slider("Select Report Hour", 0, 23, 12)
        report_month = st.slider("Select Report Month", 1, 12, 6)

    with col2:
        report_dow = st.selectbox("Select Day of Week", dow_categories)

        if location_method == "Select Area Name":
            # exact dataset column from your notebook
            area_options = sorted(df["NEIGHBOURHOOD_158"].dropna().astype(str).unique())
            selected_area = st.selectbox("Select Area / Neighbourhood", area_options)

            area_df = df[df["NEIGHBOURHOOD_158"].astype(str) == selected_area]

            lat = float(area_df["LAT_WGS84"].mean())
            lon = float(area_df["LONG_WGS84"].mean())

            st.success(f"Detected Coordinates for {selected_area}")
            st.write(f"**Latitude:** {lat:.6f}")
            st.write(f"**Longitude:** {lon:.6f}")

        else:
            selected_area = None
            lat = st.number_input("Latitude", value=43.700000, format="%.6f")
            lon = st.number_input("Longitude", value=-79.400000, format="%.6f")

    # -----------------------------
    # PREDICT BUTTON
    # -----------------------------
    st.markdown("### Run Prediction")
    if st.button("Predict Risk Level", use_container_width=True):

        input_df = pd.DataFrame({
            "OFFENCE": [offence],
            "REPORT_HOUR": [report_hour],
            "REPORT_DOW": [report_dow],
            "REPORT_MONTH": [report_month],
            "LAT_WGS84": [lat],
            "LONG_WGS84": [lon]
        })

        # same preprocessing style used in training
        input_encoded = pd.get_dummies(input_df)

        # align with training columns
        input_encoded = input_encoded.reindex(columns=feature_columns, fill_value=0)

        prediction = model.predict(input_encoded)[0]

        risk_map = {
            0: "Low Risk",
            1: "Medium Risk",
            2: "High Risk"
        }

        predicted_label = risk_map.get(prediction, "Unknown")

        # -----------------------------
        # SHOW INPUT SUMMARY
        # -----------------------------
        st.markdown("## Prediction Summary")

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:
            st.write(f"**Crime Type:** {offence}")
            st.write(f"**Day of Week:** {report_dow}")
            st.write(f"**Report Hour:** {report_hour}")

        with summary_col2:
            st.write(f"**Report Month:** {report_month}")
            if selected_area:
                st.write(f"**Area Name:** {selected_area}")
            st.write(f"**Latitude:** {lat:.6f}")
            st.write(f"**Longitude:** {lon:.6f}")

        # -----------------------------
        # SHOW RESULT
        # -----------------------------
        st.markdown("## Predicted Risk Level")

        if predicted_label == "Low Risk":
            st.success(f"Prediction: {predicted_label}")
            st.write(
                "This combination of crime type, time, and location is associated "
                "with a lower historical crime risk pattern."
            )

        elif predicted_label == "Medium Risk":
            st.warning(f"Prediction: {predicted_label}")
            st.write(
                "This combination of crime type, time, and location is associated "
                "with a moderate historical crime risk pattern."
            )

        elif predicted_label == "High Risk":
            st.error(f"Prediction: {predicted_label}")
            st.write(
                "This combination of crime type, time, and location is associated "
                "with a higher historical crime risk pattern."
            )

        else:
            st.info(f"Prediction: {predicted_label}")

        st.caption(
            "Note: This prediction is based on historical patterns and is intended "
            "for analytical decision support."
        )
# -----------------------------
# MODEL PERFORMANCE PAGE
# -----------------------------
elif page == "Model Performance":
    st.title("Model Performance Comparison")

    st.write("Comparison of machine learning models tested during implementation.")

    performance_df = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Accuracy": [0.44, 0.85, 0.95]
    })

    st.dataframe(performance_df)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(performance_df["Model"], performance_df["Accuracy"])
    ax.set_title("Model Accuracy Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    st.pyplot(fig)

    st.markdown("""
    ### Key Observation
    - Logistic Regression served as the baseline model.
    - Random Forest significantly improved prediction performance.
    - XGBoost achieved the highest accuracy and was selected as the final model.
    """)

# -----------------------------
# OPTIMIZATION PAGE
# -----------------------------
elif page == "Optimization":
    st.title("Optimization Opportunities")

    st.write("This section presents potential improvements for the implemented solution.")

    st.markdown("""
    ### Possible Improvements
    - Tune XGBoost hyperparameters for even better performance
    - Use cross-validation for stronger model validation
    - Add more variables such as weather, holidays, and population density
    - Improve data quality by handling missing values and duplicates more carefully
    - Add interactive visualizations and better UI design
    - Integrate real-time or updated crime data in future versions
    """)

    st.markdown("""
    ### Conclusion
    The current solution performs well and meets project requirements. However,
    further optimization can improve accuracy, efficiency, and real-world usability.
    """)