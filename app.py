import streamlit as st
import pandas as pd
import pickle
import numpy as np
from pathlib import Path

# 1. Page Config & Title
st.set_page_config(page_title="Hotel Reservation Batch Predictor", layout="wide")
st.title("🏨 Hotel Reservation Batch Cancellation Predictor")
st.write("""
This application allows revenue managers to upload a batch file of reservations, apply our optimized Decision Tree model,
view aggregate statistics, and identify exactly which bookings are highly likely to cancel.
""")

# 2. Load the pre-trained Decision Tree model
@st.cache_resource
def load_model():
    try:
        model_file = Path(__file__).parent / "model.pkl"
    except NameError:
        model_file = Path.cwd() / "model.pkl"

    try:
        with open(model_file, "rb") as file:
            return pickle.load(file)
    except FileNotFoundError:
        st.error("⚠️ Error: 'model.pkl' not found. Please ensure it is saved in the same folder as this application script.")
        return None

model = load_model()

# 3. Batch preprocessing function matching the 13 training features
def preprocess_batch(df_input):
    processed = pd.DataFrame({
        'lead_time': df_input['lead_time'],
        'origin_portugal': df_input['origin_portugal'].fillna(0).astype(int),
        'required_car_parking_spaces': df_input['required_car_parking_spaces'].fillna(0).astype(int),
        'total_of_special_requests': df_input['total_of_special_requests'].fillna(0).astype(int),
        'market_segment_Complementary': (df_input['market_segment'] == 'Complementary').astype(int),
        'market_segment_Corporate': (df_input['market_segment'] == 'Corporate').astype(int),
        'market_segment_Direct': (df_input['market_segment'] == 'Direct').astype(int),
        'market_segment_Groups': (df_input['market_segment'] == 'Groups').astype(int),
        'market_segment_Offline TA/TO': (df_input['market_segment'] == 'Offline TA/TO').astype(int),
        'market_segment_Online TA': (df_input['market_segment'] == 'Online TA').astype(int),
        'market_segment_Undefined': (df_input['market_segment'] == 'Undefined').astype(int),
        'deposit_type_Non Refund': (df_input['deposit_type'] == 'Non Refund').astype(int),
        'deposit_type_Refundable': (df_input['deposit_type'] == 'Refundable').astype(int)
    })
    return processed

if model is not None:
    st.subheader("📂 Upload Your Booking Batch File")
    st.markdown("Upload your dataset containing at least: `lead_time`, `origin_portugal` (0 or 1), `required_car_parking_spaces`, `total_of_special_requests`, `market_segment`, and `deposit_type`.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success("✅ File successfully uploaded!")
            st.write("### Preview of Uploaded Data", df_raw.head())

            # Verify if required predictors exist
            required_cols = ['lead_time', 'origin_portugal', 'required_car_parking_spaces', 'total_of_special_requests', 'market_segment', 'deposit_type']
            missing_cols = [col for col in required_cols if col not in df_raw.columns]

            if missing_cols:
                st.error(f"❌ Error: Your uploaded file is missing the following columns: {missing_cols}")
            else:
                # Run preprocessing & predicting
                df_processed = preprocess_batch(df_raw)
                probabilities = model.predict_proba(df_processed)[:, 1]

                # Apply the optimal threshold of 0.34
                predictions = (probabilities >= 0.34).astype(int)

                # Build results dataframe
                df_results = df_raw.copy()
                df_results['Cancellation Probability'] = probabilities
                df_results['Will Cancel? (Threshold 0.34)'] = ['Yes' if pred == 1 else 'No' for pred in predictions]
                df_results['Recommendation'] = ['Overbook Room' if pred == 1 else 'Keep Reservation' for pred in predictions]

                # Summary Metrics
                total_bookings = len(predictions)
                total_cancellations = sum(predictions)
                cancellation_rate = total_cancellations / total_bookings

                st.markdown("--- ")
                st.subheader("📈 Summary Statistics for Revenue Manager")

                col1, col2, col3 = st.columns(3)
                col1.metric(label="Total Bookings Uploaded", value=f"{total_bookings:,}")
                col2.metric(label="Predicted Cancellations", value=f"{total_cancellations:,}")
                col3.metric(label="Projected Cancellation Rate", value=f"{cancellation_rate:.1%}")

                st.warning(f"💡 **Actionable Strategy:** We recommend overbooking up to **{total_cancellations:,} rooms** to balance out the predicted cancellations.")

                # NEW SECTION: View and Flag specific cancelations
                st.markdown("--- ")
                st.subheader("🚨 High-Risk Reservations to Watch Out For")
                st.write("Below is a filtered list of only the individual reservations predicted to cancel. These should be monitored closely:")

                # Filter down to predicted cancelations only
                high_risk_df = df_results[df_results['Will Cancel? (Threshold 0.34)'] == 'Yes'].sort_values(
                    by='Cancellation Probability', ascending=False
                )

                if not high_risk_df.empty:
                    st.dataframe(high_risk_df)
                else:
                    st.success("✅ No high-risk cancellations predicted in this batch!")

                st.markdown("--- ")
                st.subheader("📋 Full Processed Predictions Output")
                st.dataframe(df_results)

                # Enable results download
                csv_download = df_results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Prediction Results as CSV",
                    data=csv_download,
                    file_name="hotel_batch_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"❌ There was an error processing the file: {e}")
