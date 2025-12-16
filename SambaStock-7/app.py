import streamlit as st
import torch
import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from datetime import timedelta

# --- Import Project Modules ---
# We wrap these in a try/except block to help with debugging import errors
try:
    from paper_config import get_paper_config
    from models import SAMBA
    from utils.data_utils import load_raw_data
except ImportError as e:
    st.error(f"❌ Error importing project modules: {e}")
    st.error("Please ensure this file (`app.py`) is located in the 'SambaStock-7' directory.")
    st.stop()

# --- Configuration ---
st.set_page_config(page_title="SAMBA Stock Predictor", page_icon="📈", layout="wide")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Helper Functions ---

def get_business_days_future(start_date, days):
    """Generates the next 'days' business days (skipping weekends)"""
    future_dates = []
    current_date = start_date
    while len(future_dates) < days:
        current_date += timedelta(days=1)
        # 0=Monday, 4=Friday, 5=Saturday, 6=Sunday
        if current_date.weekday() < 5: 
            future_dates.append(current_date)
    return future_dates

@st.cache_resource
def load_model_resources(model_path, params_path):
    """
    Loads the model and parameters. Cached by Streamlit to prevent reloading on every interaction.
    """
    if not os.path.exists(model_path) or not os.path.exists(params_path):
        return None, None, "Model or Params file not found."

    # 1. Load Params
    with open(params_path, 'r') as f:
        best_params = json.load(f)

    # 2. Get Config
    model_args, config = get_paper_config()

    # 3. Initialize Model Structure (Weights will be loaded later)
    # Note: We need the vocab_size from the dataset, but we can update it later or pass a dummy
    # For now, we return the classes and params to be instantiated with data
    return best_params, (model_args, config), None

def run_prediction(dataset_path, model_path, best_params, model_config):
    """
    Runs the specific SAMBA prediction logic:
    1. Loads data
    2. Scales the last window
    3. Initializes and loads model weights
    4. Predicts and Inverse Transforms
    """
    model_args, config = model_config
    
    # 1. Load Data
    try:
        df_full, price_index = load_raw_data(dataset_path, target_col_name='close')
    except Exception as e:
        return None, None, None, f"Error loading data: {e}"

    # Update vocab_size based on actual data
    num_features = len(df_full.columns)
    model_args.vocab_size = num_features

    # 2. Prepare Last Sequence (Lookback)
    window_size = config.lag
    if len(df_full) < window_size:
        return None, None, None, "Not enough data points."

    last_window_df = df_full.iloc[-window_size:]
    last_date = last_window_df.index[-1]
    
    # --- Per-Window Scaling (Crucial) ---
    raw_seq = last_window_df.to_numpy(dtype=np.float32)
    local_min = np.min(raw_seq, axis=0)
    local_max = np.max(raw_seq, axis=0)
    denom = local_max - local_min + 1e-8
    scaled_seq = (raw_seq - local_min) / denom
    
    input_tensor = torch.tensor(scaled_seq).unsqueeze(0).to(device)

    # 3. Initialize and Load Model
    model = SAMBA(
        model_args, 
        best_params['hid'], 
        config.lag, 
        config.horizon, 
        best_params['embed_dim'], 
        best_params["cheb_k"]
    ).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        return None, None, None, f"Error loading model weights: {e}"
        
    model.eval()

    # 4. Predict
    with torch.no_grad():
        scaled_prediction = model(input_tensor)

    # 5. Inverse Transform (Only target column)
    target_min = local_min[price_index]
    target_max = local_max[price_index]
    scaled_pred_val = scaled_prediction.cpu().numpy().squeeze()
    
    real_prices = scaled_pred_val * (target_max - target_min) + target_min
    
    return real_prices, last_date, last_window_df, None

# --- Main App Layout ---

st.title("🔮 SAMBA Stock Price Predictor")
st.markdown("""
This tool uses the **SAMBA (Graph-Mamba)** production model to forecast stock prices for the next 7 business days.
It utilizes per-window scaling and the latest available data.
""")

# --- Sidebar Controls ---
st.sidebar.header("Configuration")

# Defaults based on your file structure
default_model = "final_model_outputs/production_samba_model.pth"
default_params = "final_model_outputs/best_params.json"
default_data = "Dataset/NIFTY50_features_wide.csv"

model_path = st.sidebar.text_input("Model Path (.pth)", value=default_model)
params_path = st.sidebar.text_input("Params Path (.json)", value=default_params)
data_path = st.sidebar.text_input("Dataset Path (.csv)", value=default_data)

st.sidebar.markdown("---")
st.sidebar.info(f"Using Device: **{device}**")

# --- Execution ---

if st.button("🚀 Generate Forecast", type="primary"):
    
    # 1. Load Resources
    with st.spinner("Loading Model Parameters..."):
        best_params, model_config, err = load_model_resources(model_path, params_path)
    
    if err:
        st.error(f"❌ {err}")
    else:
        # 2. Run Prediction
        with st.spinner("Processing Data & Predicting..."):
            predictions, last_date, history_df, pred_err = run_prediction(data_path, model_path, best_params, model_config)
            
        if pred_err:
            st.error(f"❌ {pred_err}")
        else:
            # 3. Process Results
            future_dates = get_business_days_future(last_date, len(predictions))
            
            # Create Result DataFrame
            forecast_df = pd.DataFrame({
                'Date': future_dates,
                'Predicted Price (₹)': predictions
            })
            forecast_df['Date'] = forecast_df['Date'].dt.date

            # --- Display Results ---
            st.success("Forecast generated successfully!")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.subheader("📅 Next 7 Days Forecast")
                st.dataframe(forecast_df.style.format({"Predicted Price (₹)": "{:,.2f}"}), hide_index=True)
                
                # Download Button
                csv = forecast_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Forecast CSV",
                    data=csv,
                    file_name='samba_forecast.csv',
                    mime='text/csv',
                )

            with col2:
                st.subheader("📈 Historical Context & Forecast")
                
                # Prepare data for plotting
                # We take the 'close' price from history. 
                # Note: We need to know which column is 'close'. 
                # The load_raw_data moves 'close' to index 0.
                hist_prices = history_df.iloc[:, 0].values
                hist_dates = history_df.index
                
                fig, ax = plt.subplots(figsize=(10, 5))
                
                # Plot History (Last 60 days)
                ax.plot(hist_dates, hist_prices, label='Historical Close', color='gray', alpha=0.7)
                
                # Plot Prediction
                # Connect the last history point to the first prediction point for a smooth line
                connect_date = [hist_dates[-1], future_dates[0]]
                connect_price = [hist_prices[-1], predictions[0]]
                ax.plot(connect_date, connect_price, color='#FF4B4B', linestyle='--')
                
                ax.plot(future_dates, predictions, label='SAMBA Forecast', color='#FF4B4B', marker='o')
                
                ax.set_title(f"Price Prediction from {last_date.date()}")
                ax.set_ylabel("Price (₹)")
                ax.set_xlabel("Date")
                ax.grid(True, which='both', linestyle='--', linewidth=0.5)
                ax.legend()
                
                # Format X-axis dates
                fig.autofmt_xdate()
                
                st.pyplot(fig)

else:
    # Initial state information
    st.info("Ensure you have run `python main.py --mode production` first to generate the model files.")