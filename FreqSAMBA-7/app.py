import streamlit as st
import torch
import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from datetime import timedelta

# --- Import Project Modules ---
try:
    from paper_config import get_paper_config
    from models import SAMBA
except ImportError as e:
    st.error(f"❌ Error importing project modules: {e}")
    st.error("Please ensure this file (`app.py`) is located in the 'FreqSAMBA-7' directory.")
    st.stop()

# --- Configuration ---
st.set_page_config(page_title="FreqSAMBA Stock Predictor", page_icon="🌊", layout="wide")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Helper Functions ---

def get_business_days_future(start_date, days):
    """Generates the next 'days' business days (skipping weekends)"""
    future_dates = []
    current_date = start_date
    while len(future_dates) < days:
        current_date += timedelta(days=1)
        if current_date.weekday() < 5: # 0=Monday, 4=Friday
            future_dates.append(current_date)
    return future_dates

@st.cache_resource
def load_model_resources(model_path, params_path):
    if not os.path.exists(model_path) or not os.path.exists(params_path):
        return None, None, "Model or Params file not found."

    with open(params_path, 'r') as f:
        best_params = json.load(f)

    model_args, config = get_paper_config()
    return best_params, (model_args, config), None

def prepare_data_for_app(df, target_col):
    """
    Prepares the dataframe by moving the target column to index 0 
    and handling whitespace.
    """
    # 1. Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()
    
    # 2. Check if target exists
    if target_col not in df.columns:
        return None, 0, f"Column '{target_col}' not found. Available: {list(df.columns)}"

    # 3. Move target to index 0
    cols = [target_col] + [col for col in df.columns if col != target_col]
    df = df[cols]
    
    # 4. Drop NaNs
    df.dropna(inplace=True)
    
    return df, 0, None # Price index is now always 0

def run_prediction(df_full, price_index, model_path, best_params, model_config):
    model_args, config = model_config
    
    # --- FreqSAMBA Specific: Update Model Args ---
    num_features = len(df_full.columns)
    model_args.vocab_size = num_features
    
    # Ensure cutoff_ratio exists (Default for FreqSAMBA)
    if not hasattr(model_args, 'cutoff_ratio'):
        model_args.cutoff_ratio = 0.5

    # Prepare Last Sequence
    window_size = config.lag
    if len(df_full) < window_size:
        return None, None, None, f"Not enough data. Need {window_size} rows."

    last_window_df = df_full.iloc[-window_size:]
    last_date = last_window_df.index[-1]
    
    # --- FreqSAMBA Specific: Preprocessing ---
    # 1. Convert to float32
    raw_data = last_window_df.to_numpy(dtype=np.float32)
    
    # 2. Local Min/Max Scaling
    local_min = np.min(raw_data, axis=0)
    local_max = np.max(raw_data, axis=0)
    denom = local_max - local_min + 1e-8
    x_scaled = (raw_data - local_min) / denom
    
    # 3. Safety Clipping (Unique to FreqSAMBA logic)
    x_scaled = np.clip(x_scaled, -3.0, 3.0)
    
    # 4. Handle NaNs
    x_scaled = np.nan_to_num(x_scaled, nan=0.0)
    
    # 5. Create Tensor
    input_tensor = torch.from_numpy(x_scaled).float().unsqueeze(0).to(device)

    # Initialize and Load Model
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
        return None, None, None, f"Error loading weights: {e}"
        
    model.eval()

    # Predict
    with torch.no_grad():
        scaled_prediction = model(input_tensor)

    # Inverse Transform (Target column is at index 0)
    target_min = local_min[price_index]
    target_max = local_max[price_index]
    
    # Flatten and Inverse
    scaled_pred_val = scaled_prediction.cpu().numpy().flatten()
    real_prices = scaled_pred_val * (target_max - target_min) + target_min
    
    return real_prices, last_date, last_window_df, None

# --- Main App Layout ---

st.title("🌊 FreqSAMBA Stock Predictor")
st.markdown("Forecasting using **Frequency-Domain Decomposition** (Trend + Residual) & Graph Mamba.")

# --- Sidebar ---
st.sidebar.header("Configuration")

# File Selection
default_data = "Dataset/NIFTY50_features_wide.csv"
data_path = st.sidebar.text_input("Dataset Path", value=default_data)

# Load Dataframe Immediately to populate columns
df_loaded = None
try:
    if os.path.exists(data_path):
        df_loaded = pd.read_csv(data_path, index_col=0, parse_dates=True)
        # Clean columns immediately
        df_loaded.columns = df_loaded.columns.str.strip()
    else:
        st.sidebar.error("File not found.")
except Exception as e:
    st.sidebar.error(f"Error reading CSV: {e}")

# Column Selection
target_col = "close" # default
if df_loaded is not None:
    cols = list(df_loaded.columns)
    # Try to find 'close' case-insensitive to set default
    default_ix = 0
    for i, c in enumerate(cols):
        if c.lower() == 'close':
            default_ix = i
            break
    target_col = st.sidebar.selectbox("Select Target Column (Price)", cols, index=default_ix)

model_path = st.sidebar.text_input("Model Path", value="final_model_outputs/production_samba_model.pth")
params_path = st.sidebar.text_input("Params Path", value="final_model_outputs/best_params.json")

st.sidebar.markdown("---")
st.sidebar.info(f"Using Device: **{device}**")

# --- Execution ---

if st.button("🚀 Generate Forecast", type="primary"):
    
    if df_loaded is None:
        st.error("Please provide a valid dataset first.")
    else:
        # 1. Load Resources
        with st.spinner("Loading Model Parameters..."):
            best_params, model_config, err = load_model_resources(model_path, params_path)
        
        if err:
            st.error(f"❌ {err}")
        else:
            # 2. Prepare Data
            df_ready, price_ix, data_err = prepare_data_for_app(df_loaded.copy(), target_col)
            
            if data_err:
                st.error(f"❌ {data_err}")
            else:
                # 3. Run Prediction
                with st.spinner("Decomposing & Predicting..."):
                    predictions, last_date, history_df, pred_err = run_prediction(
                        df_ready, price_ix, model_path, best_params, model_config
                    )
                
                if pred_err:
                    st.error(f"❌ {pred_err}")
                else:
                    # 4. Process & Display
                    future_dates = get_business_days_future(last_date, len(predictions))
                    
                    forecast_df = pd.DataFrame({
                        'Date': future_dates,
                        f'Predicted {target_col}': predictions
                    })
                    forecast_df['Date'] = forecast_df['Date'].dt.date

                    st.success("FreqSAMBA Forecast generated successfully!")
                    
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.subheader("📅 Next 7 Days")
                        st.dataframe(forecast_df.style.format({f"Predicted {target_col}": "{:,.2f}"}), hide_index=True)
                        
                        csv = forecast_df.to_csv(index=False).encode('utf-8')
                        st.download_button("📥 Download CSV", csv, "freqsamba_forecast.csv", "text/csv")

                    with col2:
                        st.subheader("📈 Forecast Chart")
                        fig, ax = plt.subplots(figsize=(10, 5))
                        
                        # Plot History (Last 60 days)
                        hist_prices = history_df.iloc[:, 0].values
                        hist_dates = history_df.index
                        ax.plot(hist_dates, hist_prices, label='History', color='gray', alpha=0.7)
                        
                        # Connect lines
                        connect_date = [hist_dates[-1], future_dates[0]]
                        connect_price = [hist_prices[-1], predictions[0]]
                        ax.plot(connect_date, connect_price, color='#00CC96', linestyle='--')
                        
                        # Plot Prediction
                        ax.plot(future_dates, predictions, label='FreqSAMBA Forecast', color='#00CC96', marker='o')
                        
                        ax.set_title(f"FreqSAMBA Prediction for {target_col}")
                        ax.legend()
                        fig.autofmt_xdate()
                        st.pyplot(fig)