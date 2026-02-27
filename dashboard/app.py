import streamlit as st
import pandas as pd
import os
import plotly.express as px

st.set_page_config(page_title="ReviewSentinel Dashboard", layout="wide")

st.title(" ReviewSentinel: MLOps Monitoring Dashboard")
st.markdown("""
This dashboard monitors our live sentiment models, tracks A/B testing distribution, 
and alerts us to potential model drift.
""")

LOG_FILE = 'data/production_logs.csv'

if os.path.exists(LOG_FILE):
    df = pd.read_csv(LOG_FILE)
    
    # --- TOP METRICS ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Predictions", len(df))
    with col2:
        a_count = len(df[df['model_variant'] == 'A'])
        b_count = len(df[df['model_variant'] == 'B'])
        st.metric("A/B Split (A/B)", f"{a_count} / {b_count}")
    with col3:
        pos_rate = (df['prediction'] == 1).mean() * 100
        st.metric("Positive Sentiment Rate", f"{pos_rate:.1f}%")

    # --- CHARTS ---
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("Model Usage Distribution")
        fig_model = px.pie(df, names='model_variant', hole=0.4, title="Model Traffic Split")
        st.plotly_chart(fig_model, use_container_width=True)
        
    with c2:
        st.subheader("Sentiment by Model")
        fig_sent = px.histogram(df, x='model_variant', color='prediction', barmode='group',
                               title="Sentiment Count per Model Variant")
        st.plotly_chart(fig_sent, use_container_width=True)

    # --- DATA TABLE ---
    st.subheader("Latest Production Logs")
    st.dataframe(df.tail(10), use_container_width=True)

    # --- DRIFT STATUS ---
    st.divider()
    st.subheader("🛡️ MLOps Health: Drift Detection")
    DRIFT_STATS = 'reports/drift_stats.json'
    
    if os.path.exists(DRIFT_STATS):
        import json
        with open(DRIFT_STATS, 'r') as f:
            stats = json.load(f)
        
        if stats['drift_detected']:
            st.error(f" DRIFT DETECTED! (p-value: {stats['p_value']:.4f})")
            st.warning("The model performance might be degrading due to changes in user behavior.")
        else:
            st.success(f" SYSTEM STABLE (p-value: {stats['p_value']:.4f})")
            
        c1, c2, c3 = st.columns(3)
        c1.metric("Ref. Pos Rate", f"{stats['reference_pos_rate']*100:.1f}%")
        c2.metric("Curr. Pos Rate", f"{stats['current_pos_rate']*100:.1f}%")
        c3.metric("KS Statistic", f"{stats['ks_statistic']:.3f}")

        # --- OFFLINE PERFORMANCE COMPARISON ---
        st.divider()
        st.subheader(" Offline Performance Comparison (Test Set)")
        MODEL_COMPARISON = 'reports/model_comparison.csv'
        if os.path.exists(MODEL_COMPARISON):
            comp_df = pd.read_csv(MODEL_COMPARISON)
            
            # Formatting the table for better display
            st.table(comp_df.set_index('Metric').style.format("{:.4f}"))
            
            winner = "Model A" if comp_df.iloc[0, 1] > comp_df.iloc[0, 2] else "Model B"
            st.info(f" Based on Accuracy, **{winner}** is currently the top performer on the test set.")

        # --- RETRAINING CONTROLS ---
        st.divider()
        st.subheader("🔄 Automated Retraining Control")
        if stats.get('retrain_suggested'):
            st.warning("⚠️ Retraining is recommended due to detected drift.")
        
        if st.button("🚀 Trigger Manual Retraining"):
            with st.spinner("Retraining in progress..."):
                import subprocess
                result = subprocess.run(["python", "scripts/retrain.py"], capture_output=True, text=True)
                if result.returncode == 0:
                    st.success("Models successfully retrained and updated!")
                    # Refresh the evaluation
                    subprocess.run(["python", "scripts/evaluate_models.py"])
                    st.rerun()
                else:
                    st.error(f"Retraining failed: {result.stderr}")

    else:
        st.info("Run `python app/monitoring.py` to see drift analysis.")

else:
    st.warning("No production logs found. Please run the simulation script to generate data.")
    st.info("Run: `python scripts/simulate_traffic.py` after starting the API.")

if st.button("Refresh Data"):
    st.rerun()
