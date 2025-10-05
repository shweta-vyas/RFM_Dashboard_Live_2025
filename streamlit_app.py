# streamlit_app.py
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# --- CONFIGURATION ---
RANDOM_STATE = 42
FEATURES = [
    'Recency', 'Frequency', 'Net_Monetary', 'Discount_Rate', 
    'Web_Recency_Days', 'NPS_Score', 'Support_Ticket_Count', 'Customer_Lifetime_Days'
]
# Define the strategic names used in analysis_notebook.py
CLUSTER_NAMES = {0: 'Champions 👑', 1: 'At-Risk 🚨', 2: 'New Customers 🌱', 3: 'Loyalists ✨', 4: 'Lapsed 💤'}

# --- 1. Load Assets (Models, Scaler, and Data) ---
@st.cache_resource
def load_assets():
    """Loads all saved models, scaler, and the final data."""
    try:
        rf_model = joblib.load('rf_model.pkl')
        kmeans = joblib.load('kmeans_model.pkl')
        scaler = joblib.load('scaler.pkl')
        data = pd.read_csv('final_segments.csv')
        # Ensure the Segment column is mapped correctly for deployment visualization
        data['Segment'] = data['Cluster'].map(CLUSTER_NAMES).fillna('Other')
        return rf_model, kmeans, scaler, data
    except Exception as e:
        st.error(f"Error loading assets. Please ensure all .pkl and final_segments.csv files are in the same directory: {e}")
        st.stop()

rf_model, kmeans, scaler, rfm_data = load_assets()

# --- Page Setup ---
st.set_page_config(
    page_title="RFM-Plus Predictive Playbook",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- SIDEBAR: Live Prediction and Filtering ---

with st.sidebar:
    st.header("1. Filter Segments")
    selected_segments = st.multiselect(
        "Select Segments to View:",
        options=rfm_data['Segment'].unique(),
        default=rfm_data['Segment'].unique()
    )

    filtered_data = rfm_data[rfm_data['Segment'].isin(selected_segments)]
    st.markdown(f"**Showing {len(filtered_data):,} of {len(rfm_data):,} Customers**")
    st.markdown("---")

    # --- Live Prediction Tool ---
    st.header("2. Live Purchase Prediction 🔮")
    st.markdown("Test a new customer profile using the **Random Forest Model**.")
    
    with st.form("prediction_form"):
        # We need Recency, Frequency, and Net_Monetary for a basic live input
        r_input = st.number_input("Recency (Days)", min_value=1, value=30, help="Days since last purchase.")
        f_input = st.number_input("Frequency (Count)", min_value=1, value=5, help="Number of purchases.")
        m_input = st.number_input("Net Monetary ($)", min_value=1.0, value=500.0, help="Total spend after returns.")
        
        submitted = st.form_submit_button("Predict Likelihood & Segment")
        
        if submitted:
            # Create a placeholder input vector matching the structure of the training data (FEATURES)
            # Use average values for the features we don't prompt the user for
            avg_features = rfm_data[FEATURES].drop(columns=['Recency', 'Frequency', 'Net_Monetary']).mean().to_dict()
            
            # Construct the input vector
            input_vector = np.array([[
                r_input, f_input, m_input, 
                avg_features['Discount_Rate'], avg_features['Web_Recency_Days'], 
                avg_features['NPS_Score'], avg_features['Support_Ticket_Count'],
                avg_features['Customer_Lifetime_Days']
            ]])
            
            # Scale the input using the saved scaler
            input_scaled = scaler.transform(input_vector)
            
            # Predict Probability and Cluster
            prob = rf_model.predict_proba(input_scaled)[0, 1]
            cluster_id = kmeans.predict(input_scaled)[0]
            
            st.success("Prediction Complete:")
            st.metric("Purchase Probability", f"{prob*100:.1f}%")
            st.info(f"Assigned Segment: **{CLUSTER_NAMES.get(cluster_id, 'Undefined')}**")


# --- MAIN DASHBOARD CONTENT ---

st.title("RFM-Plus: Integrated Predictive Marketing Playbook 📈")
st.markdown("A dynamic customer intelligence platform using AI-driven segmentation to optimize marketing strategy.")
st.markdown("---")

# --- B. Executive Summary (KPIs) ---
col1, col2, col3, col4 = st.columns(4)

total_revenue = filtered_data['Monetary'].sum() / 1_000_000
avg_recency = filtered_data['Recency'].mean()
at_risk_count = filtered_data[filtered_data['Segment'].str.contains('At-Risk')]['Customer_ID'].count()
avg_nps = filtered_data['NPS_Score'].mean()

col1.metric("Total Revenue (M)", f"${total_revenue:,.2f}M")
col2.metric("Avg. Recency (Days)", f"{avg_recency:,.0f} days", delta=f"{rfm_data['Recency'].median() - avg_recency:,.0f}", delta_color="inverse")
col3.metric("Avg. NPS Score", f"{avg_nps:.1f}")
col4.metric("At-Risk Customers", f"{at_risk_count:,}")

st.markdown("---")

# --- C. Tabbed Analysis: Deep Dive ---
tab1, tab2, tab3 = st.tabs(["📊 Segments Overview", "🗺️ Visual Cluster Validation", "💡 Predictive & Optimization Strategy"])

with tab1:
    st.header("Segment Distribution & Profiles")
    c1, c2 = st.columns(2)

    with c1:
        # Pie Chart: Segment Distribution
        segment_counts = filtered_data['Segment'].value_counts().reset_index()
        segment_counts.columns = ['Segment', 'Count']
        fig_pie = px.pie(
            segment_counts, 
            names='Segment', 
            values='Count', 
            title='Customer Segment Volume',
            color='Segment',
            hole=0.3
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.subheader("Segment Feature Profiles")
        # Profile Table: Mean values of RFM-Plus features by segment
        profile_df = filtered_data.groupby('Segment')[['Recency', 'Frequency', 'Net_Monetary', 'Discount_Rate', 'NPS_Score', 'Support_Ticket_Count']].mean().reset_index()
        profile_df.set_index('Segment', inplace=True)
        profile_df.columns = ['Avg Recency (Days)', 'Avg Frequency (Count)', 'Avg Net Spend ($)', 'Avg Discount Rate (%)', 'Avg NPS', 'Avg Tickets']
        profile_df = profile_df.style.format({
            'Avg Net Spend ($)': '${:,.2f}', 
            'Avg Discount Rate (%)': '{:.2%}',
            'Avg NPS': '{:.1f}',
            'Avg Recency (Days)': '{:,.0f}'
        })
        st.dataframe(profile_df, use_container_width=True)


with tab2:
    st.header("Visual Cluster Validation (R vs M)")
    # 3D Scatter Plot (using Plotly for interactivity)
    fig_scatter = px.scatter(
        filtered_data,
        x='Recency',
        y='Net_Monetary',
        color='Segment',
        size='Frequency',
        hover_data=['Customer_ID', 'NPS_Score', 'Discount_Rate'],
        title="Recency vs. Net Monetary Value, Colored by Segment (Size=Frequency)",
        log_y=True # Use log scale for Monetary value for better distribution
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


with tab3:
    st.header("Optimization & Acquisition ROI 💡")
    
    col_pred, col_acq = st.columns(2)
    
    with col_pred:
        st.subheader("Predictive Churn Risk Distribution")
        # Histogram of purchase probability scores
        fig_prob = px.histogram(
            filtered_data, 
            x='Purchase_Probability', 
            nbins=30, 
            title='Distribution of Purchase Probability Score',
            color_discrete_sequence=['#4CAF50']
        )
        st.plotly_chart(fig_prob, use_container_width=True)
        st.markdown(
            "**Insight:** The majority of customers fall into the low-to-moderate probability range. The tail of low-probability scores are ideal $\mathbf{churn\ targets}$."
        )

    with col_acq:
        st.subheader("Acquisition Channel Performance")
        # Bar Chart showing Acquisition Channel performance
        acq_perf = filtered_data.groupby('Acquisition_Channel')['Net_Monetary'].mean().reset_index()
        fig_acq = px.bar(
            acq_perf,
            x='Acquisition_Channel',
            y='Net_Monetary',
            title="Avg. Net Monetary Value by Acquisition Channel",
            color='Net_Monetary',
            color_continuous_scale='Viridis'
        )
        st.plotly_chart(fig_acq, use_container_width=True)
        st.markdown(
            "**Insight:** This links acquisition data to **true profitability**, identifying which campaigns yield the highest net-value customers."
        )
        
    st.markdown("---")

    # --- Actionable Strategy Summary ---
    st.subheader("Strategic Playbook Summary")
    st.markdown("""
        The AI-driven segmentation allows for highly personalized campaigns. Use the following strategies based on segment profile:
        - **Champions 👑:** Highest value, lowest friction. **Action:** Exclusivity, loyalty programs, early access to new products.
        - **At-Risk 🚨:** High spend, high Recency, high Support Count. **Action:** Immediate, personalized service check-in, high-value retention offers (e.g., free shipping).
        - **Lapsed 💤:** Low Recency/Frequency/Monetary. **Action:** Minimal spend, broad re-engagement email campaigns with deep discounts.
    """)