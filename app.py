# =============================================================================
# Zomato Restaurant Intelligence System – FINAL CORRECTED (no table booking)
# Dark theme, icons, recommender with distinct restaurant names
# =============================================================================

import sqlite3
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
import plotly.express as px
import os

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Zomato Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- BLACK THEME CSS ----------
st.markdown("""
<style>
    .stApp { background-color: #000000 !important; }
    [data-testid="stSidebar"] { background-color: #0c0c0c !important; border-right: 1px solid #222; }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    .main .block-container { color: #e0e0e0; }

    .metric-card {
        background: #1a1a1a !important;
        border-radius: 14px;
        padding: 1.4rem 1rem;
        box-shadow: 0 1px 4px rgba(255,255,255,0.04);
        text-align: center;
        transition: 0.2s;
    }
    .metric-card:hover { box-shadow: 0 4px 12px rgba(255,255,255,0.08); transform: translateY(-2px); }
    .metric-label { font-size: 0.8rem; font-weight: 500; color: #b0b0b0; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.3rem; }
    .metric-value { font-size: 2rem; font-weight: 700; color: #E23744; line-height: 1.1; }
    .metric-sub { font-size: 0.75rem; color: #a0a0a0; margin-top: 0.2rem; }

    .chart-container {
        background: #1a1a1a !important;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.4);
        margin-bottom: 1rem;
    }
    .rec-table-container {
        background: #1a1a1a !important;
        border-radius: 12px;
        padding: 0.8rem;
        margin-top: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.4);
    }

    .stButton > button {
        background: #E23744; color: white; border-radius: 8px; padding: 0.5rem 2rem;
        font-weight: 600; border: none; transition: 0.3s; width: 100%;
    }
    .stButton > button:hover { background: #c92d38; transform: translateY(-1px); }

    h2, h3, h4 { color: #ffffff !important; }
    .stRadio label, .stSelectbox label, .stSlider label { color: #e0e0e0 !important; }

    /* Table styling */
    .stDataFrame thead th { background-color: #E23744 !important; color: white !important; }
    .stDataFrame tbody td { background-color: #1a1a1a !important; color: #e0e0e0; }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 1. DATA LOADING & CLEANING
# -----------------------------------------------------------------------------
@st.cache_data
def load_and_clean_data(csv_path):
    if not os.path.exists(csv_path):
        st.error(f"❌ File '{csv_path}' not found. Place it in the same folder as this script.")
        st.stop()
    df = pd.read_csv(csv_path)
    df.dropna(how='all', inplace=True)
    df.columns = [col.strip().replace('(', '_').replace(')', '_').replace(' ', '_') for col in df.columns]

    rename_map = {'approx_cost_for_two_people_': 'approx_cost', 'listed_in_type_': 'category'}
    missing = [k for k in rename_map if k not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}. Available: {df.columns.tolist()}")
        st.stop()
    df.rename(columns=rename_map, inplace=True)

    df['rate'] = df['rate'].astype(str).str.replace('/5', '', regex=False)
    df['rate'] = pd.to_numeric(df['rate'], errors='coerce')
    df['approx_cost'] = df['approx_cost'].astype(str).str.replace(',', '', regex=False)
    df['approx_cost'] = pd.to_numeric(df['approx_cost'], errors='coerce')
    df.dropna(subset=['rate', 'approx_cost', 'category'], inplace=True)
    df['category'] = df['category'].astype(str)
    df.reset_index(drop=True, inplace=True)
    df['id'] = df.index + 1
    return df

# -----------------------------------------------------------------------------
# 2. DATABASE (SQLite)
# -----------------------------------------------------------------------------
def create_database(df):
    conn = sqlite3.connect(':memory:')
    conn.execute("DROP TABLE IF EXISTS restaurants")
    col_defs = ', '.join([f'"{col}" TEXT' for col in df.columns])
    conn.execute(f"CREATE TABLE restaurants ({col_defs})")
    df.to_sql('restaurants', conn, if_exists='append', index=False)
    conn.commit()
    return conn

# -----------------------------------------------------------------------------
# 3. CONTENT‑BASED RECOMMENDER
# -----------------------------------------------------------------------------
def build_recommender(df):
    cat_dummies = pd.get_dummies(df['category'], prefix='cat')
    cat_features = cat_dummies.values
    cat_names = cat_dummies.columns.tolist()

    cost_scaler = MinMaxScaler()
    cost_scaled = cost_scaler.fit_transform(df[['approx_cost']])

    rating_scaled = (df[['rate']].values - 1.0) / 4.0

    votes_log = np.log1p(df[['votes']].values)
    vote_scaler = MinMaxScaler()
    votes_scaled = vote_scaler.fit_transform(votes_log)

    online_bin = (df['online_order'] == 'Yes').astype(float).values.reshape(-1, 1)
    book_bin   = (df['book_table'] == 'Yes').astype(float).values.reshape(-1, 1)

    feature_matrix = np.hstack([
        cat_features * 3.0,
        cost_scaled * 0.5,
        rating_scaled * 2.0,
        votes_scaled * 0.5,
        online_bin * 0.5,
        book_bin * 0.5
    ])
    similarity = cosine_similarity(feature_matrix)
    return similarity, cost_scaler, vote_scaler, cat_names, feature_matrix

def recommend(df, similarity, cost_scaler, vote_scaler, cat_names, feat_mat,
              user_category, max_cost, min_rating, top_n=5):
    mask = (df['approx_cost'] <= max_cost) & (df['rate'] >= min_rating)
    if user_category and user_category != 'All Types':
        mask &= (df['category'] == user_category)

    filt = df[mask].copy()
    if filt.empty:
        return filt

    ideal_cat = np.zeros(len(cat_names))
    if user_category and user_category != 'All Types':
        cname = f'cat_{user_category}'
        if cname in cat_names:
            ideal_cat[cat_names.index(cname)] = 3.0

    med_cost = filt['approx_cost'].median()
    cost_range = cost_scaler.data_max_[0] - cost_scaler.data_min_[0]
    med_cost_norm = (med_cost - cost_scaler.data_min_[0]) / cost_range if cost_range else 0.5
    med_rating_norm = (filt['rate'].median() - 1.0) / 4.0

    vote_range = vote_scaler.data_max_[0] - vote_scaler.data_min_[0]
    med_votes_norm = ((np.log1p(filt['votes'].median()) - vote_scaler.data_min_[0]) / vote_range) if vote_range else 0.5

    ideal_vec = np.hstack([
        ideal_cat.reshape(1, -1),
        np.array([[med_cost_norm]]),
        np.array([[med_rating_norm]]),
        np.array([[med_votes_norm]]),
        np.array([[0]]), np.array([[0]])
    ])
    sims = cosine_similarity(ideal_vec, feat_mat[filt.index.tolist()])[0]
    filt['similarity'] = sims
    filt.sort_values(['similarity', 'rate'], ascending=False, inplace=True)
    return filt.head(top_n)

# -----------------------------------------------------------------------------
# 4. MAIN APP
# -----------------------------------------------------------------------------
def main():
    df = load_and_clean_data("Zomato-data-.csv")
    conn = create_database(df)
    similarity, cost_scaler, vote_scaler, cat_names, feat_mat = build_recommender(df)

    # ---------- SIDEBAR ----------
    with st.sidebar:
        st.markdown("<h2 style='color:#E23744;'>🍽️ Zomato</h2>", unsafe_allow_html=True)
        st.markdown("<h4 style='color:#ffffff;'>Restaurant Intelligence System</h4>", unsafe_allow_html=True)

        tab = st.radio("📌 Navigation", ["🔍 Restaurant Recommender", "📊 Analytics Dashboard"], index=1)

        st.markdown("---")
        st.markdown("### 🎛️ Filters")
        all_types = ['All Types'] + sorted(df['category'].unique().tolist())
        user_category = st.selectbox("🍜 Restaurant Type", all_types)
        min_rating = st.slider("⭐ Minimum Rating", 1.0, 5.0, 3.5, 0.1)
        max_cost = st.slider("💰 Max Budget for Two (₹)", 100, 2000, 800, 50)

        st.markdown("---")
        get_recs = st.button("🔎 Get Recommendations")

    # ---------- MAIN CONTENT ----------
    # Filtered data for analytics
    filtered_df = df.copy()
    if user_category != 'All Types':
        filtered_df = filtered_df[filtered_df['category'] == user_category]
    filtered_df = filtered_df[(filtered_df['rate'] >= min_rating) & (filtered_df['approx_cost'] <= max_cost)]

    # ---------- ANALYTICS DASHBOARD ----------
    if tab == "📊 Analytics Dashboard":
        st.markdown("<h2 style='color:#ffffff;'>📊 Analytics Dashboard</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color:#aaaaaa;'>Real‑time insights from Zomato dataset</p>", unsafe_allow_html=True)

        if filtered_df.empty:
            st.warning("No restaurants match the current filters.")
            return

        avg_rating = filtered_df['rate'].mean()
        avg_cost = filtered_df['approx_cost'].mean()
        total_filtered = len(filtered_df)
        online_pct = (filtered_df['online_order'] == 'Yes').mean() * 100

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">📊 Average Rating</div>
                <div class="metric-value">{avg_rating:.2f} <span style='font-size:1rem; color:#b0b0b0;'>/5.0</span></div>
                <div class="metric-sub">Based on {total_filtered} restaurants</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">💰 Average Cost for Two</div>
                <div class="metric-value">₹{avg_cost:.0f}</div>
                <div class="metric-sub">Budget friendly</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">🏪 Total Restaurants</div>
                <div class="metric-value">{total_filtered}</div>
                <div class="metric-sub">In Dataset · 100% Coverage</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">🛵 Online Orders</div>
                <div class="metric-value">{online_pct:.0f}%</div>
                <div class="metric-sub">of restaurants</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Row 1: Scatter + Rating Distribution
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
            st.markdown("#### Cost for Two vs Rating")
            fig_scatter = px.scatter(filtered_df, x='approx_cost', y='rate',
                                     color_discrete_sequence=['#E23744'],
                                     labels={'approx_cost':'Cost for Two (₹)', 'rate':'Rating'},
                                     template='plotly_dark')
            fig_scatter.update_traces(marker=dict(size=7, opacity=0.8))
            fig_scatter.update_layout(height=400, paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a',
                                      font=dict(color='#ffffff'), xaxis=dict(gridcolor='#444'), yaxis=dict(gridcolor='#444'))
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
            st.markdown("#### Rating Distribution")
            bins = np.arange(1.0, 5.1, 0.5)
            labels = [f"{b:.1f}" for b in bins[:-1]]
            filtered_df['rate_bin'] = pd.cut(filtered_df['rate'], bins=bins, labels=labels, include_lowest=True)
            count_df = filtered_df.groupby('rate_bin', observed=False).size().reset_index(name='count')
            fig_bar_rating = px.bar(count_df, x='rate_bin', y='count',
                                    color_discrete_sequence=['#E23744'],
                                    labels={'rate_bin':'Rating', 'count':'Frequency'},
                                    template='plotly_dark')
            fig_bar_rating.update_layout(height=400, paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a',
                                         font=dict(color='#ffffff'), xaxis=dict(gridcolor='#444'), yaxis=dict(gridcolor='#444'))
            st.plotly_chart(fig_bar_rating, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Row 2: Top Restaurant Types + Online Order vs Rating
        col3, col4 = st.columns(2)
        with col3:
            st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
            st.markdown("#### Most Common Restaurant Types")
            top_types = filtered_df['category'].value_counts().nlargest(10).reset_index()
            top_types.columns = ['category', 'count']
            fig_types = px.bar(top_types, y='category', x='count', orientation='h',
                               color_discrete_sequence=['#E23744'],
                               labels={'category':'', 'count':'Frequency'},
                               template='plotly_dark')
            fig_types.update_layout(height=400, paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a',
                                    font=dict(color='#ffffff'), xaxis=dict(gridcolor='#444'), yaxis=dict(gridcolor='#444'))
            st.plotly_chart(fig_types, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col4:
            st.markdown("<div class='chart-container'>", unsafe_allow_html=True)
            st.markdown("#### Online Order vs Average Rating")
            online_avg = filtered_df.groupby('online_order')['rate'].mean().reset_index()
            fig_online = px.bar(online_avg, x='online_order', y='rate', color='online_order',
                                color_discrete_map={'Yes':'#E23744', 'No':'#30694B'},
                                labels={'online_order':'Online Order', 'rate':'Average Rating'},
                                template='plotly_dark')
            fig_online.update_layout(height=400, paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a',
                                     font=dict(color='#ffffff'), showlegend=False,
                                     xaxis=dict(gridcolor='#444'), yaxis=dict(gridcolor='#444'))
            st.plotly_chart(fig_online, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # ---------- RESTAURANT RECOMMENDER ----------
    elif tab == "🔍 Restaurant Recommender":
        if get_recs or ('last_recs' not in st.session_state):
            with st.spinner('🔎 Finding the best restaurants for you...'):
                recs = recommend(df, similarity, cost_scaler, vote_scaler, cat_names, feat_mat,
                                 user_category, max_cost, min_rating)
                st.session_state.last_recs = recs
        else:
            recs = st.session_state.last_recs

        if recs.empty:
            st.warning("No restaurants match your criteria.")
        else:
            st.markdown("<h2 style='color:#ffffff;'>🏆 Top Restaurants (by Match Quality)</h2>", unsafe_allow_html=True)

            # *** FIX: Append category to restaurant name for display ***
            recs_disp = recs[['name', 'category', 'rate', 'votes', 'approx_cost', 'similarity']].copy()
            recs_disp['Restaurant Name'] = recs_disp['name'] + ' (' + recs_disp['category'] + ')'
            recs_disp.drop(['name', 'category'], axis=1, inplace=True)
            recs_disp = recs_disp[['Restaurant Name', 'rate', 'votes', 'approx_cost', 'similarity']]
            recs_disp.columns = ['Restaurant Name', 'Rating', 'Votes', 'Cost for Two (₹)', 'Match %']
            recs_disp['Match %'] = (recs_disp['Match %'] * 100).round(0).astype(int)
            recs_disp.reset_index(drop=True, inplace=True)

            st.markdown("<div class='rec-table-container'>", unsafe_allow_html=True)
            formatted = recs_disp.style.format({'Rating': '{:.1f}', 'Cost for Two (₹)': '{:,.0f}', 'Match %': '{:d}'})
            st.dataframe(formatted, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("#### 📊 Match Quality by Restaurant")
            fig_match = px.bar(recs_disp, y='Restaurant Name', x='Match %', orientation='h',
                               color_discrete_sequence=['#E23744'], template='plotly_dark')
            fig_match.update_layout(height=300, paper_bgcolor='#1a1a1a', plot_bgcolor='#1a1a1a',
                                    font=dict(color='#ffffff'), xaxis=dict(gridcolor='#444'), yaxis=dict(gridcolor='#444'))
            st.plotly_chart(fig_match, use_container_width=True)

if __name__ == "__main__":
    main()