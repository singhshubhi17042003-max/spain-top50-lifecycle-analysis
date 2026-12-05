import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Spain Top 50 Lifecycle & Rotation Analysis",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 Content Maturity, Release Lifecycle & Playlist Rotation Analysis")
st.markdown("**Atlantic Recording Corporation — Spain Top 50 Songs Intelligence Dashboard**")
st.markdown("---")

# ---------------------------------------------------------
# 2. DATA LOADING & LIFECYCLE ENGINEERING
# ---------------------------------------------------------
@st.cache_data
def load_and_process_data():
    df = pd.read_csv("Atlantic_Spain.csv")
    df['date'] = pd.to_datetime(df['date'], format='mixed', dayfirst=True)
    df['position'] = pd.to_numeric(df['position'], errors='coerce')
    df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce')
    df['duration_ms'] = pd.to_numeric(df['duration_ms'], errors='coerce')
    df['duration_min'] = (df['duration_ms'] / 60000).round(2)
    df['is_explicit'] = df['is_explicit'].astype(str).str.upper().map({'TRUE': 'Explicit', 'FALSE': 'Clean'}).fillna('Clean')
    df['album_type'] = df['album_type'].astype(str).str.capitalize()
    df['track_id'] = df['song'].astype(str) + " — " + df['artist'].astype(str)

    # Sort chronologically
    df = df.sort_values(['track_id', 'date']).reset_index(drop=True)

    # Song-level lifecycle metrics
    lifecycle = df.groupby(['track_id', 'song', 'artist', 'album_type', 'is_explicit', 'album_cover_url'], as_index=False).agg(
        entry_date=('date', 'min'),
        exit_date=('date', 'max'),
        total_days=('date', 'nunique'),
        peak_position=('position', 'min'),
        avg_position=('position', 'mean'),
        avg_popularity=('popularity', 'mean'),
        duration_min=('duration_min', 'first'),
        total_tracks=('total_tracks', 'first')
    )

    # Peak date & time to peak
    peak_dates = df.loc[df.groupby('track_id')['position'].idxmin()][['track_id', 'date']].rename(columns={'date': 'peak_date'})
    lifecycle = lifecycle.merge(peak_dates, on='track_id', how='left')
    lifecycle['time_to_peak_days'] = (lifecycle['peak_date'] - lifecycle['entry_date']).dt.days
    lifecycle['avg_position'] = lifecycle['avg_position'].round(1)
    lifecycle['avg_popularity'] = lifecycle['avg_popularity'].round(1)

    # Lifecycle Stage Classification
    def classify_stage(row):
        if row['total_days'] <= 3:
            return "1. New Entry / Short-Lived"
        elif row['peak_position'] <= 10 and row['total_days'] >= 21:
            return "3. Peak & Sustained Hit"
        elif row['time_to_peak_days'] > 3 and row['peak_position'] <= 20:
            return "2. Growth (Climbing)"
        elif row['total_days'] >= 14 and row['peak_position'] > 10:
            return "4. Mature / Steady Performer"
        else:
            return "5. Decline / Rotational"

    lifecycle['lifecycle_stage'] = lifecycle.apply(classify_stage, axis=1)

    # Daily Churn & Rotation Metrics
    dates_sorted = sorted(df['date'].unique())
    churn_records = []
    prev_songs = set()
    for i, d in enumerate(dates_sorted):
        curr_songs = set(df[df['date'] == d]['track_id'])
        if i == 0:
            entries = len(curr_songs)
            exits = 0
            churn_rate = 0.0
        else:
            entries = len(curr_songs - prev_songs)
            exits = len(prev_songs - curr_songs)
            churn_rate = round((entries / len(curr_songs)) * 100, 1) if len(curr_songs) > 0 else 0.0
        churn_records.append({'date': d, 'new_entries': entries, 'exits': exits, 'churn_rate_pct': churn_rate})
        prev_songs = curr_songs

    churn_df = pd.DataFrame(churn_records)
    return df, lifecycle, churn_df

df, lifecycle, churn_df = load_and_process_data()

# ---------------------------------------------------------
# 3. SIDEBAR FILTERS
# ---------------------------------------------------------
st.sidebar.header("🎛️ Filter Controls")

min_date, max_date = df['date'].min().date(), df['date'].max().date()
date_range = st.sidebar.date_input("Select Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

maturity_filter = st.sidebar.multiselect("Content Maturity", options=["Explicit", "Clean"], default=["Explicit", "Clean"])
album_filter = st.sidebar.multiselect("Release Type (Album Type)", options=sorted(lifecycle['album_type'].unique()), default=sorted(lifecycle['album_type'].unique()))
stage_filter = st.sidebar.multiselect("Lifecycle Stage", options=sorted(lifecycle['lifecycle_stage'].unique()), default=sorted(lifecycle['lifecycle_stage'].unique()))

# Apply filters
if isinstance(date_range, tuple) and len(date_range) == 2:
    df_filtered = df[(df['date'].dt.date >= date_range[0]) & (df['date'].dt.date <= date_range[1])]
    churn_filtered = churn_df[(churn_df['date'].dt.date >= date_range[0]) & (churn_df['date'].dt.date <= date_range[1])]
else:
    df_filtered = df.copy()
    churn_filtered = churn_df.copy()

life_filtered = lifecycle[
    (lifecycle['is_explicit'].isin(maturity_filter)) &
    (lifecycle['album_type'].isin(album_filter)) &
    (lifecycle['lifecycle_stage'].isin(stage_filter))
]

# ---------------------------------------------------------
# 4. TOP KPI SUMMARY CARDS
# ---------------------------------------------------------
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Unique Tracks Analyzed", f"{len(life_filtered)}")
col2.metric("Avg Playlist Longevity", f"{life_filtered['total_days'].mean():.1f} Days" if len(life_filtered) else "0 Days")
col3.metric("Avg Time to Peak", f"{life_filtered['time_to_peak_days'].mean():.1f} Days" if len(life_filtered) else "0 Days")
col4.metric("Avg Daily Churn Rate", f"{churn_filtered['churn_rate_pct'].mean():.1f}%" if len(churn_filtered) else "0%")
explicit_share = (life_filtered['is_explicit'] == 'Explicit').mean() * 100 if len(life_filtered) else 0
col5.metric("Explicit Content Share", f"{explicit_share:.1f}%")

st.markdown("---")

# ---------------------------------------------------------
# 5. DASHBOARD TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Song Lifecycle Visualizer",
    "🔄 Playlist Churn & Entry/Exit Flow",
    "🔞 Content Maturity & Release Analysis",
    "🏆 Lifecycle Stage & Track Explorer"
])

# TAB 1: Song Lifecycle Trajectory
with tab1:
    st.subheader("Individual Song Chart Trajectory (Rank Over Time)")
    top_tracks = life_filtered.sort_values(['total_days', 'peak_position'], ascending=[False, True])['track_id'].tolist()
    selected_tracks = st.multiselect(
        "Select Songs to Compare Chart Positions (Rank 1 = Top):",
        options=top_tracks,
        default=top_tracks[:3] if len(top_tracks) >= 3 else top_tracks
    )
    if selected_tracks:
        traj_df = df_filtered[df_filtered['track_id'].isin(selected_tracks)]
        fig_traj = px.line(
            traj_df, x='date', y='position', color='track_id', markers=True,
            title="Daily Chart Position Trajectory (Lower Rank = Higher Chart Position)",
            labels={'date': 'Chart Date', 'position': 'Playlist Position (1–50)', 'track_id': 'Song — Artist'}
        )
        fig_traj.update_yaxes(autorange="reversed", range=[51, 0])
        st.plotly_chart(fig_traj, use_container_width=True)

        # Show album covers & summary for selected songs
        st.markdown("#### Selected Track Lifecycle Cards")
        cols = st.columns(min(len(selected_tracks), 4))
        for idx, trk in enumerate(selected_tracks[:4]):
            row = life_filtered[life_filtered['track_id'] == trk].iloc[0]
            with cols[idx]:
                if pd.notna(row['album_cover_url']) and str(row['album_cover_url']).startswith("http"):
                    st.image(row['album_cover_url'], width=120)
                st.markdown(f"**{row['song']}**")
                st.caption(f"{row['artist']} | {row['is_explicit']} | {row['album_type']}")
                st.write(f"• **Peak Rank:** #{int(row['peak_position'])}")
                st.write(f"• **Days on Chart:** {int(row['total_days'])} days")
                st.write(f"• **Stage:** {row['lifecycle_stage']}")
    else:
        st.info("Please select at least one song above to view its lifecycle trajectory.")

# TAB 2: Playlist Rotation & Churn Analysis
with tab2:
    st.subheader("Daily Playlist Rotation: New Entries vs. Exits")
    c1, c2 = st.columns(2)
    with c1:
        fig_churn = px.line(
            churn_filtered.iloc[1:], x='date', y='churn_rate_pct',
            title="Daily Playlist Churn Rate (%)",
            labels={'date': 'Date', 'churn_rate_pct': 'Churn Rate (%)'}
        )
        st.plotly_chart(fig_churn, use_container_width=True)

    with c2:
        flow_df = churn_filtered.iloc[1:].melt(id_vars='date', value_vars=['new_entries', 'exits'], var_name='Event', value_name='Count')
        fig_flow = px.bar(
            flow_df, x='date', y='Count', color='Event', barmode='group',
            title="Daily Entry vs. Exit Volume",
            color_discrete_map={'new_entries': '#1DB954', 'exits': '#E91429'}
        )
        st.plotly_chart(fig_flow, use_container_width=True)

# TAB 3: Content Maturity & Album Type Comparison
with tab3:
    st.subheader("Explicit vs. Clean & Single vs. Album Performance")
    col_a, col_b = st.columns(2)

    with col_a:
        mat_summary = life_filtered.groupby('is_explicit', as_index=False).agg(
            Track_Count=('track_id', 'count'),
            Avg_Days_on_Chart=('total_days', 'mean'),
            Avg_Peak_Rank=('peak_position', 'mean'),
            Avg_Popularity=('avg_popularity', 'mean')
        ).round(2)
        fig_mat = px.bar(
            mat_summary, x='is_explicit', y=['Avg_Days_on_Chart', 'Avg_Peak_Rank'],
            barmode='group', title="Explicit vs. Clean: Longevity vs. Peak Position",
            labels={'value': 'Metric Value', 'is_explicit': 'Content Maturity'}
        )
        st.plotly_chart(fig_mat, use_container_width=True)
        st.dataframe(mat_summary, use_container_width=True)

    with col_b:
        alb_summary = life_filtered.groupby('album_type', as_index=False).agg(
            Track_Count=('track_id', 'count'),
            Avg_Days_on_Chart=('total_days', 'mean'),
            Avg_Peak_Rank=('peak_position', 'mean'),
            Avg_Duration_Min=('duration_min', 'mean')
        ).round(2)
        fig_alb = px.bar(
            alb_summary, x='album_type', y=['Avg_Days_on_Chart', 'Avg_Peak_Rank'],
            barmode='group', title="Release Type (Single vs. Album): Longevity vs. Peak",
            labels={'value': 'Metric Value', 'album_type': 'Release Type'}
        )
        st.plotly_chart(fig_alb, use_container_width=True)
        st.dataframe(alb_summary, use_container_width=True)

# TAB 4: Lifecycle Stage Distribution & Explorer
with tab4:
    st.subheader("Song Lifecycle Stage Distribution")
    stage_counts = life_filtered['lifecycle_stage'].value_counts().reset_index()
    stage_counts.columns = ['Lifecycle Stage', 'Song Count']
    fig_stage = px.pie(stage_counts, names='Lifecycle Stage', values='Song Count', hole=0.4, title="Proportion of Songs by Lifecycle Stage")
    st.plotly_chart(fig_stage, use_container_width=True)

    st.subheader("Complete Song Lifecycle Table")
    display_cols = ['song', 'artist', 'is_explicit', 'album_type', 'entry_date', 'exit_date', 'total_days', 'peak_position', 'time_to_peak_days', 'lifecycle_stage']
    st.dataframe(life_filtered[display_cols].sort_values('total_days', ascending=False), use_container_width=True)
