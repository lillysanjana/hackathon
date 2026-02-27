"""
app.py – Instant Motor Claim Estimator
Enterprise-grade Streamlit UI for car damage assessment.

Run:  streamlit run app.py
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import uuid
import plotly.graph_objects as go

from damage_detector import detect_damage
from cost_estimator import estimate_cost
from fraud_checker import check_fraud
from report_generator import generate_pdf
from config import CAR_TYPES, SEVERITY_LEVELS

# ──────────────────────────────────────────────
#  Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="AutoClaim AI — Instant Motor Claim Estimator",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
#  Custom CSS for enterprise look
# ──────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ───────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Header banner ────────────────────── */
.hero-banner {
    background: linear-gradient(135deg, #FF6B35 0%, #F7C948 50%, #FF6B35 100%);
    background-size: 200% 200%;
    animation: gradientShift 6s ease infinite;
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(255,107,53,0.25);
}
@keyframes gradientShift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.hero-banner h1 {
    color: #fff; margin: 0; font-size: 2rem; font-weight: 800;
    letter-spacing: -0.5px;
}
.hero-banner p {
    color: rgba(255,255,255,0.9); margin: 0.3rem 0 0 0; font-size: 1rem;
}

/* ── Glass cards ──────────────────────── */
.glass-card {
    background: rgba(26, 31, 46, 0.85);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: transform 0.2s, box-shadow 0.2s;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.3);
}

/* ── Metric cards ─────────────────────── */
.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 140px;
    background: rgba(26, 31, 46, 0.9);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px; padding: 1.2rem; text-align: center;
}
.metric-card .label { font-size: 0.75rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 1px; }
.metric-card .value { font-size: 1.6rem; font-weight: 700; margin-top: 0.3rem; }
.metric-card .value.green  { color: #22C55E; }
.metric-card .value.orange { color: #F59E0B; }
.metric-card .value.red    { color: #EF4444; }
.metric-card .value.brand  { color: #FF6B35; }

/* ── Severity badges ──────────────────── */
.badge {
    display: inline-block; padding: 3px 12px; border-radius: 20px;
    font-size: 0.78rem; font-weight: 600; letter-spacing: 0.5px;
}
.badge-minor    { background: rgba(34,197,94,0.15);  color: #22C55E; }
.badge-moderate { background: rgba(245,158,11,0.15); color: #F59E0B; }
.badge-severe   { background: rgba(239,68,68,0.15);  color: #EF4444; }

/* ── Risk gauge ───────────────────────── */
.risk-low    { color: #22C55E; }
.risk-medium { color: #F59E0B; }
.risk-high   { color: #EF4444; }

/* ── Pre-approved highlight ───────────── */
.pre-approved {
    background: linear-gradient(135deg, rgba(34,197,94,0.12) 0%, rgba(34,197,94,0.04) 100%);
    border: 2px solid rgba(34,197,94,0.4);
    border-radius: 14px; padding: 1.5rem; text-align: center;
    margin: 1rem 0;
}
.pre-approved .amount {
    font-size: 2.4rem; font-weight: 800; color: #22C55E;
}
.pre-approved .sub {
    font-size: 0.85rem; color: #9CA3AF; margin-top: 0.2rem;
}

/* ── Table styling ────────────────────── */
.styled-table {
    width: 100%; border-collapse: separate; border-spacing: 0;
    border-radius: 10px; overflow: hidden;
}
.styled-table th {
    background: rgba(255,107,53,0.15); color: #FF6B35;
    padding: 10px 14px; text-align: left; font-size: 0.8rem;
    text-transform: uppercase; letter-spacing: 0.8px;
}
.styled-table td {
    padding: 10px 14px; border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 0.9rem;
}
.styled-table tr:last-child td { border-bottom: none; }
.styled-table tr:hover td { background: rgba(255,255,255,0.03); }

/* ── Sidebar polish ───────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1117 0%, #141824 100%);
}

/* ── Hide default Streamlit brand ─────── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Hero Banner
# ──────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
    <h1>🚗 AutoClaim AI</h1>
    <p>Instant Motor Claim Estimator — From 7 days to 30 seconds</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
#  Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Claim Setup")
    st.markdown("---")

    car_type = st.selectbox("🚘 Vehicle Type", CAR_TYPES, index=0)

    uploaded_file = st.file_uploader(
        "📷 Upload Vehicle Photo",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="Upload a clear photo of the damaged vehicle.",
    )

    st.markdown("---")
    analyze_btn = st.button("🔍  Analyze Damage", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown(
        "<small style='color:#6B7280;'>"
        "Powered by OpenCV · YOLOv8-ready<br>"
        "Built for hackathon demo"
        "</small>",
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────
#  Main logic
# ──────────────────────────────────────────────
if uploaded_file and analyze_btn:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    pil_image = Image.open(uploaded_file)

    claim_id = f"CLM-{uuid.uuid4().hex[:6].upper()}"

    # ── Progress animation ────────────────────
    progress_bar = st.progress(0, text="🔍 Initializing AI engine...")
    import time

    progress_bar.progress(15, text="📸 Pre-processing image...")
    time.sleep(0.3)

    progress_bar.progress(35, text="🧠 Running damage detection...")
    annotated_img, detections = detect_damage(image_bgr)
    time.sleep(0.3)

    progress_bar.progress(60, text="💰 Estimating repair costs...")
    cost = estimate_cost(detections, car_type)
    time.sleep(0.2)

    progress_bar.progress(80, text="🔍 Running fraud checks...")
    fraud = check_fraud(pil_image, claim_id)
    time.sleep(0.2)

    progress_bar.progress(95, text="📄 Generating report...")
    pdf_bytes = generate_pdf(annotated_img, detections, cost, fraud, claim_id)
    time.sleep(0.2)

    progress_bar.progress(100, text="✅ Analysis complete!")
    time.sleep(0.5)
    progress_bar.empty()

    # ── Quick stats row ───────────────────────
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="label">Claim ID</div>
            <div class="value brand">{claim_id}</div>
        </div>
        <div class="metric-card">
            <div class="label">Parts Damaged</div>
            <div class="value orange">{len(detections)}</div>
        </div>
        <div class="metric-card">
            <div class="label">Total Estimate</div>
            <div class="value red">${cost.total:,.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">Pre-Approved</div>
            <div class="value green">${cost.pre_approved:,.2f}</div>
        </div>
        <div class="metric-card">
            <div class="label">Fraud Risk</div>
            <div class="value risk-{fraud.risk_level.lower()}">{fraud.risk_level}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📸 Detection", "📊 Assessment", "🔍 Fraud Check", "📄 Report"
    ])

    # ── TAB 1: Detection ─────────────────────
    with tab1:
        col_orig, col_det = st.columns(2)
        with col_orig:
            st.markdown("#### Original Image")
            rgb_orig = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            st.image(rgb_orig, use_container_width=True)
        with col_det:
            st.markdown("#### AI-Detected Damage")
            rgb_ann = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
            st.image(rgb_ann, use_container_width=True)

        # Detection list
        st.markdown("#### Detected Damage Regions")
        for i, det in enumerate(detections, 1):
            sev_class = det.severity.lower()
            st.markdown(f"""
            <div class="glass-card" style="padding:1rem 1.3rem;">
                <strong>{i}. {det.part_name}</strong> &nbsp;
                <span class="badge badge-{sev_class}">{SEVERITY_LEVELS[det.severity]['emoji']} {det.severity}</span>
                &nbsp; | &nbsp; Confidence: <strong>{det.confidence:.0%}</strong>
                &nbsp; | &nbsp; Area: <strong>{det.area_pct:.1f}%</strong>
            </div>
            """, unsafe_allow_html=True)

    # ── TAB 2: Assessment ────────────────────
    with tab2:
        col_table, col_chart = st.columns([3, 2])

        with col_table:
            st.markdown("#### 💰 Cost Breakdown")
            table_rows = ""
            for item in cost.line_items:
                sev_class = item.severity.lower()
                table_rows += f"""
                <tr>
                    <td>{item.part}</td>
                    <td><span class="badge badge-{sev_class}">{item.severity}</span></td>
                    <td>${item.base_cost:,.2f}</td>
                    <td><strong>${item.adjusted_cost:,.2f}</strong></td>
                </tr>"""

            st.markdown(f"""
            <table class="styled-table">
                <thead>
                    <tr><th>Part</th><th>Severity</th><th>Base Cost</th><th>Adjusted Cost</th></tr>
                </thead>
                <tbody>{table_rows}</tbody>
            </table>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style="margin-top:1rem; text-align:right; font-size:0.9rem; color:#9CA3AF;">
                Subtotal: ${cost.subtotal:,.2f} &nbsp;|&nbsp; GST (18%): ${cost.tax:,.2f}
            </div>
            """, unsafe_allow_html=True)

        with col_chart:
            st.markdown("#### 📊 Damage Distribution")
            labels = [item.part for item in cost.line_items]
            values = [item.adjusted_cost for item in cost.line_items]
            colors = []
            for item in cost.line_items:
                c = SEVERITY_LEVELS.get(item.severity, {}).get("color", "#888")
                colors.append(c)

            fig = go.Figure(data=[go.Pie(
                labels=labels, values=values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color="#0E1117", width=2)),
                textinfo="label+percent",
                textfont=dict(size=12, color="#FAFAFA"),
            )])
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                margin=dict(t=20, b=20, l=20, r=20),
                height=320,
                annotations=[dict(
                    text=f"${cost.total:,.0f}",
                    x=0.5, y=0.5, font_size=22, font_color="#FF6B35",
                    showarrow=False, font=dict(weight="bold"),
                )],
            )
            st.plotly_chart(fig, use_container_width=True)

        # Pre-approved amount card
        st.markdown(f"""
        <div class="pre-approved">
            <div class="sub">✅ PRE-APPROVED CLAIM AMOUNT</div>
            <div class="amount">${cost.pre_approved:,.2f}</div>
            <div class="sub">Based on {car_type} vehicle type · {len(detections)} damaged parts</div>
        </div>
        """, unsafe_allow_html=True)

    # ── TAB 3: Fraud Check ───────────────────
    with tab3:
        col_gauge, col_flags = st.columns([1, 2])

        with col_gauge:
            st.markdown("#### 🛡️ Risk Score")
            risk_color_map = {"Low": "#22C55E", "Medium": "#F59E0B", "High": "#EF4444"}
            gauge_color = risk_color_map.get(fraud.risk_level, "#888")

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=fraud.risk_score,
                title={"text": f"Risk: {fraud.risk_level}", "font": {"color": gauge_color, "size": 18}},
                number={"font": {"color": gauge_color, "size": 42}},
                gauge=dict(
                    axis=dict(range=[0, 100], tickcolor="#555"),
                    bar=dict(color=gauge_color),
                    bgcolor="rgba(26,31,46,0.5)",
                    borderwidth=0,
                    steps=[
                        dict(range=[0, 25],  color="rgba(34,197,94,0.1)"),
                        dict(range=[25, 50], color="rgba(245,158,11,0.1)"),
                        dict(range=[50, 100],color="rgba(239,68,68,0.1)"),
                    ],
                ),
            ))
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                height=260,
                margin=dict(t=40, b=10, l=30, r=30),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_flags:
            st.markdown("#### 🚩 Fraud Indicators")
            for flag in fraud.flags:
                st.markdown(f"""
                <div class="glass-card" style="padding:0.8rem 1.2rem;">
                    {flag}
                </div>
                """, unsafe_allow_html=True)

            if fraud.metadata:
                with st.expander("📋 Image Metadata (EXIF)"):
                    for k, v in list(fraud.metadata.items())[:15]:
                        st.text(f"{k}: {v}")

    # ── TAB 4: Report Download ───────────────
    with tab4:
        st.markdown("#### 📄 Claim Report")
        st.markdown(f"""
        <div class="glass-card">
            <p>Your professional PDF report is ready for download.</p>
            <ul>
                <li><strong>Claim ID:</strong> {claim_id}</li>
                <li><strong>Vehicle:</strong> {car_type}</li>
                <li><strong>Parts Damaged:</strong> {len(detections)}</li>
                <li><strong>Total Estimate:</strong> ${cost.total:,.2f}</li>
                <li><strong>Pre-Approved:</strong> ${cost.pre_approved:,.2f}</li>
                <li><strong>Risk Level:</strong> {fraud.risk_level}</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.download_button(
            label="⬇️  Download PDF Report",
            data=pdf_bytes,
            file_name=f"{claim_id}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
            type="primary",
        )

elif not uploaded_file:
    # ── Landing state ─────────────────────────
    st.markdown("""
    <div style="text-align:center; padding:4rem 2rem;">
        <div style="font-size:5rem; margin-bottom:1rem;">📸</div>
        <h2 style="color:#FAFAFA; font-weight:700;">Upload a Vehicle Photo to Begin</h2>
        <p style="color:#9CA3AF; max-width:500px; margin:0.8rem auto;">
            Our AI will automatically detect damaged areas, estimate repair costs,
            and run fraud checks — all in under 30 seconds.
        </p>
        <div class="metric-row" style="justify-content:center; margin-top:2rem;">
            <div class="metric-card" style="max-width:160px;">
                <div class="value brand">🧠</div>
                <div class="label">AI Detection</div>
            </div>
            <div class="metric-card" style="max-width:160px;">
                <div class="value green">💰</div>
                <div class="label">Cost Estimate</div>
            </div>
            <div class="metric-card" style="max-width:160px;">
                <div class="value orange">🔍</div>
                <div class="label">Fraud Check</div>
            </div>
            <div class="metric-card" style="max-width:160px;">
                <div class="value red">📄</div>
                <div class="label">PDF Report</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
