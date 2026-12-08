
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go
from pathlib import Path

BASE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AI Temperature Forecasting",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# ออกแบบหน้าเว็บไซต์
# =========================

st.markdown("""
<style>
.stApp {
    background-color: #0f172a;
    color: #f8fafc;
}
[data-testid="stMetricLabel"] p {
    color: #f8fafc !important;
}

[data-testid="stWidgetLabel"] p {
    color: #f8fafc !important;
}
[data-testid="stSidebar"] {
    display: none;
}
[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #334155;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 10px;
    width: 100%;
    padding: 12px;
}
.block-container {
    padding-top: 3rem;
    max-width: 1400px;
}
</style>
""", unsafe_allow_html=True)

# =========================
# โหลดข้อมูลและโมเดล
# =========================

@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model(
        BASE / "best_temperature_model.keras",
        compile=False
    )

    scaler = joblib.load(
        BASE / "temperature_scaler.pkl"
    )

    return model, scaler


@st.cache_data
def load_data():
    data = pd.read_csv(
        BASE / "hatyai_temperature.csv"
    )

    data["Date"] = pd.to_datetime(data["Date"])

    return data.sort_values("Date").reset_index(drop=True)


df = load_data()

model_name = (
    BASE / "best_model_name.txt"
).read_text(encoding="utf-8").strip()

last_date = df["Date"].max()

# =========================
# ส่วนหัวเว็บไซต์
# =========================

st.title("🌤️ AI Temperature Forecasting")

st.subheader("ระบบ AI พยากรณ์อุณหภูมิหาดใหญ่")

st.caption(
    f"Sequential Learning | AI Model: {model_name} "
    "| Historical Data 2021–2025"
)

# =========================
# Dashboard
# =========================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "อุณหภูมิเฉลี่ย",
    f"{df['Temperature'].mean():.2f} °C"
)

c2.metric(
    "อุณหภูมิสูงสุด",
    f"{df['Temperature'].max():.2f} °C"
)

c3.metric(
    "อุณหภูมิต่ำสุด",
    f"{df['Temperature'].min():.2f} °C"
)

c4.metric(
    "จำนวนข้อมูล",
    f"{len(df):,} วัน"
)

st.divider()

# =========================
# ระบบพยากรณ์ด้วยปฏิทิน
# =========================

st.header("📅 พยากรณ์อุณหภูมิด้วย AI")

st.write(
    "เลือกวันที่ต้องการพยากรณ์ "
    "ระบบจะใช้อุณหภูมิย้อนหลัง 30 วัน "
    "ในการคำนวณด้วยโมเดล LSTM"
)

left, right = st.columns([1, 2])

with left:

    selected_date = st.date_input(
        "เลือกวันที่ต้องการพยากรณ์",
        value=(last_date + pd.Timedelta(days=1)).date(),
        min_value=(
            df["Date"].min() + pd.Timedelta(days=30)
        ).date(),
        max_value=(
            last_date + pd.Timedelta(days=30)
        ).date(),
        format="DD/MM/YYYY"
    )

    target_date = pd.Timestamp(selected_date)

    st.info(f"โมเดลที่ใช้งาน: {model_name}")

    predict_button = st.button(
        "🔮 พยากรณ์อุณหภูมิ",
        type="primary"
    )

with right:

    if predict_button:

        with st.spinner("AI กำลังพยากรณ์อุณหภูมิ..."):

            model, scaler = load_resources()

            # ใช้เฉพาะข้อมูลก่อนวันที่เลือก
            historical = df[
                df["Date"] < target_date
            ].copy()

            recent = historical.tail(30).copy()

            if len(recent) < 30:
                st.error("ข้อมูลย้อนหลังไม่เพียงพอ")
                st.stop()

            values = recent[
                ["Temperature"]
            ].to_numpy()

            scaled = scaler.transform(values)

            window = scaled.reshape(1, 30, 1)

            forecast_dates = []
            forecast_values = []

            current_date = (
                recent["Date"].iloc[-1]
                + pd.Timedelta(days=1)
            )

            # พยากรณ์ต่อเนื่องจนถึงวันที่เลือก
            while current_date <= target_date:

                prediction = model.predict(
                    window,
                    verbose=0
                )

                temp = float(
                    scaler.inverse_transform(
                        prediction.reshape(-1, 1)
                    )[0, 0]
                )

                forecast_dates.append(current_date)
                forecast_values.append(temp)

                window = np.concatenate(
                    [
                        window[:, 1:, :],
                        prediction.reshape(1, 1, 1)
                    ],
                    axis=1
                )

                current_date += pd.Timedelta(days=1)

            predicted_temp = forecast_values[-1]

        st.success("พยากรณ์อุณหภูมิสำเร็จ")

        st.metric(
            "อุณหภูมิที่ AI พยากรณ์ได้",
            f"{predicted_temp:.2f} °C"
        )

        st.write(
            "วันที่:",
            target_date.strftime("%d/%m/%Y")
        )

        actual = df.loc[
            df["Date"] == target_date,
            "Temperature"
        ]

        if not actual.empty:

            actual_temp = float(actual.iloc[0])

            st.metric(
                "อุณหภูมิจริง",
                f"{actual_temp:.2f} °C"
            )

            st.write(
                f"ความคลาดเคลื่อน: "
                f"{abs(actual_temp - predicted_temp):.2f} °C"
            )

            st.caption(
                "การพยากรณ์ย้อนหลังเป็นการสาธิต "
                "ไม่ใช่ผลประเมินบน Test Set ทั้งหมด"
            )

        # กราฟผลพยากรณ์
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=recent["Date"],
            y=recent["Temperature"],
            mode="lines+markers",
            name="Historical",
            line=dict(color="#38bdf8")
        ))

        fig.add_trace(go.Scatter(
            x=[recent["Date"].iloc[-1]] + forecast_dates,
            y=[recent["Temperature"].iloc[-1]] + forecast_values,
            mode="lines+markers",
            name="AI Forecast",
            line=dict(
                color="#f97316",
                dash="dash"
            )
        ))

        fig.update_layout(
            template="plotly_dark",
            title="AI Temperature Forecast",
            xaxis_title="Date",
            yaxis_title="Temperature (°C)",
            height=400
        )

        st.plotly_chart(fig)

        result = pd.DataFrame({
            "Date": forecast_dates,
            "Predicted Temperature": forecast_values
        })

        st.download_button(
            "ดาวน์โหลดผลพยากรณ์ CSV",
            result.to_csv(index=False),
            file_name="temperature_forecast.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "กรุณาเลือกวันที่จากปฏิทิน "
            "แล้วกดปุ่มพยากรณ์อุณหภูมิ"
        )

st.warning(
    "ระบบใช้ข้อมูลย้อนหลังถึง 31 ธันวาคม 2025 "
    "ไม่ใช่ข้อมูลสภาพอากาศแบบเรียลไทม์ "
    "การพยากรณ์หลายวันอาจมีความคลาดเคลื่อนสะสม"
)

st.divider()

# =========================
# กราฟอุณหภูมิย้อนหลัง
# =========================

st.header("📈 กราฟอุณหภูมิย้อนหลัง")

year = st.selectbox(
    "เลือกปีที่ต้องการแสดงข้อมูล",
    ["ทั้งหมด", 2021, 2022, 2023, 2024, 2025]
)

if year == "ทั้งหมด":
    chart_df = df
else:
    chart_df = df[df["Date"].dt.year == year]

fig_history = go.Figure()

fig_history.add_trace(go.Scatter(
    x=chart_df["Date"],
    y=chart_df["Temperature"],
    mode="lines",
    name="Temperature",
    line=dict(color="#38bdf8", width=1.5)
))

fig_history.update_layout(
    template="plotly_dark",
    xaxis_title="Date",
    yaxis_title="Temperature (°C)",
    height=450,
    yaxis=dict(autorange=True),
    xaxis=dict(
        rangeslider=dict(visible=True)
    )
)

st.plotly_chart(fig_history)

with st.expander("ดูตารางข้อมูลอุณหภูมิ"):
    st.dataframe(
        chart_df.sort_values(
            "Date", ascending=False
        ),
        use_container_width=True
    )

st.divider()

# =========================
# เปรียบเทียบโมเดล
# =========================

st.header("📊 ประสิทธิภาพของโมเดล AI")

st.write(
    "เปรียบเทียบ Moving Average, "
    "LSTM และ LSTM Tuned"
)

c1, c2 = st.columns(2)

with c1:

    st.subheader("Validation Set")

    validation = pd.read_csv(
        BASE / "validation_results.csv",
        index_col=0
    )

    st.dataframe(validation)

with c2:

    st.subheader("Test Set")

    results = pd.read_csv(
        BASE / "test_results.csv",
        index_col=0
    )

    st.dataframe(results)

metric = st.selectbox(
    "เลือกตัวชี้วัดประสิทธิภาพ",
    results.columns
)

st.bar_chart(results[metric])

c1, c2 = st.columns(2)

with c1:
    st.subheader("Actual vs Predicted")
    st.image(
        str(BASE / "actual_vs_predicted.png")
    )

with c2:
    st.subheader("Model Comparison")
    st.image(
        str(BASE / "model_comparison.png")
    )

with st.expander("ดูกราฟ Error Distribution"):
    st.image(
        str(BASE / "error_distribution.png")
    )

st.divider()

# =========================
# เกี่ยวกับโครงงาน
# =========================

with st.expander("📘 เกี่ยวกับโครงงาน"):

    st.markdown("""
    **AI-Based Temperature Forecasting System**

    - ประเภทโครงงาน: Sequential Learning
    - พื้นที่ศึกษา: หาดใหญ่
    - Dataset: ข้อมูลปี 2021–2025
    - จำนวนข้อมูล: 1,826 วัน
    - Baseline Model: Moving Average
    - Deep Learning: LSTM และ LSTM Tuned
    - Input: อุณหภูมิย้อนหลัง 30 วัน
    - Output: อุณหภูมิเฉลี่ยรายวัน

    **เทคโนโลยีที่ใช้งาน**

    Python, TensorFlow, Streamlit,
    Pandas, NumPy, Scikit-learn และ Plotly

    **ข้อจำกัด**

    ระบบไม่ได้ใช้ข้อมูลความชื้น ปริมาณฝน
    และความเร็วลม ผลพยากรณ์จึงอาจคลาดเคลื่อน
    และไม่ควรใช้แทนประกาศเตือนภัยทางการ
    """)

st.caption(
    "AI Temperature Forecasting System "
    "| Project-Based Learning (PBL)"
)
