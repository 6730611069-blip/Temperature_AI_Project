# 🌤️ AI Temperature Forecasting

## ระบบ AI พยากรณ์อุณหภูมิหาดใหญ่

โครงงานนี้เป็นการพัฒนาระบบพยากรณ์อุณหภูมิด้วยเทคนิค Sequential Learning โดยใช้โมเดล LSTM และ LSTM Tuned เพื่อวิเคราะห์ข้อมูลอุณหภูมิย้อนหลังและพยากรณ์อุณหภูมิในอนาคตผ่านเว็บไซต์

## 🌐 เว็บไซต์สำหรับเข้าใช้งาน

https://hatyai-temperature-ai.streamlit.app/

## 🎯 วัตถุประสงค์

- พัฒนาโมเดล AI สำหรับพยากรณ์อุณหภูมิ
- เปรียบเทียบประสิทธิภาพของโมเดล LSTM และ LSTM Tuned
- พัฒนาเว็บไซต์สำหรับแสดงผลการพยากรณ์
- ช่วยให้ผู้ใช้งานเข้าถึงข้อมูลได้สะดวก

## 📊 ข้อมูลที่ใช้

- พื้นที่ศึกษา: อำเภอหาดใหญ่ จังหวัดสงขลา
- ข้อมูลย้อนหลัง: ปี 2021–2025
- จำนวนข้อมูล: 1,826 วัน
- อุณหภูมิเฉลี่ย: 26.92 °C
- อุณหภูมิสูงสุดในชุดข้อมูล: 31.10 °C
- อุณหภูมิต่ำสุดในชุดข้อมูล: 23.70 °C

## 🤖 โมเดล AI

- LSTM
- LSTM Tuned

โมเดลที่เลือกใช้งานบนเว็บไซต์: LSTM Tuned

## 🛠️ เทคโนโลยีที่ใช้งาน

- Python 3.11
- TensorFlow / Keras
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Plotly
- Streamlit
- Google Colab
- Visual Studio Code
- GitHub
- Streamlit Community Cloud

## ✨ ฟังก์ชันหลัก

- แสดงข้อมูลสถิติอุณหภูมิ
- เลือกวันที่พยากรณ์ผ่านปฏิทิน
- พยากรณ์อุณหภูมิด้วยโมเดล AI
- แสดงกราฟอุณหภูมิย้อนหลังและผลพยากรณ์
- แสดงผลการเปรียบเทียบโมเดล

## 📈 ผลการประเมินโมเดล

### Model Comparison

![Model Comparison](model_comparison.png)

### Actual vs Predicted

![Actual vs Predicted](actual_vs_predicted.png)

### Error Distribution

![Error Distribution](error_distribution.png)

## 🚀 วิธีใช้งานเว็บไซต์

1. เปิดเว็บไซต์
2. เลือกวันที่ต้องการพยากรณ์จากปฏิทิน
3. กดปุ่มพยากรณ์อุณหภูมิ
4. ดูผลการพยากรณ์และกราฟ

## 💻 วิธีรันโปรเจกต์บนเครื่อง

ติดตั้งไลบรารี

```bash
pip install -r requirements.txt
```

รันเว็บไซต์

```bash
python -m streamlit run app.py
```

## ⚠️ ข้อจำกัดของระบบ

ผลการพยากรณ์เป็นค่าประมาณจากโมเดล AI ที่เรียนรู้จากข้อมูลย้อนหลัง ไม่ใช่ข้อมูลสภาพอากาศแบบเรียลไทม์ และการพยากรณ์ระยะไกลอาจมีความคลาดเคลื่อนเพิ่มขึ้น

## 📚 Project-Based Learning

AI Temperature Forecasting using Sequential Learning
