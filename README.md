<img width="768" height="457" alt="Screenshot 2026-07-14 at 2 19 15 AM" src="https://github.com/user-attachments/assets/c23c28bf-ac60-48ff-b4ed-b1f27ac634a0" />
<img width="524" height="306" alt="Screenshot 2026-07-14 at 2 18 55 AM" src="https://github.com/user-attachments/assets/e4f700e4-6dcc-4899-b2fb-71bc45a3d21b" />
<img width="824" height="626" alt="Screenshot 2026-07-14 at 2 18 45 AM" src="https://github.com/user-attachments/assets/01202de8-bba2-491d-b4e0-510f8dcdc277" />
<img width="1470" height="956" alt="Screenshot 2026-07-14 at 2 18 11 AM" src="https://github.com/user-attachments/assets/68f3b2e3-532d-4f2c-b6b0-b5d15e0396b3" />
# 🌱 AgroShield: Enterprise Crop Health Diagnostics Platform

[![Python Version](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org)
[![Framework](https://img.shields.io/badge/framework-Streamlit-FF4B4B.svg)](https://streamlit.io)
[![Deep Learning](https://img.shields.io/badge/backbone-ResNet18-orange.svg)](https://pytorch.org)

AgroShield is an enterprise-grade computer vision pipeline leveraging deep transfer learning (ResNet18 backbone) to classify and diagnose localized crop diseases via foliage image analysis. The architecture features a production-ready reactive UI engine with integrated exception handling for multi-format image parsing (including transparent alpha-channel RGBA structures).

---

## 📊 Core Architecture & Engineering Highlights

- **Modular Design:** Complete decoupling of layers (`model.py` for structure, `predict.py` for tensor execution, `data-preprocessing.py` for dynamic loading).
- **Deep Learning Backbone:** Custom classification head layered over a pre-trained PyTorch ResNet18 structure with a Dropout layer (0.4) to systematically prevent overfitting.
- **Fail-Safe Pipeline:** Automated image conversion pipeline handling `RGBA` to `RGB` transforms to ensure seamless real-time stream execution.
- **Agronomic Action Plan:** Integrated rule-based mapping giving distinct field-level remediation recommendations for identified conditions.

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```bash
# Clone the repository
git clone [https://github.com/YOUR_USERNAME/crop-disease-prediction.git](https://github.com/neerajkumar018/crop-disease-prediction.git)
cd crop-disease-prediction

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
