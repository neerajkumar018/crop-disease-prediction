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