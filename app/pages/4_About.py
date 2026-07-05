import streamlit as st

st.set_page_config(page_title='About · SmartVision AI', layout='wide')
st.title('ℹ️ About SmartVision AI')
st.markdown("""
## Project Overview
End-to-end computer vision platform built for the GUVI HCL Data Science Certification.

---
## Tech Stack
| Component | Technology |
|---|---|
| Language | Python 3.10 |
| Deep Learning | PyTorch + TorchVision |
| Object Detection | Ultralytics YOLOv8 |
| Web App | Streamlit |
| Dataset | COCO 2017 (25-class subset) |
| Deployment | Hugging Face Spaces |

---
## Models
| Model | Strategy | Expected Accuracy |
|---|---|---|
| VGG16 | Frozen conv layers, custom head | 80–85% |
| ResNet50 | Last 20 layers fine-tuned | 85–90% |
| MobileNetV2 | Frozen backbone, fast inference | 82–87% |
| EfficientNetB0 | Partial fine-tune, best accuracy | 88–93% |
| YOLOv8n | Fine-tuned on 25-class subset | mAP@0.5 > 85% |

---
## Dataset
- **Source**: COCO 2017 via HuggingFace
- **Subset**: 750 images · 30 per class · 25 classes
- **Split**: 70% train / 15% val / 15% test
""")
