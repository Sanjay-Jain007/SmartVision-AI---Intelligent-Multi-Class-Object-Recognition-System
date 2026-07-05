from pathlib import Path
import streamlit as st
from PIL import Image, ImageDraw

st.set_page_config(page_title='Detection · SmartVision AI', layout='wide')
st.title('📦 Object Detection')
st.write('Upload any scene image. YOLO detects all objects and draws bounding boxes.')

BASE_DIR  = Path(__file__).resolve().parents[2]
YOLO_PATH = BASE_DIR / 'models' / 'smartvision_yolo' / 'weights' / 'best.pt'

COLORS = ['#e6194b','#3cb44b','#ffe119','#4363d8','#f58231','#911eb4','#42d4f4',
          '#f032e6','#bfef45','#fabed4','#469990','#dcbeff','#9A6324','#fffac8',
          '#800000','#aaffc3','#808000','#ffd8b1','#000075','#a9a9a9',
          '#4472C4','#ED7D31','#70AD47','#7030A0','#FF0000']

def hex_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0,2,4))

@st.cache_resource
def load_yolo():
    try:
        from ultralytics import YOLO
        if YOLO_PATH.exists():
            return YOLO(str(YOLO_PATH)), True
        return YOLO('yolov8n.pt'), False
    except Exception:
        return None, False

confidence = st.sidebar.slider('Confidence threshold', 0.1, 0.9, 0.5, 0.05)
yolo_model, is_finetuned = load_yolo()

if yolo_model is None:
    st.error('ultralytics not installed. Run: pip install ultralytics')
    st.stop()
if not is_finetuned:
    st.warning('Fine-tuned weights not found — using base YOLOv8n for demo.')

uploaded = st.file_uploader('Upload a scene image', type=['jpg','jpeg','png'])
if uploaded:
    img = Image.open(uploaded).convert('RGB')
    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Original')
        st.image(img, use_container_width=True)

    results = yolo_model(img, conf=confidence, verbose=False)[0]
    boxes   = results.boxes
    names   = results.names

    img_out = img.copy()
    draw    = ImageDraw.Draw(img_out)
    for box in boxes:
        x1,y1,x2,y2 = [int(v) for v in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0]); conf = float(box.conf[0])
        rgb    = hex_rgb(COLORS[cls_id % len(COLORS)])
        draw.rectangle([x1,y1,x2,y2], outline=rgb, width=3)
        label  = f'{names[cls_id]} {conf:.2f}'
        draw.rectangle([x1,y1-18,x1+len(label)*7,y1], fill=rgb)
        draw.text((x1+2,y1-16), label, fill='white')

    with col2:
        st.subheader(f'Detections ({len(boxes)} objects)')
        st.image(img_out, use_container_width=True)

    if len(boxes) > 0:
        st.divider()
        rows = [{'Class': names[int(b.cls[0])],
                 'Confidence': f'{float(b.conf[0])*100:.1f}%',
                 'BBox': str([round(v) for v in b.xyxy[0].tolist()])}
                for b in sorted(boxes, key=lambda b: -float(b.conf[0]))]
        st.table(rows)
    else:
        st.info('No objects detected. Try lowering the confidence threshold in the sidebar.')
