import json
from pathlib import Path
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

st.set_page_config(page_title='Performance · SmartVision AI', layout='wide')
st.title('📊 Model Performance')

BASE_DIR  = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / 'models'

DEMO = {
    'VGG16':          {'test_accuracy':82.0,'precision':81.5,'recall':82.0,'f1_score':81.3,'inference_ms':148,'model_size_mb':527},
    'ResNet50':       {'test_accuracy':87.3,'precision':87.1,'recall':87.3,'f1_score':87.0,'inference_ms':98, 'model_size_mb':98},
    'MobileNetV2':    {'test_accuracy':84.6,'precision':84.2,'recall':84.6,'f1_score':84.1,'inference_ms':48, 'model_size_mb':14},
    'EfficientNetB0': {'test_accuracy':90.1,'precision':89.8,'recall':90.1,'f1_score':89.9,'inference_ms':78, 'model_size_mb':21},
}
DEMO_YOLO = {'mAP_50':0.867,'mAP_50_95':0.612,'inference_ms':22.4,'fps':44.6}

def load_json(path, demo):
    return json.load(open(path)) if path.exists() else demo

cnn_data = {
    'VGG16':          load_json(MODEL_DIR/'vgg16_metrics.json',         DEMO['VGG16']),
    'ResNet50':       load_json(MODEL_DIR/'resnet50_metrics.json',       DEMO['ResNet50']),
    'MobileNetV2':    load_json(MODEL_DIR/'mobilenet_metrics.json',      DEMO['MobileNetV2']),
    'EfficientNetB0': load_json(MODEL_DIR/'efficientnet_metrics.json',   DEMO['EfficientNetB0']),
}
yolo_data = load_json(MODEL_DIR/'yolo_metrics.json', DEMO_YOLO)

if not (MODEL_DIR/'vgg16_metrics.json').exists():
    st.info('Showing demo metrics — run training notebooks to see your real results.')

st.subheader('CNN Models')
for col,(name,m) in zip(st.columns(4), cnn_data.items()):
    with col:
        st.metric(name, f"{m['test_accuracy']}%", f"{m['inference_ms']} ms/img")
        st.caption(f"F1: {m['f1_score']}% | {m['model_size_mb']} MB")

st.divider()
names = list(cnn_data.keys())
x = np.arange(len(names)); width = 0.2
fig, ax = plt.subplots(figsize=(11, 5))
for i,(metric,label,color) in enumerate(zip(
    ['test_accuracy','precision','recall','f1_score'],
    ['Accuracy','Precision','Recall','F1'],
    ['#4472C4','#ED7D31','#70AD47','#7030A0']
)):
    vals = [cnn_data[n][metric] for n in names]
    bars = ax.bar(x+i*width, vals, width, label=label, color=color)
    for bar,val in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3, f'{val:.1f}', ha='center', fontsize=7)
ax.set_xticks(x+1.5*width); ax.set_xticklabels(names)
ax.set_ylim(60,105); ax.legend(); ax.set_ylabel('Score (%)')
ax.set_title('Performance Metrics', fontweight='bold')
plt.tight_layout(); st.pyplot(fig); plt.close()

st.divider()
st.subheader('YOLOv8 Detection')
c1,c2,c3,c4 = st.columns(4)
c1.metric('mAP@0.5',      f"{yolo_data['mAP_50']*100:.1f}%")
c2.metric('mAP@0.5:0.95', f"{yolo_data['mAP_50_95']*100:.1f}%")
c3.metric('Inference',    f"{yolo_data['inference_ms']:.1f} ms")
c4.metric('FPS',          f"{yolo_data['fps']:.0f}")
