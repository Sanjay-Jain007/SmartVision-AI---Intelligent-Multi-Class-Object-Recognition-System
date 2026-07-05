import json
from pathlib import Path
import streamlit as st
import torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title='Classification · SmartVision AI', layout='wide')
st.title('🔍 Image Classification')
st.write('Upload a cropped object image to get predictions from all 4 CNN models.')

BASE_DIR  = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / 'models'
META_PATH = BASE_DIR / 'smartvision_dataset' / 'metadata.json'

transform = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

@st.cache_data
def load_class_names():
    if META_PATH.exists():
        return json.load(open(META_PATH))['classes']
    return ['person','car','truck','bus','motorcycle','bicycle','airplane',
            'traffic light','stop sign','bench','dog','cat','horse','bird',
            'cow','elephant','bottle','cup','bowl','pizza','cake',
            'chair','couch','bed','potted plant']

from torchvision.models import VGG16_Weights
CLASS_NAMES = VGG16_Weights.IMAGENET1K_V1.meta['categories']
N = len(CLASS_NAMES)

def build_vgg16(n):
    m = models.vgg16(weights=None)
    m.classifier[6] = nn.Sequential(nn.Dropout(0.5), nn.Linear(4096, n))
    return m

def build_resnet50(n):
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Linear(m.fc.in_features,512), nn.ReLU(), nn.Dropout(0.4), nn.Linear(512,n))
    return m

def build_mobilenet(n):
    m = models.mobilenet_v2(weights=None)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, n))
    return m

def build_efficientnet(n):
    m = models.efficientnet_b0(weights=None)
    inf = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.BatchNorm1d(inf),
        nn.Linear(inf, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, n)
    )
    return m

MODEL_CONFIGS = {
    'VGG16':         ('vgg16_best.pth',        build_vgg16),
    'ResNet50':      ('resnet50_best.pth',      build_resnet50),
    'MobileNetV2':   ('mobilenet_best.pth',     build_mobilenet),
    'EfficientNetB0':('efficientnet_best.pth',  build_efficientnet),
}

@st.cache_resource
def load_model(name):
    if name == 'VGG16':
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    elif name == 'ResNet50':
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    elif name == 'MobileNetV2':
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2)
    elif name == 'EfficientNetB0':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.eval()
    return model, True

def predict(model, tensor):
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor.unsqueeze(0)), dim=1)[0]
    top5_p, top5_i = probs.topk(5)
    return [(CLASS_NAMES[i], float(p)) for i,p in zip(top5_i.tolist(), top5_p.tolist())]

uploaded = st.file_uploader('Upload image', type=['jpg','jpeg','png'])
if uploaded:
    img    = Image.open(uploaded).convert('RGB')
    tensor = transform(img)
    col1, col2 = st.columns([1,2])
    with col1:
        st.image(img, caption='Uploaded', use_container_width=True)
    with col2:
        st.subheader('Predictions')
        for name in MODEL_CONFIGS:
            model, loaded = load_model(name)
            top5 = predict(model, tensor)
            status = '' if loaded else ' ⚠️ weights not found — run training notebooks first'
            with st.expander(f'**{name}**{status}', expanded=True):
                for rank, (cls, prob) in enumerate(top5, 1):
                    st.progress(prob, text=f'#{rank} {cls} — {prob*100:.1f}%')
