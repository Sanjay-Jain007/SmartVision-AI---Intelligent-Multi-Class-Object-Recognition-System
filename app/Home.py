import streamlit as st

st.set_page_config(page_title='SmartVision AI', page_icon='👁️', layout='wide')
st.title('👁️ SmartVision AI')
st.subheader('Intelligent Multi-Class Object Recognition System')
st.divider()

c1,c2,c3,c4,c5 = st.columns(5)
for col,(val,label) in zip([c1,c2,c3,c4,c5],[
    ('25','Object Classes'),('750','Training Images'),
    ('4','CNN Models'),('88–93%','Best Accuracy'),('30–50','FPS (YOLO)')
]):
    with col:
        st.metric(val, label)

st.divider()
col1, col2 = st.columns([3,2])
with col1:
    st.subheader('About')
    st.write("""
    SmartVision AI is a full computer vision pipeline combining:
    - **Transfer Learning** — VGG16, ResNet50, MobileNetV2, EfficientNetB0
    - **Object Detection** — YOLOv8 fine-tuned on 25 COCO classes
    - **Deployed** as a Streamlit web app on Hugging Face Spaces
    """)
with col2:
    st.subheader('How to Use')
    st.info("""
    **Image Classification** → Upload a cropped object → get predictions from all 4 models

    **Object Detection** → Upload any scene → YOLO draws bounding boxes

    **Model Performance** → Compare accuracy, speed, model size
    """)

st.divider()
st.subheader('25 Supported Classes')
for cat, items in {
    '🚗 Vehicles':        ['car','truck','bus','motorcycle','bicycle','airplane'],
    '👤 Person':           ['person'],
    '🚦 Outdoor':          ['traffic light','stop sign','bench'],
    '🐾 Animals':          ['dog','cat','horse','bird','cow','elephant'],
    '🍽️ Kitchen & Food':  ['bottle','cup','bowl','pizza','cake'],
    '🪑 Furniture':        ['chair','couch','bed','potted plant'],
}.items():
    st.markdown(f'**{cat}:** {", ".join(items)}')

st.caption('SmartVision AI · GUVI HCL Data Science Program · PyTorch + Streamlit')
