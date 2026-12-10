import numpy as np, torch, streamlit as st
import segmentation_models_pytorch as smp
from huggingface_hub import hf_hub_download
from PIL import Image

@st.cache_resource
def load():
    path = hf_hub_download('rudranshdewda/DlGenAIProject2026', 'unet-resnet34-posw_best.pt', repo_type='space')
    net = smp.Unet('resnet34', encoder_weights=None, classes=4)
    net.load_state_dict(torch.load(path, map_location='cpu'))
    return net.eval()

net = load()
st.title('SurfaceGuard AI: surface defect detection')
f = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png'])
if f:
    img = Image.open(f).convert('RGB').resize((800, 128))
    x = (np.asarray(img) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = torch.tensor(x.transpose(2, 0, 1)[None], dtype=torch.float32)
    with torch.no_grad():
        p = torch.sigmoid(net(x))[0].numpy()               # (4, 128, 800)
    mask = p > 0.5                                         # use your tuned thresholds here
    ov = np.asarray(img).copy(); ov[mask.any(0)] = [255, 0, 0]
    st.image([img, Image.fromarray(ov)], caption=['Input', 'Predicted defects'])
    for k, n in enumerate('abcd'):
        st.write(f'Defect {n}: {int(mask[k].sum())} pixels')
