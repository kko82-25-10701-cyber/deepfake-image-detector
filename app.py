
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

class DeepfakeCNN(nn.Module):
    def __init__(self):
        super(DeepfakeCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


st.title("AI 딥페이크 이미지 판별기")
st.write("이미지를 업로드하면 CNN 모델이 분석합니다.")

device = torch.device("cpu")

model = DeepfakeCNN()
model.load_state_dict(
    torch.load("deepfake_cnn.pth", map_location=device)
)
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

uploaded_file = st.file_uploader(
    "분석할 이미지를 선택하세요",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="업로드한 이미지")

    if st.button("딥페이크 판별하기"):
        input_image = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(input_image)
            probabilities = torch.softmax(output, dim=1)[0]

        fake_score = probabilities[0].item() * 100
        real_score = probabilities[1].item() * 100

        if fake_score > real_score:
            st.error("AI 분석 결과: 딥페이크로 분류")
        else:
            st.success("AI 분석 결과: 실제 이미지로 분류")

        st.write(f"딥페이크 점수: {fake_score:.2f}%")
        st.write(f"실제 이미지 점수: {real_score:.2f}%")

st.caption("※ 모델의 예측 결과이며 실제 진위 여부를 보장하지 않습니다.")
