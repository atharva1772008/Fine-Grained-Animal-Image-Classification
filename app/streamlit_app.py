import sys
from pathlib import Path

# Make project root accessible before importing project modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from PIL import Image

from models.resnet18.inference import ResNetPetPredictor


OFFICIAL_CHECKPOINT = (
    PROJECT_ROOT / "results" / "resnet18" / "resnet18_official_finetuned_best.pth"
)


st.set_page_config(
    page_title="Pet Breed Identifier",
    page_icon="🐾",
    layout="centered"
)


@st.cache_resource
def load_predictor():
    return ResNetPetPredictor(
        checkpoint_path=str(OFFICIAL_CHECKPOINT)
    )


st.title("?? Pet Breed Identifier")

st.write(
    "Upload a photograph of a cat or dog "
    "and let our AI model identify its breed."
)

st.caption(
    "Official ResNet18 fine-tuned model - 37 breed classes"
)

uploaded_file = st.file_uploader(
    "Upload your pet photograph",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded photograph",
        use_container_width=True
    )

    if st.button("Identify Breed", type="primary"):

        try:
            predictor = load_predictor()

            with st.spinner("Analysing photograph..."):

                results = predictor.predict(image)

            st.subheader("Prediction Results")

            best = results[0]

            st.success(
                f"Predicted breed: {best['breed']}"
            )

            st.metric(
                "Model score",
                f"{best['confidence']:.2f}%"
            )

            st.subheader("Top 3 Predictions")

            for result in results:

                st.write(
                    f"**{result['breed']}** - "
                    f"{result['confidence']:.2f}%"
                )

                st.progress(
                    min(result["confidence"] / 100, 1.0)
                )

            st.info(
                "This is an experimental model. "
                "Predictions may be incorrect, particularly "
                "for photographs unlike the training data."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")
