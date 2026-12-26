
import os
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Email Spam Detection")
st.write("Deep Learning and ELECTRA-Based Email Classification")
st.markdown("---")

# -----------------------------
# Configuration
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_NAME = "google/electra-small-discriminator"

# Must match the actual uploaded filename
MODEL_PATH = os.path.join(BASE_DIR, "Electra_nlp_health(1).pth")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.txt")

MAX_LEN = 64
device = torch.device("cpu")

# -----------------------------
# Load Classes
# -----------------------------
@st.cache_data
def load_classes():
    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError("classes.txt not found!")

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = [line.strip() for line in f if line.strip()]

    if not classes:
        raise ValueError("No class labels found in classes.txt")

    return classes

# -----------------------------
# Load ELECTRA Model
# -----------------------------
@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    encoder = AutoModel.from_pretrained(MODEL_NAME)

    hidden_size = encoder.config.hidden_size

    classes = load_classes()

    clf_head = nn.Sequential(
        nn.LayerNorm(hidden_size),
        nn.Linear(hidden_size, 128),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(128, len(classes))
    )

    # Use only for your own trusted checkpoint
    state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    # Support either a direct state_dict or a checkpoint dictionary
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    clf_head.load_state_dict(state)

    encoder.to(device)
    clf_head.to(device)

    encoder.eval()
    clf_head.eval()

    return tokenizer, encoder, clf_head

# -----------------------------
# Prediction
# -----------------------------
def predict_email(text, tokenizer, encoder, clf_head, classes):

    inputs = tokenizer(
        text,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():

        outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden = outputs.last_hidden_state

        mask = attention_mask.unsqueeze(-1).float()

        pooled = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        logits = clf_head(pooled)

        probabilities = torch.softmax(logits, dim=1)

        predicted_index = probabilities.argmax(dim=1).item()

    return classes[predicted_index], probabilities[0].tolist()

# -----------------------------
# Main Application
# -----------------------------
try:

    classes = load_classes()

    tokenizer, encoder, clf_head = load_model()

    st.success("ELECTRA model loaded successfully!")

    email_text = st.text_area(
        "Enter your email or message:",
        height=180,
        placeholder="Paste your email message here..."
    )

    if st.button("🔍 Detect Email", use_container_width=True):

        if not email_text.strip():

            st.warning("Please enter an email message.")

        else:

            with st.spinner("Analyzing your message..."):

                prediction, probabilities = predict_email(
                    email_text,
                    tokenizer,
                    encoder,
                    clf_head,
                    classes
                )

            if prediction.lower() == "ham":
                st.success("Prediction: Normal Email (Ham)")

            elif prediction.lower() == "spam":
                st.error("Prediction: Spam Email")

            elif prediction.lower() == "smishing":
                st.warning("Prediction: Suspicious Message (Smishing)")

            else:
                st.info(f"Prediction: {prediction}")

            st.subheader("Prediction Confidence")

            for label, probability in zip(classes, probabilities):

                st.write(
                    f"{label}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

except Exception as e:

    st.error(f"Application error: {e}")
    st.exception(e)


    


