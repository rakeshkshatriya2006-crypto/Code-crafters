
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

MODEL_NAME = "google/electra-small-discriminator"
MODEL_PATH = "ELECTRA_nlp_head.pth"
CLASSES_PATH = "classes.txt"
MAX_LEN = 64

device = torch.device("cpu")

# -----------------------------
# Load Classes
# -----------------------------
@st.cache_data
def load_classes():
    with open(CLASSES_PATH, "r") as f:
        return [line.strip() for line in f if line.strip()]

# -----------------------------
# Load ELECTRA
# -----------------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder = AutoModel.from_pretrained(MODEL_NAME)

    hidden_size = encoder.config.hidden_size

    clf_head = nn.Sequential(
        nn.LayerNorm(hidden_size),
        nn.Linear(hidden_size, 128),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(128, len(load_classes()))
    )

    state = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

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

        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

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

            if prediction == "Ham":
                st.success("Prediction: Normal Email (Ham)")

            elif prediction == "Spam":
                st.error("Prediction: Spam Email")

            elif prediction == "Smishing":
                st.warning("Prediction: Suspicious Message (Smishing)")

            else:
                st.info(f"Prediction: {prediction}")

            st.subheader("Prediction Confidence")

            for label, probability in zip(classes, probabilities):
                st.write(f"{label}: {probability * 100:.2f}%")
                st.progress(float(probability))

except Exception as e:
    st.error(f"Application error: {e}")
    st.info(
        "Please check that the model file and classes.txt "
        "are uploaded to the GitHub repository."
    )

st.markdown("---")
st.caption("Email Spam Detection | Deep Learning + ELECTRA")

