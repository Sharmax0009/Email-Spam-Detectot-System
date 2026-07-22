"""
Email Spam Prediction - Streamlit App
======================================
Trains a spam classifier on startup (cached) and lets users paste an
email/message to get a spam/ham prediction with confidence.

Run locally:
    streamlit run app.py

Deploy for free:
    Push this folder to a GitHub repo, then deploy on
    https://share.streamlit.io (see README.md for step-by-step instructions).
"""

import io
import re
import string
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00228/smsspamcollection.zip"
)

FALLBACK_DATA = [
    ("ham", "Hey, are we still on for lunch tomorrow at noon?"),
    ("ham", "Can you send me the quarterly report before end of day?"),
    ("ham", "Thanks for the update, I'll review it tonight."),
    ("ham", "Don't forget to pick up milk on your way home."),
    ("ham", "The meeting has been moved to 3pm in conference room B."),
    ("ham", "Happy birthday! Hope you have a great day."),
    ("ham", "I'll call you when I land, should be around 6pm."),
    ("ham", "Attached is the invoice for last month's services."),
    ("ham", "Can we reschedule our call to Thursday morning?"),
    ("ham", "Great job on the presentation today, really impressed the client."),
    ("ham", "Reminder: your dentist appointment is tomorrow at 10am."),
    ("ham", "Let's grab coffee sometime next week, I miss catching up."),
    ("ham", "Please review the attached contract and let me know your thoughts."),
    ("ham", "I'm running about 10 minutes late, sorry about that."),
    ("ham", "The kids had a great time at the park today."),
    ("ham", "Here's the draft you asked for, feedback welcome."),
    ("ham", "Can you confirm receipt of the shipment?"),
    ("ham", "Looking forward to seeing everyone at the reunion."),
    ("ham", "Your order has shipped and will arrive in 3-5 business days."),
    ("ham", "Just checking in, how did the interview go?"),
    ("ham", "Team standup is at 9am, don't forget to update your tickets."),
    ("ham", "I finished the budget spreadsheet, sending it over now."),
    ("ham", "Can you proofread this email before I send it to the client?"),
    ("ham", "The flight got delayed by an hour, still on track otherwise."),
    ("ham", "Thanks so much for helping me move last weekend."),
    ("ham", "Let me know if you need anything else from my end."),
    ("ham", "The project deadline has been extended to next Friday."),
    ("ham", "I left the keys with the front desk, just ask for me."),
    ("ham", "Congrats on the new job, that's amazing news!"),
    ("ham", "Can we push our one-on-one to tomorrow afternoon?"),
    ("ham", "I've attached the notes from today's meeting."),
    ("ham", "Are you free this weekend to help with the garage sale?"),
    ("ham", "Just wanted to say thank you for your support this year."),
    ("ham", "The invoice number is 4521, let me know if it's missing."),
    ("ham", "Your subscription renewal is confirmed, thanks for staying with us."),
    ("ham", "I'll send the revised draft by tomorrow morning."),
    ("ham", "Can you check if the printer on the 3rd floor is working?"),
    ("ham", "We should plan the offsite for early next quarter."),
    ("ham", "The weather looks great for the hike this weekend."),
    ("ham", "I put the leftover pizza in the fridge for you."),
    ("ham", "Please find attached the signed agreement."),
    ("ham", "Can you walk me through the new expense report process?"),
    ("ham", "The gym class got moved to 7am starting next week."),
    ("ham", "I appreciate you covering my shift on Saturday."),
    ("ham", "Your package was delivered to the front porch at 2:14pm."),
    ("ham", "Let's sync tomorrow to finalize the roadmap."),
    ("ham", "I booked the conference room for our workshop."),
    ("ham", "Can you send over the slides from yesterday's talk?"),
    ("ham", "The car is ready for pickup at the shop."),
    ("ham", "I'll be out of office Monday, back Tuesday morning."),
    ("spam", "CONGRATULATIONS! You've won a $1000 Walmart gift card! Click here to claim now!"),
    ("spam", "URGENT: Your account has been suspended. Verify your identity immediately or lose access."),
    ("spam", "You have been selected to receive a FREE iPhone 15! Claim your prize now!"),
    ("spam", "WINNER!! As a valued customer you have been selected to receive a $900 prize reward!"),
    ("spam", "Get rich quick! Make $5000 a week working from home, no experience needed!"),
    ("spam", "Your loan of $10,000 has been approved! Click here to receive funds instantly."),
    ("spam", "FINAL NOTICE: Your car warranty is about to expire. Call now to renew!"),
    ("spam", "Hot singles in your area are waiting to chat with you now, click here!"),
    ("spam", "Lose 20 pounds in 2 weeks with this one weird trick doctors hate!"),
    ("spam", "Act now! Limited time offer, 90% off all products, click link immediately!"),
    ("spam", "You have unclaimed money waiting for you, claim your refund today!"),
    ("spam", "Verify your bank account now or it will be permanently closed within 24 hours."),
    ("spam", "Free trial! No credit card required! Sign up now and get bonus cash!"),
    ("spam", "Nigerian prince needs your help transferring $10 million, reply for details."),
    ("spam", "Click here to win a free cruise to the Bahamas, limited spots available!"),
    ("spam", "Your PayPal account has unusual activity, verify now to avoid suspension."),
    ("spam", "Congratulations, you qualify for a government grant of $9,500, apply now!"),
    ("spam", "Cheap meds online, no prescription needed, buy Viagra 80% off now!"),
    ("spam", "Work from home and earn $300 a day guaranteed! Sign up free today!"),
    ("spam", "Your Netflix payment failed, update your billing info now to avoid cancellation."),
    ("spam", "You've been chosen for a exclusive investment opportunity, guaranteed 200% returns!"),
    ("spam", "Text STOP to unsubscribe or WIN to enter our weekly cash giveaway now!"),
    ("spam", "Amazing weight loss pills, burn fat overnight, order now for 50% off!"),
    ("spam", "Your computer has a virus! Call this number immediately for tech support."),
    ("spam", "Refinance your mortgage today and save thousands, apply in 2 minutes!"),
    ("spam", "Claim your free vacation voucher before it expires tonight, click here now!"),
    ("spam", "Double your bitcoin investment in 24 hours, guaranteed profits, click now!"),
    ("spam", "You are pre-approved for a $50,000 credit line, no credit check required!"),
    ("spam", "Singles nearby want to meet you tonight, click to view profiles now!"),
    ("spam", "Reply YES to confirm your free $100 gift card, offer expires today!"),
    ("spam", "Your package could not be delivered, click here to reschedule and pay a small fee."),
    ("spam", "Earn passive income of $2000/month with this simple crypto trick, join now!"),
    ("spam", "URGENT ACTION REQUIRED: Update your Apple ID password now to avoid lockout."),
    ("spam", "You are the lucky winner of our monthly lottery draw, claim $25,000 now!"),
    ("spam", "Limited seats! Free webinar reveals how to become a millionaire overnight."),
    ("spam", "Your subscription has expired, renew now with 70% discount, click link below."),
    ("spam", "Get a free credit score check and unlock hidden cash rewards instantly!"),
    ("spam", "This is not a scam, you really won! Click to claim your prize before midnight."),
    ("spam", "Hey, I have an amazing business opportunity that will make you rich fast, call me!"),
    ("spam", "Your student loans can be forgiven today, apply now before the deadline!"),
    ("spam", "FREE FREE FREE! Enter now to win an all expenses paid trip to Vegas!"),
    ("spam", "Alert: unusual sign-in detected. Confirm your password immediately via this link."),
    ("spam", "Buy one get 10 free! Miracle supplement melts fat while you sleep, order now."),
    ("spam", "You have 1 new voicemail about a cash prize, press 1 to claim now."),
    ("spam", "Special promo just for you: 100% free crypto airdrop, connect your wallet now."),
    ("spam", "Your extended car warranty expires today, press 1 now to renew and save."),
    ("spam", "Make money fast with zero effort, guaranteed income, click to start today!"),
    ("spam", "IMPORTANT: Your mailbox is almost full, click here to increase storage now."),
    ("spam", "Hot deal alert! Get a brand new laptop for $1, click before offer ends."),
    ("spam", "You qualify for debt relief up to $25,000, call now to get started."),
]


def clean_message_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"\S+@\S+", " email ", text)
    text = re.sub(r"\d+", " number ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_data(show_spinner=False)
def load_data():
    try:
        with urllib.request.urlopen(UCI_URL, timeout=8) as resp:
            raw = resp.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            with zf.open("SMSSpamCollection") as f:
                df = pd.read_csv(f, sep="\t", header=None, names=["label", "text"])
        source = "UCI SMS Spam Collection (downloaded)"
    except Exception:
        df = pd.DataFrame(FALLBACK_DATA, columns=["label", "text"])
        source = "built-in fallback dataset (no internet access)"
    return df, source


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]
    df = df.drop_duplicates(subset=["text"])
    df["char_len"] = df["text"].str.len()
    df = df[(df["char_len"] >= 2) & (df["char_len"] <= 5000)]
    df["clean_text"] = df["text"].apply(clean_message_text)
    df = df[df["clean_text"].str.len() > 0]
    return df.drop(columns=["char_len"])


@st.cache_resource(show_spinner=False)
def train_pipeline():
    """Runs the full 9-step pipeline once and caches the trained artifacts."""
    df, source = load_data()                                    # 1. Load Data
    df = clean_data(df)                                         # 2. Cleaning

    label_map = {"ham": 0, "spam": 1}                            # 3. Encoding
    y = df["label"].map(label_map)
    X_text = df["clean_text"]

    X_train_text, X_test_text, y_train, y_test = train_test_split(  # 4. Split
        X_text, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    vectorizer = TfidfVectorizer(                                 # 5. Scaling
        stop_words="english", ngram_range=(1, 2), max_features=5000, min_df=1
    )
    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)
    scaler = MaxAbsScaler()
    X_train_scaled = scaler.fit_transform(X_train_vec)
    X_test_scaled = scaler.transform(X_test_vec)

    models = {                                                    # 6. Training
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    }
    metrics = {}
    for name, model in models.items():                            # 7. Evaluation
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        metrics[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "f1_spam": f1_score(y_test, preds, pos_label=1),
        }

    best_name = max(metrics, key=lambda k: metrics[k]["f1_spam"])
    best_model = models[best_name]                                # 8. "Save" (cached in memory)

    return {
        "model": best_model,
        "best_name": best_name,
        "vectorizer": vectorizer,
        "scaler": scaler,
        "label_map": label_map,
        "metrics": metrics,
        "data_source": source,
        "n_train": len(X_train_text),
        "n_test": len(X_test_text),
    }


def predict_email(text, artifacts):
    inv_label_map = {v: k for k, v in artifacts["label_map"].items()}
    cleaned = clean_message_text(text)
    vec = artifacts["scaler"].transform(artifacts["vectorizer"].transform([cleaned]))
    model = artifacts["model"]
    pred = model.predict(vec)[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(vec).max()
    elif hasattr(model, "decision_function"):
        score = model.decision_function(vec)[0]
        confidence = 1 / (1 + np.exp(-abs(score)))

    return inv_label_map[pred], confidence


# ---------------------------------------------------------------------------
# 9. DEPLOYMENT: Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Email Spam Detector", page_icon="📧", layout="centered")

st.title("📧 Email Spam Prediction")
st.caption("Paste an email or SMS message below to check if it's spam or legitimate (ham).")

with st.spinner("Training model..."):
    artifacts = train_pipeline()

message = st.text_area(
    "Message text",
    height=160,
    placeholder="e.g. Congratulations! You've won a free prize, click here to claim now!",
)

col1, col2 = st.columns([1, 3])
with col1:
    predict_clicked = st.button("Predict", type="primary", use_container_width=True)

if predict_clicked:
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        label, confidence = predict_email(message, artifacts)
        conf_pct = f"{confidence * 100:.1f}%" if confidence is not None else "n/a"
        if label == "spam":
            st.error(f"🚨 **SPAM** (confidence: {conf_pct})")
        else:
            st.success(f"✅ **HAM (not spam)** (confidence: {conf_pct})")

st.divider()

with st.expander("ℹ️ Model details"):
    st.write(f"**Data source:** {artifacts['data_source']}")
    st.write(f"**Best model:** {artifacts['best_name']}")
    st.write(f"**Train / test size:** {artifacts['n_train']} / {artifacts['n_test']}")
    st.write("**Test performance by model:**")
    metrics_df = pd.DataFrame(artifacts["metrics"]).T
    st.dataframe(metrics_df.style.format("{:.3f}"), use_container_width=True)

st.caption(
    "Pipeline: Load Data → Cleaning → Encoding → Train-Test Split → Scaling "
    "→ Model Training → Model Evaluation → Save (cached) → Deployment (this app)."
)
