from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Step 1: Page configuration set kora
st.set_page_config(
    page_title="PulseGuard | Telecom Churn & Retention Studio",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Step 2: Custom CSS diye cards, hero banner, ar script box style kora
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        .hero-box {
            background: linear-gradient(120deg, rgba(14, 116, 144, 0.28), rgba(30, 64, 175, 0.22));
            border: 1px solid rgba(125, 211, 252, 0.28);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
        }
        .hero-sub {
            color: #cbd5e1;
            font-size: 0.95rem;
            margin: 0;
        }
        .kpi-card {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.82rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #cbd5e1;
            margin-top: 0.2rem;
        }
        .pitch-box {
            border-left: 4px solid #38bdf8;
            background: rgba(56, 189, 248, 0.09);
            padding: 0.9rem 1rem;
            border-radius: 0 10px 10px 0;
            margin-top: 0.75rem;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Step 3: Model path ar sample customer presets define kora
MODEL_PATH = Path("models/churn_pipeline.joblib")

PRESETS = {
    "High-Risk New Fiber User": {
        "tenure": 3,
        "Contract": "Month-to-month",
        "MonthlyCharges": 89.5,
        "InternetService": "Fiber optic",
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes",
    },
    "Loyal Two-Year Customer": {
        "tenure": 48,
        "Contract": "Two year",
        "MonthlyCharges": 54.0,
        "InternetService": "DSL",
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "PaymentMethod": "Bank transfer (automatic)",
        "PaperlessBilling": "No",
    },
    "Mid-Tenure Price Sensitive": {
        "tenure": 14,
        "Contract": "One year",
        "MonthlyCharges": 96.0,
        "InternetService": "Fiber optic",
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes",
    },
    "No-Support DSL User": {
        "tenure": 18,
        "Contract": "One year",
        "MonthlyCharges": 58.0,
        "InternetService": "DSL",
        "TechSupport": "No",
        "OnlineSecurity": "No",
        "PaymentMethod": "Credit card (automatic)",
        "PaperlessBilling": "Yes",
    },
}

# Step 4: Quick NLP test-er jonno sample support ticket / complaint texts
SAMPLE_TICKETS = {
    "No Ticket / Neutral": "",
    "Severe Outage + Billing Complaint": "My fiber internet drops every evening and I was overcharged on my last bill. Thinking of switching providers.",
    "Slow Support Frustration": "Waited 40 minutes on support chat and still nobody fixed my router connection issue.",
    "Positive & Satisfied": "Great speeds and very helpful support agent. Happy with the service so far.",
}

FRIENDLY_NAMES = {
    "is_month_to_month": "Month-to-Month Contract",
    "has_support_or_security": "Support / Security Add-on",
    "MonthlyCharges": "Monthly Charges",
    "TotalCharges": "Total Charges",
    "tenure": "Tenure (Months)",
    "Contract_Month-to-month": "Contract: Month-to-month",
    "Contract_One year": "Contract: One year",
    "Contract_Two year": "Contract: Two year",
    "InternetService_Fiber optic": "Internet: Fiber Optic",
    "InternetService_DSL": "Internet: DSL",
    "TechSupport_No": "No Tech Support",
    "TechSupport_Yes": "Has Tech Support",
    "OnlineSecurity_No": "No Online Security",
    "OnlineSecurity_Yes": "Has Online Security",
    "PaymentMethod_Electronic check": "Payment: Electronic Check",
}


def prettify_feature(name: str) -> str:
    """Feature name-ke clean readable label-e convert kore."""
    return FRIENDLY_NAMES.get(name, name.replace("_", " ").title())


def enrich_customer_features(row: dict) -> dict:
    """Customer row-ke model training-er same schema & engineered features-e convert kore."""
    enriched = dict(row)
    tenure = int(enriched.get("tenure", 0))
    monthly_charges = float(enriched.get("MonthlyCharges", 0.0))

    enriched.setdefault("gender", "Male")
    enriched.setdefault("SeniorCitizen", 0)
    enriched.setdefault("Partner", "No")
    enriched.setdefault("Dependents", "No")
    enriched.setdefault("PhoneService", "Yes")
    enriched.setdefault("MultipleLines", "No")
    enriched.setdefault("OnlineBackup", "No")
    enriched.setdefault("DeviceProtection", "No")
    enriched.setdefault("StreamingTV", "No")
    enriched.setdefault("StreamingMovies", "No")
    enriched.setdefault("PaperlessBilling", "Yes")
    enriched.setdefault("TotalCharges", round(tenure * monthly_charges, 2))

    enriched["is_month_to_month"] = int(enriched.get("Contract") == "Month-to-month")
    enriched["has_support_or_security"] = int(
        enriched.get("TechSupport") == "Yes" or enriched.get("OnlineSecurity") == "Yes"
    )

    if tenure <= 6:
        enriched["tenure_group"] = "0-6m"
    elif tenure <= 24:
        enriched["tenure_group"] = "7-24m"
    elif tenure <= 48:
        enriched["tenure_group"] = "25-48m"
    else:
        enriched["tenure_group"] = "49m+"

    return enriched


def heuristic_risk_and_reasons(row: dict) -> tuple[float, list[tuple[str, float]]]:
    """Model bundle na thakle fallback rule-based churn risk ar top reasons return kore."""
    score = 0.18
    impacts: list[tuple[str, float]] = []

    if row.get("Contract") == "Month-to-month":
        score += 0.28
        impacts.append(("Contract_Month-to-month", 0.28))
    elif row.get("Contract") == "Two year":
        score -= 0.14
        impacts.append(("Contract_Two year", -0.14))

    tenure = int(row.get("tenure", 0))
    if tenure <= 6:
        score += 0.18
        impacts.append(("tenure", 0.18))
    elif tenure >= 36:
        score -= 0.12
        impacts.append(("tenure", -0.12))

    monthly_charges = float(row.get("MonthlyCharges", 0.0))
    if row.get("InternetService") == "Fiber optic" and monthly_charges > 75:
        score += 0.16
        impacts.append(("InternetService_Fiber optic", 0.16))

    if row.get("TechSupport") == "No":
        score += 0.10
        impacts.append(("TechSupport_No", 0.10))

    if row.get("PaymentMethod") == "Electronic check":
        score += 0.08
        impacts.append(("PaymentMethod_Electronic check", 0.08))

    prob = float(np.clip(score, 0.03, 0.96))
    impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    return prob, impacts[:5]


def predict_churn_and_reasons(model_bundle, row: dict) -> tuple[float, list[tuple[str, float]], dict]:
    """Saved XGBoost pipeline + SHAP explainer diye churn probability, top drivers ar metrics ber kore."""
    full_row = enrich_customer_features(row)
    df_input = pd.DataFrame([full_row])

    if isinstance(model_bundle, dict):
        pipeline = model_bundle["pipeline"]
        explainer = model_bundle.get("explainer")
        metrics = model_bundle.get("metrics", {})
    else:
        pipeline = model_bundle
        explainer = None
        metrics = {}

    prob = float(pipeline.predict_proba(df_input)[0][1])

    if explainer is not None:
        try:
            prep = pipeline.named_steps["prep"]
            x_trans = prep.transform(df_input)
            feature_names = prep.get_feature_names_out()
            shap_vals = explainer.shap_values(x_trans)
            vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
            pairs = list(zip(feature_names, vals))
            pairs.sort(key=lambda x: abs(x[1]), reverse=True)
            reasons = [
                (name.replace("num__", "").replace("cat__", ""), float(v))
                for name, v in pairs[:5]
            ]
            return prob, reasons, metrics
        except Exception:
            pass

    _, fallback_reasons = heuristic_risk_and_reasons(full_row)
    return prob, fallback_reasons, metrics


@st.cache_resource
def load_sentiment_model():
    """Transformers available thakle pretrained sentiment pipeline load kore, na thakle None return kore."""
    try:
        from transformers import pipeline  # type: ignore

        return pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        )
    except Exception:
        return None


def analyze_ticket_nlp(text: str) -> dict:
    """Support ticket/complaint text theke sentiment, issue topic, ar churn risk adjustment ber kore."""
    clean_text = (text or "").strip()
    if not clean_text:
        return {
            "has_text": False,
            "sentiment": "Neutral",
            "confidence": 0.0,
            "issue_topic": "None",
            "risk_adjustment": 0.0,
            "engine": "None",
        }

    lower_txt = clean_text.lower()

    # Step 1: Complaint text-er main topic detect kora
    if any(k in lower_txt for k in ["bill", "overcharg", "charge", "price", "expensive", "refund", "invoice"]):
        topic = "Billing & Pricing"
    elif any(k in lower_txt for k in ["drop", "slow", "disconnect", "outage", "internet", "wifi", "speed", "line"]):
        topic = "Network & Connection"
    elif any(k in lower_txt for k in ["support", "agent", "ticket", "waited", "service", "rude", "help"]):
        topic = "Customer Support"
    else:
        topic = "General Feedback"

    # Step 2: Pretrained NLP model (thakle) diye sentiment ber kora, na thakle keyword scoring use kora
    nlp_pipe = load_sentiment_model()
    if nlp_pipe is not None:
        try:
            out = nlp_pipe(clean_text[:512])[0]
            raw_label = str(out.get("label", "neutral")).lower()
            conf = float(out.get("score", 0.75))
            if "neg" in raw_label:
                sentiment = "Negative"
            elif "pos" in raw_label:
                sentiment = "Positive"
            else:
                sentiment = "Neutral"
            engine = "RoBERTa NLP"
        except Exception:
            sentiment, conf, engine = "Neutral", 0.65, "Keyword NLP"
    else:
        neg_words = ["bad", "terrible", "worst", "drop", "slow", "overcharg", "cancel", "switch", "frustrat", "waited", "issue", "problem"]
        pos_words = ["good", "great", "awesome", "helpful", "fast", "happy", "love", "smooth", "best"]
        neg_hits = sum(1 for w in neg_words if w in lower_txt)
        pos_hits = sum(1 for w in pos_words if w in lower_txt)
        if neg_hits > pos_hits:
            sentiment = "Negative"
            conf = min(0.95, 0.65 + 0.08 * neg_hits)
        elif pos_hits > neg_hits:
            sentiment = "Positive"
            conf = min(0.95, 0.65 + 0.08 * pos_hits)
        else:
            sentiment = "Neutral"
            conf = 0.60
        engine = "Keyword NLP (Fallback)"

    # Step 3: Urgent churn signal ("cancel", "switch", "overcharged") thakle extra risk barano
    urgent_churn_words = ["cancel", "switch", "leaving", "competitor", "overcharg"]
    urgent_boost = 0.05 if any(w in lower_txt for w in urgent_churn_words) else 0.0

    if sentiment == "Negative":
        risk_adj = round(0.08 + urgent_boost, 3)
    elif sentiment == "Positive":
        risk_adj = -0.05
    else:
        risk_adj = round(urgent_boost, 3)

    return {
        "has_text": True,
        "sentiment": sentiment,
        "confidence": round(conf, 2),
        "issue_topic": topic,
        "risk_adjustment": risk_adj,
        "engine": engine,
    }


def get_retention_action(
    row: dict, shap_reasons: list[tuple[str, float]], churn_prob: float, ticket_info: dict | None = None
) -> dict:
    """Churn probability, positive SHAP drivers, ar NLP ticket topic dekhe tailored action return kore."""
    ticket_info = ticket_info or {}
    topic = ticket_info.get("issue_topic", "None")
    sentiment = ticket_info.get("sentiment", "Neutral")

    # Step A: Negative complaint thakle topic-specific recovery action priority dewa
    if ticket_info.get("has_text") and sentiment == "Negative":
        if topic == "Billing & Pricing":
            return {
                "action": "Billing Audit + Immediate $15 Credit + Plan Review",
                "reason": f"NLP detected Negative sentiment on {topic}—billing dispute fix korle churn fast kome.",
                "channel": "Priority Billing Specialist Call",
                "pitch": "“We’re sorry for the billing trouble—let’s review your invoice right now, apply a $15 credit, and make sure your plan fits.”",
                "sim_changes": {"MonthlyCharges": max(18.0, float(row.get("MonthlyCharges", 75.0)) - 15.0)},
            }
        if topic == "Network & Connection":
            return {
                "action": "Priority Line/Wi-Fi Diagnostic + 2 Months Free TechSupport",
                "reason": f"NLP detected Negative sentiment on {topic}—connection stability fix kora urgent.",
                "channel": "Senior Network Engineer + WhatsApp Update",
                "pitch": "“We’ve escalated your connection issue to our senior network team and added 2 months of complimentary Tech Support.”",
                "sim_changes": {"TechSupport": "Yes", "OnlineSecurity": "Yes"},
            }

    # Step B: Low-risk customer hole loyalty/referral touchpoint
    if churn_prob < 0.30:
        if row.get("Contract") == "Two year" and int(row.get("tenure", 0)) >= 24:
            return {
                "action": "VIP Loyalty Perks + Referral Bonus ($20 Credit)",
                "reason": "Customer long-term loyal; retention discount na diye advocacy & referral barano best.",
                "channel": "Loyalty App Notification / Email",
                "pitch": "“Thank you for staying with us! Enjoy VIP priority perks and earn a $20 bill credit for every friend you refer.”",
                "sim_changes": {},
            }
        return {
            "action": "Complimentary Speed Boost Trial + Engagement Check-in",
            "reason": "Low churn risk; value-added experience dile customer satisfaction aro strong hoy.",
            "channel": "In-App Banner / Monthly Newsletter",
            "pitch": "“As a valued member, we’ve unlocked a complimentary 7-day speed boost on your connection—enjoy!”",
            "sim_changes": {},
        }

    # Step C: Shudhu positive SHAP drivers (val > 0) dekhe action select kora
    positive_drivers = [feat for feat, val in shap_reasons if val > 0]
    top_pos = positive_drivers[0] if positive_drivers else ""

    if ("tenure" in top_pos or int(row.get("tenure", 0)) <= 6) and int(row.get("tenure", 0)) <= 6:
        return {
            "action": "First-90-Days Onboarding Check-in + Free Wi-Fi Setup Audit",
            "reason": "Notun customer-der shuru-r 6 mashe experience bhalo na hole drop-off rate sabcheye beshi.",
            "channel": "Onboarding Specialist Call / WhatsApp",
            "pitch": "“Welcome aboard! Our specialist would love to run a quick free Wi-Fi & line quality check to make sure everything is blazing fast.”",
            "sim_changes": {"TechSupport": "Yes", "OnlineSecurity": "Yes"},
        }

    if ("InternetService_Fiber" in top_pos or "MonthlyCharges" in top_pos) and float(row.get("MonthlyCharges", 0.0)) >= 75:
        return {
            "action": "Fiber Bill Optimization + $15/mo Loyalty Credit (3 Months)",
            "reason": "High monthly bill ($75+) ar Fiber pricing-er karone price sensitivity bare.",
            "channel": "Account Manager Call + Billing Alert",
            "pitch": "“We noticed your monthly bill is on the higher side—let’s apply a $15/month loyalty credit for 3 months and optimize your plan.”",
            "sim_changes": {"MonthlyCharges": max(18.0, float(row.get("MonthlyCharges", 75.0)) - 15.0)},
        }

    if ("TechSupport" in top_pos or "OnlineSecurity" in top_pos or "has_support_or_security" in top_pos) and (
        row.get("TechSupport") == "No" or row.get("OnlineSecurity") == "No"
    ):
        return {
            "action": "3 Months Free TechSupport + Online Security Bundle",
            "reason": "Support ba security add-on na thakle technical issue-te customer quickly switch kore.",
            "channel": "Proactive Support Email / WhatsApp",
            "pitch": "“We’ve unlocked 3 months of complimentary Tech Support and Online Security so your connection stays protected with priority care.”",
            "sim_changes": {"TechSupport": "Yes", "OnlineSecurity": "Yes"},
        }

    if "PaymentMethod" in top_pos and row.get("PaymentMethod") == "Electronic check":
        return {
            "action": "Auto-Pay Migration Incentive ($10 Instant Bill Credit)",
            "reason": "Electronic check user-der manual payment friction-er karone churn tendency beshi thake.",
            "channel": "Billing SMS + In-App One-Click Setup",
            "pitch": "“Switch to hassle-free Auto-Pay today and get an instant $10 credit on your next bill.”",
            "sim_changes": {"PaymentMethod": "Credit card (automatic)"},
        }

    if row.get("Contract") == "Month-to-month":
        return {
            "action": "1-Year Plan Switch Offer (15% Off First 2 Months)",
            "reason": "Month-to-month contract-e switching barrier kom thakay churn risk onek beshi.",
            "channel": "In-App Offer + Retention Call",
            "pitch": "“Lock in a 1-year plan today to get 15% off your first 2 bills plus guaranteed rate protection.”",
            "sim_changes": {"Contract": "One year"},
        }

    return {
        "action": "Personalized Plan Review + Loyalty Reward Points",
        "reason": "Proactive check-in ar loyalty points diye mid-risk customer-der engagement dhore rakha jay.",
        "channel": "Customer Success Email",
        "pitch": "“Let’s review your current plan together to make sure you’re getting the best value and bonus loyalty points.”",
        "sim_changes": {"TechSupport": "Yes"},
    }


def apply_budget_prioritization(
    scored_df: pd.DataFrame, budget: float, cost_per_offer: float
) -> pd.DataFrame:
    """High-risk customer-der revenue-at-risk onujayi prioritize kore budget-er bhitore target list banay."""
    df = scored_df.copy()
    remaining_budget = float(budget)
    campaign_status = []
    est_saved_list = []

    for _, r in df.iterrows():
        is_high = r["risk_tier"] == "High Risk"
        annual_risk = float(r["annual_revenue_at_risk"])

        if is_high and remaining_budget >= cost_per_offer:
            remaining_budget -= cost_per_offer
            campaign_status.append("✅ Targeted (In Budget)")
            est_saved_list.append(round(annual_risk * 0.35, 2))
        elif is_high:
            campaign_status.append("⏸️ High Risk (Budget Cap)")
            est_saved_list.append(0.0)
        else:
            campaign_status.append("ℹ️ Monitor Only")
            est_saved_list.append(0.0)

    df["campaign_status"] = campaign_status
    df["est_annual_saved_$"] = est_saved_list
    return df


@st.cache_resource
def load_model_bundle(path: Path):
    """Model bundle-ke cache kore rakhe jate bar-bar disk read korte na hoy."""
    return joblib.load(path)


# Step 5: Hero Banner
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">📡 PulseGuard — Telecom Churn & Retention Studio</p>
        <p class="hero-sub">XGBoost + SHAP risk scoring • NLP complaint sentiment • Budget-aware batch retention</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Step 6: Sidebar Inputs
st.sidebar.header("Customer Profile Input")
preset_choice = st.sidebar.selectbox("Quick Preset", ["Custom", *PRESETS.keys()])
base = PRESETS.get(preset_choice, PRESETS["High-Risk New Fiber User"])

tenure = st.sidebar.slider("Tenure (Months)", 0, 72, int(base["tenure"]))
contract = st.sidebar.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"],
    index=["Month-to-month", "One year", "Two year"].index(base["Contract"]),
)
monthly_charges = st.sidebar.slider(
    "Monthly Charges ($)", 18.0, 120.0, float(base["MonthlyCharges"]), step=0.5
)
internet_service = st.sidebar.selectbox(
    "Internet Service",
    ["Fiber optic", "DSL", "No"],
    index=["Fiber optic", "DSL", "No"].index(base["InternetService"]),
)
tech_support = st.sidebar.selectbox(
    "Tech Support", ["No", "Yes"], index=["No", "Yes"].index(base["TechSupport"])
)
online_security = st.sidebar.selectbox(
    "Online Security", ["No", "Yes"], index=["No", "Yes"].index(base["OnlineSecurity"])
)
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    index=[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ].index(base["PaymentMethod"]),
)
paperless_billing = st.sidebar.selectbox(
    "Paperless Billing", ["Yes", "No"], index=["Yes", "No"].index(base["PaperlessBilling"])
)
threshold = st.sidebar.slider("High-Risk Threshold", 0.20, 0.85, 0.50, step=0.05)

customer_row = {
    "tenure": tenure,
    "Contract": contract,
    "MonthlyCharges": monthly_charges,
    "InternetService": internet_service,
    "TechSupport": tech_support,
    "OnlineSecurity": online_security,
    "PaymentMethod": payment_method,
    "PaperlessBilling": paperless_billing,
    "TotalCharges": round(tenure * monthly_charges, 2),
}

# Step 7: Tabular Model Prediction
metrics = {}
if MODEL_PATH.exists():
    bundle = load_model_bundle(MODEL_PATH)
    base_prob, top_reasons, metrics = predict_churn_and_reasons(bundle, customer_row)
    auc_txt = f"AUC {metrics['roc_auc']}" if metrics.get("roc_auc") else "Active"
    model_status_txt = f"XGBoost + SHAP ({auc_txt})"
else:
    bundle = None
    base_prob, top_reasons = heuristic_risk_and_reasons(customer_row)
    model_status_txt = "Fallback Mode"

# Step 8: Main Tabs
tab_single, tab_batch = st.tabs(["🎯 Single Customer Simulator", "📂 Batch CSV Scoring & ROI"])

with tab_single:
    # Step 8A: Optional NLP Ticket / Complaint Input Box
    st.subheader("💬 Customer Support Ticket / Feedback (NLP Sentiment)")
    t_col1, t_col2 = st.columns([1, 2.2])
    with t_col1:
        sample_ticket_choice = st.selectbox("Sample Ticket Preset", list(SAMPLE_TICKETS.keys()))
    with t_col2:
        ticket_text = st.text_area(
            "Recent Chat / Support Complaint Text",
            value=SAMPLE_TICKETS[sample_ticket_choice],
            height=72,
            placeholder="Type or paste customer support chat, complaint, or feedback...",
        )

    ticket_info = analyze_ticket_nlp(ticket_text)
    final_prob = float(np.clip(base_prob + ticket_info["risk_adjustment"], 0.01, 0.99))

    if ticket_info["has_text"]:
        st.caption(
            f"NLP Engine: **{ticket_info['engine']}** • Sentiment: **{ticket_info['sentiment']}** "
            f"(conf: {ticket_info['confidence']:.0%}) • Topic: **{ticket_info['issue_topic']}** • "
            f"Risk Shift: **{ticket_info['risk_adjustment'] * 100:+.1f}%** (Base {base_prob * 100:.1f}% → Adjusted {final_prob * 100:.1f}%)"
        )

    is_high_risk = final_prob >= threshold
    risk_label = "High Risk" if is_high_risk else ("Moderate Risk" if final_prob >= 0.30 else "Low Risk")
    risk_color = "#f87171" if is_high_risk else ("#fbbf24" if final_prob >= 0.30 else "#4ade80")
    expected_annual_at_risk = monthly_charges * 12 * final_prob

    rec = get_retention_action(customer_row, top_reasons, final_prob, ticket_info)
    sim_row = dict(customer_row)
    sim_row.update(rec.get("sim_changes", {}))
    if bundle is not None:
        sim_base_prob, _, _ = predict_churn_and_reasons(bundle, sim_row)
    else:
        sim_base_prob, _ = heuristic_risk_and_reasons(sim_row)
    sim_prob = float(np.clip(sim_base_prob + max(0.0, ticket_info["risk_adjustment"] * 0.5), 0.01, 0.99))

    risk_drop = max(0.0, final_prob - sim_prob)
    projected_saved = monthly_charges * 12 * risk_drop

    # Step 8B: Top 4 KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Churn Probability</div>
            <p class="kpi-value" style="color:{risk_color};">{final_prob * 100:.1f}%</p>
            <div class="kpi-sub">Base model: {base_prob * 100:.1f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Risk Tier</div>
            <p class="kpi-value" style="color:{risk_color};">{risk_label}</p>
            <div class="kpi-sub">Threshold: {threshold * 100:.0f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Annual Revenue At Risk</div>
            <p class="kpi-value">${expected_annual_at_risk:.0f}/yr</p>
            <div class="kpi-sub">${monthly_charges:.2f}/mo • {tenure}m tenure</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c4.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Potential Savings (What-If)</div>
            <p class="kpi-value" style="color:#4ade80;">${projected_saved:.0f}/yr</p>
            <div class="kpi-sub">{model_status_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Step 8C: Donut Gauge + SHAP Diverging Chart
    g1, g2 = st.columns([1, 1.6])

    with g1:
        st.subheader("Churn Risk Gauge")
        gauge_df = pd.DataFrame(
            {
                "Status": ["Churn Risk", "Stay Probability"],
                "Value": [round(final_prob * 100, 1), round((1 - final_prob) * 100, 1)],
            }
        )
        donut = (
            alt.Chart(gauge_df)
            .mark_arc(innerRadius=68, outerRadius=105)
            .encode(
                theta=alt.Theta("Value:Q"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(domain=["Churn Risk", "Stay Probability"], range=[risk_color, "#1e293b"]),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["Status", alt.Tooltip("Value:Q", format=".1f")],
            )
            .properties(height=270)
        )
        st.altair_chart(donut, use_container_width=True)

    with g2:
        st.subheader("Top SHAP Churn Drivers (Red = +Risk, Green = -Risk)")
        if top_reasons:
            shap_df = pd.DataFrame(
                [
                    {
                        "Driver": prettify_feature(feat),
                        "Impact": round(val, 4),
                        "Direction": "Increases Risk" if val > 0 else "Reduces Risk",
                    }
                    for feat, val in top_reasons
                ]
            )
            shap_chart = (
                alt.Chart(shap_df)
                .mark_bar(cornerRadius=4)
                .encode(
                    x=alt.X("Impact:Q", title="SHAP Impact on Churn"),
                    y=alt.Y("Driver:N", sort="-x", title=""),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(
                            domain=["Increases Risk", "Reduces Risk"],
                            range=["#f87171", "#4ade80"],
                        ),
                        legend=alt.Legend(orient="bottom"),
                    ),
                    tooltip=["Driver", alt.Tooltip("Impact:Q", format="+.3f"), "Direction"],
                )
                .properties(height=270)
            )
            st.altair_chart(shap_chart, use_container_width=True)

    st.divider()

    # Step 8D: Tailored Retention Playbook + What-If Before/After Chart
    left, right = st.columns([1.2, 1])

    with left:
        st.subheader("Recommended Retention Playbook")
        if is_high_risk:
            st.error(f"**Priority Action:** {rec['action']}")
        elif final_prob >= 0.30:
            st.warning(f"**Preventive Action:** {rec['action']}")
        else:
            st.success(f"**Loyalty Touchpoint:** {rec['action']}")

        st.write(f"**Why This Works:** {rec['reason']}")
        st.write(f"**Best Channel:** {rec['channel']}")
        st.markdown(
            f"""
            <div class="pitch-box">
                <strong>Suggested Retention Script:</strong><br/>
                {rec['pitch']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("What-If Action Impact")
        if rec.get("sim_changes"):
            comp_df = pd.DataFrame(
                {
                    "Scenario": ["Current Risk", "After Action"],
                    "Churn %": [round(final_prob * 100, 1), round(sim_prob * 100, 1)],
                }
            )
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar(size=55, cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("Scenario:N", title=""),
                    y=alt.Y("Churn %:Q", scale=alt.Scale(domain=[0, 100]), title="Churn Probability (%)"),
                    color=alt.Color(
                        "Scenario:N",
                        scale=alt.Scale(domain=["Current Risk", "After Action"], range=[risk_color, "#38bdf8"]),
                        legend=None,
                    ),
                    tooltip=["Scenario", alt.Tooltip("Churn %:Q", format=".1f")],
                )
                .properties(height=230)
            )
            st.altair_chart(comp_chart, use_container_width=True)
            st.caption(f"Simulated change: `{rec['sim_changes']}` → Risk drops by **{risk_drop * 100:.1f}%**")
        else:
            st.info("Customer is already Low Risk — no discount intervention needed; focus on loyalty & referrals.")

with tab_batch:
    # Step 8E: Batch Scoring, Risk Filter, Budget Prioritizer, & Customer Inspector
    st.subheader("Batch Customer Scoring, Risk Filter & Budget Prioritizer")
    st.caption(
        "Upload a CSV with customer columns (optional `customer_id` and optional `complaint_text` for NLP sentiment)."
    )

    f1, f2, f3 = st.columns([1.2, 1.2, 1.2])
    with f1:
        retention_budget = st.number_input(
            "Retention Campaign Budget ($)", min_value=0.0, max_value=100000.0, value=150.0, step=25.0
        )
    with f2:
        cost_per_offer = st.number_input(
            "Offer Cost per Customer ($)", min_value=1.0, max_value=500.0, value=25.0, step=5.0
        )
    with f3:
        tier_filter = st.selectbox(
            "Filter by Risk Tier", ["All", "High Risk", "Moderate Risk", "Low Risk"]
        )

    uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        rows = []

        for idx, r in batch_df.iterrows():
            row_dict = r.to_dict()
            cust_label = str(row_dict.get("customer_id", f"Row-{idx + 1}"))
            if bundle is not None:
                p_base, reasons, _ = predict_churn_and_reasons(bundle, row_dict)
            else:
                p_base, reasons = heuristic_risk_and_reasons(row_dict)

            t_info = analyze_ticket_nlp(str(row_dict.get("complaint_text", "")))
            p = float(np.clip(p_base + t_info["risk_adjustment"], 0.01, 0.99))
            act = get_retention_action(row_dict, reasons, p, t_info)
            tier = "High Risk" if p >= threshold else ("Moderate Risk" if p >= 0.30 else "Low Risk")
            m_charge = float(row_dict.get("MonthlyCharges", 0.0))
            ann_risk = round(m_charge * 12 * p, 2)

            rows.append(
                {
                    "customer_label": cust_label,
                    **row_dict,
                    "churn_probability": round(p, 4),
                    "nlp_sentiment": t_info["sentiment"],
                    "risk_tier": tier,
                    "annual_revenue_at_risk": ann_risk,
                    "recommended_action": act["action"],
                    "_reasons": reasons,
                    "_action_obj": act,
                }
            )

        scored_df = (
            pd.DataFrame(rows)
            .sort_values("annual_revenue_at_risk", ascending=False)
            .reset_index(drop=True)
        )
        prioritized_df = apply_budget_prioritization(scored_df, retention_budget, cost_per_offer)

        high_cnt = int((prioritized_df["risk_tier"] == "High Risk").sum())
        targeted_cnt = int((prioritized_df["campaign_status"] == "✅ Targeted (In Budget)").sum())
        est_saved_total = float(prioritized_df["est_annual_saved_$"].sum())

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Total Scored", len(prioritized_df))
        b2.metric("High-Risk Customers", high_cnt)
        b3.metric("Targeted in Budget", f"{targeted_cnt}/{high_cnt}")
        b4.metric("Est. Annual Revenue Saved", f"${est_saved_total:,.0f}/yr")

        tier_counts = prioritized_df["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["Risk Tier", "Customers"]
        tier_chart = (
            alt.Chart(tier_counts)
            .mark_bar(cornerRadius=5)
            .encode(
                x=alt.X("Risk Tier:N", sort=["High Risk", "Moderate Risk", "Low Risk"], title=""),
                y=alt.Y("Customers:Q", title="Number of Customers"),
                color=alt.Color(
                    "Risk Tier:N",
                    scale=alt.Scale(
                        domain=["High Risk", "Moderate Risk", "Low Risk"],
                        range=["#f87171", "#fbbf24", "#4ade80"],
                    ),
                    legend=None,
                ),
                tooltip=["Risk Tier", "Customers"],
            )
            .properties(height=210)
        )
        st.altair_chart(tier_chart, use_container_width=True)

        display_df = (
            prioritized_df
            if tier_filter == "All"
            else prioritized_df[prioritized_df["risk_tier"] == tier_filter]
        )
        clean_cols = [c for c in display_df.columns if not c.startswith("_")]
        st.dataframe(display_df[clean_cols], use_container_width=True)

        st.download_button(
            "Download Prioritized Scored CSV",
            data=display_df[clean_cols].to_csv(index=False).encode("utf-8"),
            file_name="churn_retention_prioritized.csv",
            mime="text/csv",
        )

        st.divider()

        st.subheader("Inspect Specific Customer from Batch")
        selected_cust = st.selectbox(
            "Select Customer to Inspect",
            options=prioritized_df["customer_label"].tolist(),
        )
        sel_row = prioritized_df[prioritized_df["customer_label"] == selected_cust].iloc[0]
        sel_reasons = sel_row["_reasons"]
        sel_act = sel_row["_action_obj"]

        ic1, ic2 = st.columns([1.2, 1])
        with ic1:
            st.markdown(
                f"**Selected:** `{sel_row['customer_label']}` • **Churn Prob:** `{sel_row['churn_probability'] * 100:.1f}%` • **Tier:** `{sel_row['risk_tier']}`"
            )
            for feat, val in sel_reasons[:4]:
                badge = "🔴 +Risk" if val > 0 else "🟢 -Risk"
                st.write(f"{badge} **{prettify_feature(feat)}**: `{val:+.3f}`")
        with ic2:
            st.info(f"**Action:** {sel_act['action']}")
            st.write(f"**Channel:** {sel_act['channel']}")
            st.markdown(
                f"""
                <div class="pitch-box">
                    <strong>Retention Script:</strong><br/>
                    {sel_act['pitch']}
                </div>
                """,
                unsafe_allow_html=True,
            )

# RUN: python -m streamlit run app.py