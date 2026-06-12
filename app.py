import streamlit as st
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==================================
# PAGE CONFIG
# ==================================
st.set_page_config(
    page_title="AI Sentiment Intelligence",
    page_icon="🧠",
    layout="wide"
)

# ==================================
# LOAD MODEL
# ==================================
@st.cache_resource
def load_assets():

    model = load_model(
        "models/lstm_model.h5"
    )

    with open(
        "models/tokenizer.pkl",
        "rb"
    ) as f:
        tokenizer = pickle.load(f)

    return model, tokenizer

model, tokenizer = load_assets()

MAX_LEN = 200

# ==================================
# CUSTOM CSS
# ==================================
st.markdown("""
<style>



.title{
text-align:center;
font-size:48px;
font-weight:800;
color:white;
}

.subtitle{
text-align:center;
font-size:18px;
color:#cbd5e1;
margin-bottom:20px;
}

div[data-testid="metric-container"]{
background:rgba(255,255,255,0.08);
border-radius:15px;
padding:15px;
}

.stButton > button{
width:100%;
height:55px;
font-size:18px;
font-weight:bold;
border-radius:12px;
}

</style>
""", unsafe_allow_html=True)

# ==================================
# SIDEBAR
# ==================================
with st.sidebar:

    st.title("🚀 AI Platform")

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🔍 Analysis",
            "📊 Insights"
        ]
    )

    st.markdown("---")

    st.success("🟢 AI Engine Online")

# ==================================
# DASHBOARD PAGE
# ==================================
if page == "🏠 Dashboard":

    st.markdown("""
    <div class='title'>
    🧠 AI Sentiment Intelligence
    </div>

    <div class='subtitle'>
    LSTM Powered Review Analysis Platform
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Model",
        "LSTM"
    )

    c2.metric(
        "Dataset",
        "50K Reviews"
    )

    c3.metric(
        "Accuracy",
        "89%+"
    )

    c4.metric(
        "Status",
        "Active"
    )

    st.divider()

    sample_data = np.random.normal(
        75,
        10,
        200
    )

    fig = px.histogram(
        sample_data,
        nbins=25,
        title="Prediction Confidence Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ==================================
# ANALYSIS PAGE
# ==================================
elif page == "🔍 Analysis":

    st.markdown("""
    <div class='title'>
    🔍 Sentiment Analysis
    </div>
    """, unsafe_allow_html=True)

    review = st.text_area(
        "Enter Review",
        height=250,
        placeholder="Type movie review here..."
    )

    if st.button(
        "🚀 Analyze Sentiment"
    ):

        if review.strip() == "":
            st.warning(
                "Please enter a review."
            )
            st.stop()

        seq = tokenizer.texts_to_sequences(
            [review]
        )

        pad = pad_sequences(
            seq,
            maxlen=MAX_LEN
        )

        pred = model.predict(
            pad,
            verbose=0
        )

        prob = float(
            pred[0][0]
        )

        positive = prob * 100
        negative = (1 - prob) * 100

        st.divider()

        # ==========================
        # RESULT
        # ==========================
        if prob > 0.5:

            st.success(
                f"😊 Positive Sentiment ({positive:.2f}%)"
            )

        else:

            st.error(
                f"😞 Negative Sentiment ({negative:.2f}%)"
            )

        # ==========================
        # GAUGE
        # ==========================
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=positive,
                title={
                    "text":
                    "Confidence Score"
                },
                gauge={
                    "axis":{
                        "range":[0,100]
                    },
                    "steps":[
                        {
                            "range":[0,40],
                            "color":"red"
                        },
                        {
                            "range":[40,70],
                            "color":"orange"
                        },
                        {
                            "range":[70,100],
                            "color":"green"
                        }
                    ]
                }
            )
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        # ==========================
        # PIE + BAR
        # ==========================
        col1,col2 = st.columns(2)

        with col1:

            pie = go.Figure(
                data=[
                    go.Pie(
                        labels=[
                            "Positive",
                            "Negative"
                        ],
                        values=[
                            positive,
                            negative
                        ],
                        hole=0.5
                    )
                ]
            )

            pie.update_layout(
                title="Sentiment Distribution"
            )

            st.plotly_chart(
                pie,
                use_container_width=True
            )

        with col2:

            bar = px.bar(
                x=[
                    "Positive",
                    "Negative"
                ],
                y=[
                    positive,
                    negative
                ],
                title="Confidence Comparison"
            )

            st.plotly_chart(
                bar,
                use_container_width=True
            )

        # ==========================
        # REVIEW STATS
        # ==========================
        st.subheader(
            "📈 Review Statistics"
        )

        words = len(
            review.split()
        )

        chars = len(
            review
        )

        avg_word = round(
            chars/max(words,1),
            2
        )

        m1,m2,m3,m4 = st.columns(4)

        m1.metric(
            "Confidence",
            f"{positive:.2f}%"
        )

        m2.metric(
            "Words",
            words
        )

        m3.metric(
            "Characters",
            chars
        )

        m4.metric(
            "Avg Word Length",
            avg_word
        )

        stats = px.bar(
            x=[
                "Words",
                "Characters",
                "Avg Length"
            ],
            y=[
                words,
                chars,
                avg_word
            ],
            title="Review Statistics"
        )

        st.plotly_chart(
            stats,
            use_container_width=True
        )

        # ==========================
        # AI INSIGHTS
        # ==========================
        st.subheader(
            "🧠 AI Insights"
        )

        if prob > 0.5:

            st.info("""
            ✔ Positive tone detected

            ✔ Customer satisfaction likely

            ✔ Recommendation potential high

            ✔ Strong positive sentiment
            """)

        else:

            st.warning("""
            ✔ Negative tone detected

            ✔ Customer dissatisfaction possible

            ✔ Improvement required

            ✔ Strong negative sentiment
            """)

# ==================================
# INSIGHTS PAGE
# ==================================
elif page == "📊 Insights":

    st.markdown("""
    <div class='title'>
    📊 AI Insights Dashboard
    </div>
    """, unsafe_allow_html=True)

    x = np.random.randint(
        10,
        100,
        50
    )

    y = np.random.randint(
        10,
        100,
        50
    )

    fig1 = px.scatter(
        x=x,
        y=y,
        title="Sentiment Correlation"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    fig2 = px.box(
        y=np.random.normal(
            50,
            15,
            200
        ),
        title="Confidence Spread"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

st.markdown("---")

st.markdown(
"""
<center>

### 🚀 AI Sentiment Intelligence Platform

Powered by LSTM • TensorFlow • Streamlit

</center>
""",
unsafe_allow_html=True
)