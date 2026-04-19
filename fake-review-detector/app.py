import streamlit as st
import requests
import json
import plotly.graph_objects as go

st.set_page_config(page_title="Fake Review Detector Pro", page_icon="🔍", layout="wide")

st.title("🔍 Advanced Fake Review Detector")
st.markdown("*Powered by DistilBERT + SHAP Explainability*")

col1, col2 = st.columns([2, 1])

with col1:
    review_text = st.text_area("**Paste any product review:**", height=200, 
                                placeholder="Example: 'This product changed my life! Best purchase ever. 5 stars!'")
    
    if st.button("🚀 Analyze Review", type="primary", use_container_width=True):
        if review_text.strip():
            with st.spinner("Analyzing with AI..."):
                try:
                    response = requests.post("http://localhost:8000/predict", 
                                           json={"review_text": review_text})
                    
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Display prediction
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            if result['prediction'] == 'fake':
                                st.error(f"## ❌ FAKE REVIEW DETECTED")
                            else:
                                st.success(f"## ✅ REAL REVIEW")
                        
                        with col_b:
                            st.metric("Confidence", f"{result['confidence']*100:.1f}%")
                        
                        # Probability gauge
                        fig = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = result['fake_probability']*100,
                            title = {'text': "Fake Probability"},
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            gauge = {'axis': {'range': [0, 100]},
                                    'bar': {'color': "red" if result['fake_probability'] > 0.5 else "green"},
                                    'steps': [
                                        {'range': [0, 50], 'color': "lightgreen"},
                                        {'range': [50, 100], 'color': "lightred"}],
                                    'threshold': {'line': {'color': "red", 'width': 4},
                                                'thickness': 0.75, 'value': 90}}))
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # SHAP Explanation
                        if result['explanation']:
                            st.subheader("📊 Key Influential Words")
                            words = list(result['explanation'].keys())[:5]
                            scores = list(result['explanation'].values())[:5]
                            
                            for word, score in zip(words, scores):
                                color = "red" if score > 0 else "green"
                                st.markdown(f"<span style='color:{color}; font-size:20px'>**{word}**</span> <span style='color:gray'>(importance: {abs(score):.3f})</span>", unsafe_allow_html=True)
                    else:
                        st.error(f"API Error: {response.status_code}")
                        
                except requests.exceptions.ConnectionError:
                    st.error("⚠️ Cannot connect to API. Make sure api.py is running: `python api.py`")
        else:
            st.warning("Please enter a review to analyze")

with col2:
    st.markdown("### 📌 How It Works")
    st.markdown("""
    1. **DistilBERT Model** - State-of-the-art NLP
    2. **SHAP Explainability** - Shows why a review is fake
    3. **85%+ Accuracy** - Trained on 40,000+ reviews
    
    **Fake review indicators:**
    - Overly positive language
    - Repetitive phrases
    - Lack of specific details
    - Generic praise
    """)

st.markdown("---")
st.caption("Built with DistilBERT, SHAP, FastAPI, Streamlit | Fake Review Detector Pro")