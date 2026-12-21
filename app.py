import joblib, nltk, pandas as pd, streamlit as st
from nlp_utils import clean_text, heuristic_sentiment

st.set_page_config(page_title='Airline Tweet Sentiment Analyzer')
for r in ['punkt','punkt_tab','vader_lexicon','averaged_perceptron_tagger','averaged_perceptron_tagger_eng']:
    try:
        nltk.download(r, quiet=True)
    except Exception:
        pass

@st.cache_resource
def load_model():
    return joblib.load('sentiment_model.joblib')

st.title('Airline Tweet Sentiment Analyzer')
st.sidebar.header('About')
st.sidebar.write('NLP practical using the Kaggle Twitter US Airline Sentiment dataset.')

def fill(value):
    st.session_state.text = value

examples = ['Thank you for the amazing crew!', 'My flight is delayed again and nobody helps', 'What time is boarding?']
for i, (col, ex) in enumerate(zip(st.columns(3), examples), 1):
    col.button(f'Example {i}', on_click=fill, args=(ex,))

text = st.text_area('Enter a tweet', key='text')
approach = st.radio('Approach', ['Heuristic', 'VADER', 'ML model'], index=2, horizontal=True)

if st.button('Predict'):
    if not text.strip():
        st.warning('Please enter some text.')
        st.stop()
    if len(text) > 500:
        text = text[:500]
        st.info('Input was truncated to 500 characters.')
    cleaned = clean_text(text)
    st.write('**Cleaned text:**', cleaned or '(empty)')
    if not cleaned:
        st.warning('No words left after cleaning, so no prediction was made.')
        st.stop()

    probs = None
    try:
        if approach == 'Heuristic':
            label = heuristic_sentiment(text)
        elif approach == 'VADER':
            from nltk.sentiment import SentimentIntensityAnalyzer
            c = SentimentIntensityAnalyzer().polarity_scores(text)['compound']
            label = 'positive' if c >= 0.05 else 'negative' if c <= -0.05 else 'neutral'
        else:
            model = load_model()
            label = model.predict([cleaned])[0]
            probs = pd.Series(model.predict_proba([cleaned])[0], index=model.classes_)
    except Exception as e:
        st.error(f'Prediction failed: {e}')
        st.stop()

    show = {'positive': st.success, 'neutral': st.warning, 'negative': st.error}[label]
    show(f'Sentiment: {label}')
    if probs is not None:
        st.bar_chart(probs)
    with st.expander('POS tags'):
        try:
            st.table(pd.DataFrame(nltk.pos_tag(cleaned.split()), columns=['word', 'tag']))
        except LookupError:
            st.write('NLTK tagger data is not available.')
