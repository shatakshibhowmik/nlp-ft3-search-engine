import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
nltk.download(['punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger'], quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk import pos_tag, word_tokenize
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
st.set_page_config(page_title="NLP Search Engine", layout="wide")
st.title("🔍 TF-IDF Powered Document Search Engine")
st.markdown("**Unit 1 NLP Project | Tokenization → Stemming → TF-IDF → Cosine Similarity Search**")

# Load dataset
@st.cache_data
def load_data():
    from sklearn.datasets import fetch_20newsgroups
    categories = ['alt.atheism', 'sci.space', 'comp.graphics']
    data = fetch_20newsgroups(subset='train', categories=categories, 
                              remove=('headers', 'footers', 'quotes'), 
                              random_state=42)
    df = pd.DataFrame({'document': data.data[:150]})
    df['id'] = range(1, len(df)+1)
    return df

df = load_data()

# Preprocessing function (Unit 1)
def preprocess(text):
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    tokens = word_tokenize(text.lower())
    tokens = [stemmer.stem(t) for t in tokens if t.isalnum() and t not in stop_words]
    return " ".join(tokens)

# Preprocess ALL documents once (this fixes the KeyError)
@st.cache_data
def get_cleaned_df(df):
    df = df.copy()
    df['clean'] = df['document'].apply(preprocess)
    return df

df = get_cleaned_df(df)

# Sidebar
st.sidebar.header("📊 Dataset Info")
st.sidebar.write(f"**Total Documents:** {len(df)}")
st.sidebar.write(f"**Categories:** alt.atheism, sci.space, comp.graphics")

if st.sidebar.button("Show Sample Documents"):
    st.sidebar.dataframe(df.head(5)[['id', 'document']], use_container_width=True)

# Main tabs
tab1, tab2, tab3 = st.tabs(["🔎 Search Engine", "📈 Visualizations", "🧪 Analysis"])

with tab1:
    st.subheader("Search Documents")
    query = st.text_input("Enter your search query:", placeholder="e.g., artificial intelligence in space")
    
    if st.button("🔍 Search") and query:
        with st.spinner("Processing with TF-IDF + Cosine Similarity..."):
            clean_query = preprocess(query)
            
            # TF-IDF Vectorizer
            vectorizer = TfidfVectorizer(ngram_range=(1,2))
            tfidf_matrix = vectorizer.fit_transform(df['clean'])
            query_vec = vectorizer.transform([clean_query])
            
            # Cosine Similarity (Search Technique)
            similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
            df_temp = df.copy()
            df_temp['similarity'] = similarities
            results = df_temp.sort_values('similarity', ascending=False).head(10)
            
            st.success(f"Found {len(results)} relevant documents!")
            for _, row in results.iterrows():
                st.write(f"**Document #{row['id']}** (Score: {row['similarity']:.4f})")
                st.write(row['document'][:500] + "...")
                st.divider()

with tab2:
    st.subheader("Word Cloud & Top Words")
    all_text = " ".join(df['clean'])
    wordcloud = WordCloud(width=800, height=400, background_color='black').generate(all_text)
    fig, ax = plt.subplots()
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    st.pyplot(fig)
    
    # Top words
    tfidf = TfidfVectorizer(max_features=20)
    X = tfidf.fit_transform(df['clean'])
    top_words = pd.DataFrame({
        'word': tfidf.get_feature_names_out(),
        'score': X.mean(axis=0).A1
    }).sort_values('score', ascending=False)
    st.plotly_chart(px.bar(top_words, x='word', y='score', title="Top 20 TF-IDF Words"))

with tab3:
    st.subheader("Document Analysis (POS Tagging & N-grams)")
    doc_id = st.number_input("Enter Document ID to analyze", min_value=1, max_value=len(df))
    if st.button("Analyze"):
        text = df.iloc[doc_id-1]['document']
        st.write("**Original Text:**", text[:500] + "...")
        
        # POS Tagging
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        st.write("**Part-of-Speech Tags:**")
        st.dataframe(pd.DataFrame(pos_tags, columns=['Token', 'POS']))

st.caption("✅ Built with Streamlit | Real 20 Newsgroups dataset | Covers Unit 1 NLP topics")