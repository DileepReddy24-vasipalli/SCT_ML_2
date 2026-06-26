import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


st.title("🛍️ Mall Customer Segmentation App")
st.write("కస్టమర్ల ఆదాయం మరియు ఖర్చుల ఆధారంగా వారిని వేర్వేరు గ్రూపులుగా (Clusters) విభజించే మెషిన్ లెర్నింగ్ అప్లికేషన్.")


uploaded_file = st.file_uploader("మీ Mall_Customers.csv ఫైల్‌ని ఇక్కడ అప్‌లోడ్ చేయండి", type="csv")

if uploaded_file is not None:
    
    df = pd.read_csv('Mall_Customers.csv')
    st.write("మీ డేటా ప్రివ్యూ:", df.head())

    
    k_value = st.slider("మీకు ఎన్ని క్లస్టర్లు (గ్రూపులు) కావాలి?", min_value=2, max_value=10, value=5)
    
    X = df.iloc[:, [3, 4]].values

    kmeans = KMeans(n_clusters=k_value, init='k-means++', random_state=42)
    y_kmeans = kmeans.fit_predict(X)

    st.subheader(f"{k_value} క్లస్టర్లతో ఫైనల్ రిజల్ట్:")

    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='rainbow', s=100)
    ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='black', marker='X', label='Centroids')
    
    ax.set_xlabel('Annual Income (k$)')
    ax.set_ylabel('Spending Score (1-100)')
    ax.legend()
    
   
    st.pyplot(fig)
    st.success("అభినందనలు! మోడల్ విజయవంతంగా రన్ అయ్యింది.")