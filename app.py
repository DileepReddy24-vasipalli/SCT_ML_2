import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


st.title("🛍️ Mall Customer Segmentation App")
st.write("Based on customers spending money and buying They are catogerised .")


uploaded_file = st.file_uploader("Your Mall_Customers.csv Upload file here", type="csv")

if uploaded_file is not None:
    
    df = pd.read_csv('Mall_Customers.csv')
    st.write("Your Data preview :", df.head())

    
    k_value = st.slider("How many clusters you want ?", min_value=2, max_value=10, value=5)
    
    X = df.iloc[:, [3, 4]].values

    kmeans = KMeans(n_clusters=k_value, init='k-means++', random_state=42)
    y_kmeans = kmeans.fit_predict(X)

    st.subheader(f"{k_value} Final result using clusters :")

    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='rainbow', s=100)
    ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='black', marker='X', label='Centroids')
    
    ax.set_xlabel('Annual Income (k$)')
    ax.set_ylabel('Spending Score (1-100)')
    ax.legend()
    
   
    st.pyplot(fig)
    st.success("Your model run sucessfully..")