from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
import matplotlib.pyplot as plt

# Load dataset (Warning: big)
data = fetch_20newsgroups(subset='all')
texts = data.data

# TF-IDF
vectorizer = TfidfVectorizer(max_features=2000)
X = vectorizer.fit_transform(texts)

# K-means
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X)

# Dimension reduction (PCA alternative for sparse)
svd = TruncatedSVD(n_components=2, random_state=42)
X_2d = svd.fit_transform(X)

# Plot
plt.scatter(X_2d[:,0], X_2d[:,1], c=clusters, s=5)
plt.title("20 Newsgroups clustering (K-means + SVD)")
plt.show()

