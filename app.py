import numpy as np
import pandas as pd
import difflib
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("🎬 Movie Recommendation System")

# Load data
df = pd.read_csv("movies.csv")

# Preprocessing
selected_features = ['genres','keywords','tagline','cast','director']

for feature in selected_features:
    df[feature] = df[feature].fillna('')

combined_features = df['genres']+' '+df['keywords']+' '+df['tagline']+' '+df['cast']+' '+df['director']

# Vectorization
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)

# Similarity
similarity = cosine_similarity(feature_vectors)

# Movie list
list_of_all_titles = df['title'].tolist()

# UI input
movie_name = st.text_input("Enter your favourite movie:")

# Button
if st.button("Recommend"):

    find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)

    if find_close_match:
        close_match = find_close_match[0]

        index_of_the_movie = df[df.title == close_match]['index'].values[0]

        similarity_score = list(enumerate(similarity[index_of_the_movie]))

        sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

        st.subheader("🎯 Movies suggested for you:")

        i = 1
        for movie in sorted_similar_movies:
            index = movie[0]
            title_from_index = df[df.index == index]['title'].values[0]

            if i < 10:
                st.write(f"{i}. {title_from_index}")
                i += 1
    else:
        st.error("Movie not found. Try another name.")