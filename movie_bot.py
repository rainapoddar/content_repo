import streamlit as st
import random

st.title("🎬 Movie Recommendation Chatbot")

# Movie database
movies = {
    "Action": ["John Wick", "Mad Max", "The Dark Knight", "Avengers"],
    "Comedy": ["The Mask", "Mr. Bean", "3 Idiots", "Jumanji"],
    "Horror": ["The Conjuring", "Insidious", "Annabelle", "It"],
    "Romance": ["Titanic", "The Notebook", "La La Land", "A Walk to Remember"]
}

# Create session state to store recommended movies
if "recommended_movies" not in st.session_state:
    st.session_state.recommended_movies = []

# Ask for favorite genre
genre = st.selectbox(
    "What is your favorite movie genre?", 
    list(movies.keys())
)

# Recommend button
if st.button("Recommend Movie"):
    
    # Movies not recommended yet
    available_movies = [
        movie for movie in movies[genre]
        if movie not in st.session_state.recommended_movies
    ]
    
    if available_movies:
        movie = random.choice(available_movies)
        st.session_state.recommended_movies.append(movie)
        st.success(f"🎥 Recommended Movie: {movie}")
    else:
        st.warning("No more new movies available in this genre!")

# Show recommendation history
st.subheader("📜 Previously Recommended Movies")

if st.session_state.recommended_movies:
    for movie in st.session_state.recommended_movies:
        st.write("•", movie)
else:
    st.write("No movies recommended yet.")