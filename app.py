import pickle
import streamlit as st
import requests
import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast

st.set_page_config(page_title="Movie Recommender System", page_icon="🎬", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Montserrat:wght@700;900&display=swap');

    .stApp {
        background-color: #0f0f0f;
        background-image: radial-gradient(ellipse at top, #1a1a2e 0%, #0f0f0f 100%);
    }

    * {
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 700 !important;
    }

    h1 {
        color: #e50914 !important;
        font-family: 'Bebas Neue', cursive !important;
        font-size: 4.5rem !important;
        font-weight: 900 !important;
        text-align: center !important;
        letter-spacing: 8px !important;
        text-shadow: 0 0 30px rgba(229, 9, 20, 0.6), 0 0 60px rgba(229, 9, 20, 0.2);
        padding: 30px 0 10px 0 !important;
        margin-bottom: 0 !important;
    }

    .subtitle {
        text-align: center;
        color: #888888;
        font-size: 0.85rem;
        letter-spacing: 4px;
        text-transform: uppercase;
        margin-bottom: 40px;
        margin-top: -10px;
    }

    .red-divider {
        height: 3px;
        background: linear-gradient(to right, transparent, #e50914, transparent);
        margin: 10px auto 40px auto;
        width: 60%;
        border-radius: 2px;
    }

    label {
        color: #ffffff !important;
        font-size: 0.9rem !important;
        letter-spacing: 3px !important;
        text-transform: uppercase !important;
    }

    .stSelectbox > div > div {
        background-color: #1a1a1a !important;
        color: white !important;
        border: 2px solid #333 !important;
        border-radius: 10px !important;
        font-size: 1rem !important;
        padding: 4px !important;
        transition: border 0.3s ease !important;
    }

    .stSelectbox > div > div:hover {
        border: 2px solid #e50914 !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #e50914, #b20710) !important;
        color: white !important;
        font-size: 1rem !important;
        font-weight: 900 !important;
        letter-spacing: 4px !important;
        text-transform: uppercase !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 14px 30px !important;
        width: 100% !important;
        margin-top: 10px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(229, 9, 20, 0.3) !important;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #ff1a1a, #e50914) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(229, 9, 20, 0.6) !important;
    }

    .stButton > button:active {
        transform: translateY(0px) !important;
    }

    .movie-card {
        background: linear-gradient(145deg, #1a1a1a, #111111);
        border-radius: 12px;
        padding: 10px;
        border: 1px solid #222;
        transition: all 0.3s ease;
        text-align: center;
    }

    .movie-card:hover {
        border-color: #e50914;
        box-shadow: 0 0 20px rgba(229, 9, 20, 0.3);
        transform: translateY(-5px);
    }

    .movie-title {
        color: #ffffff !important;
        text-align: center !important;
        font-size: 0.8rem !important;
        font-weight: 800 !important;
        letter-spacing: 1px !important;
        margin-top: 10px !important;
        padding: 4px !important;
        text-transform: uppercase !important;
    }

    img {
        border-radius: 10px !important;
        border: 2px solid #222 !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }

    img:hover {
        border-color: #e50914 !important;
        box-shadow: 0 0 20px rgba(229, 9, 20, 0.4) !important;
    }

    h2, h3 {
        color: #ffffff !important;
        font-family: 'Bebas Neue', cursive !important;
        letter-spacing: 4px !important;
        text-align: center !important;
    }

    .rec-label {
        text-align: center;
        color: #888;
        font-size: 0.75rem;
        letter-spacing: 5px;
        text-transform: uppercase;
        margin: 30px 0 20px 0;
    }

    .rec-title {
        text-align: center;
        color: #ffffff;
        font-family: 'Bebas Neue', cursive;
        font-size: 2rem;
        letter-spacing: 6px;
        margin-bottom: 30px;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #111; }
    ::-webkit-scrollbar-thumb { background: #e50914; border-radius: 3px; }

    </style>
""", unsafe_allow_html=True)


def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]

def convert_cast(text):
    return [i['name'] for i in ast.literal_eval(text)[:3]]

def fetch_director(text):
    return [i['name'] for i in ast.literal_eval(text) if i['job'] == 'Director']

def collapse(lst):
    return [i.replace(" ", "") for i in lst]

@st.cache_data
def load_and_process_data():
    movies = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')

    movies = movies.merge(credits, on='title')
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)

    movies['genres'] = movies['genres'].apply(convert)
    movies['keywords'] = movies['keywords'].apply(convert)
    movies['cast'] = movies['cast'].apply(convert_cast)
    movies['crew'] = movies['crew'].apply(fetch_director)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    movies['genres'] = movies['genres'].apply(collapse)
    movies['keywords'] = movies['keywords'].apply(collapse)
    movies['cast'] = movies['cast'].apply(collapse)
    movies['crew'] = movies['crew'].apply(collapse)

    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

    new_df = movies[['movie_id', 'title', 'tags']].copy()
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())

    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(new_df['tags']).toarray()
    similarity = cosine_similarity(vectors)

    return new_df, similarity


def fetch_poster(movie_id):
    try:
        url = "https://api.themoviedb.org/3/movie/{}?api_key=b45b1bf6716e8385fb8e7155902a8326&language=en-US".format(movie_id)
        data = requests.get(url, timeout=5)
        data = data.json()
        poster_path = data.get('poster_path')
        if poster_path:
            return "https://image.tmdb.org/t/p/w500/" + poster_path
        else:
            return "https://via.placeholder.com/500x750/1a1a1a/e50914?text=NO+POSTER"
    except:
        return "https://via.placeholder.com/500x750/1a1a1a/e50914?text=NO+POSTER"


def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = sorted(list(enumerate(similarity[index])), reverse=True, key=lambda x: x[1])
    recommended_movie_names = []
    recommended_movie_posters = []
    for i in distances[1:6]:
        movie_id = movies.iloc[i[0]].movie_id
        recommended_movie_posters.append(fetch_poster(movie_id))
        recommended_movie_names.append(movies.iloc[i[0]].title)
    return recommended_movie_names, recommended_movie_posters


st.markdown("<h1>🎬 MOVIE RECOMMENDER SYSTEM</h1>", unsafe_allow_html=True)
st.markdown('<p class="subtitle">Discover Your Next Favourite Film</p>', unsafe_allow_html=True)
st.markdown('<div class="red-divider"></div>', unsafe_allow_html=True)

with st.spinner('Loading movie data... please wait'):
    movies, similarity = load_and_process_data()

col_left, col_center, col_right = st.columns([1, 2, 1])
with col_center:
    selected_movie = st.selectbox("🎥  Type or select a movie", movies['title'].values)
    show_btn = st.button('🔍  SHOW RECOMMENDATIONS')

if show_btn:
    st.markdown('<p class="rec-label">Based on your selection</p>', unsafe_allow_html=True)
    st.markdown('<p class="rec-title">RECOMMENDED FOR YOU</p>', unsafe_allow_html=True)

    recommended_movie_names, recommended_movie_posters = recommend(selected_movie)

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown('<div class="movie-card">', unsafe_allow_html=True)
        st.image(recommended_movie_posters[0])
        st.markdown(f'<p class="movie-title">{recommended_movie_names[0]}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="movie-card">', unsafe_allow_html=True)
        st.image(recommended_movie_posters[1])
        st.markdown(f'<p class="movie-title">{recommended_movie_names[1]}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="movie-card">', unsafe_allow_html=True)
        st.image(recommended_movie_posters[2])
        st.markdown(f'<p class="movie-title">{recommended_movie_names[2]}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="movie-card">', unsafe_allow_html=True)
        st.image(recommended_movie_posters[3])
        st.markdown(f'<p class="movie-title">{recommended_movie_names[3]}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col5:
        st.markdown('<div class="movie-card">', unsafe_allow_html=True)
        st.image(recommended_movie_posters[4])
        st.markdown(f'<p class="movie-title">{recommended_movie_names[4]}</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="red-divider" style="margin-top:40px;"></div>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Powered by TMDB • Built with Streamlit</p>', unsafe_allow_html=True)