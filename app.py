import streamlit as st
import pandas as pd
import pickle
import requests
import ast
import json
import os
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="MovieMind",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# TMDB API Key
TMDB_API_KEY = "2a3784e99a38cb44a993ba6f0f624fad"
BASE_POSTER_URL = "https://image.tmdb.org/t/p/w500"
BASE_API_URL = "https://api.themoviedb.org/3"

# Ratings file path
RATINGS_FILE = "user_ratings.json"

# Load user ratings from file
def load_user_ratings():
    """Load user ratings from JSON file"""
    if os.path.exists(RATINGS_FILE):
        try:
            with open(RATINGS_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

# Save user ratings to file
def save_user_ratings(ratings):
    """Save user ratings to JSON file"""
    try:
        with open(RATINGS_FILE, 'w') as f:
            json.dump(ratings, f, indent=2)
    except Exception as e:
        st.error(f"Error saving ratings: {e}")

# Load FAISS data
@st.cache_data
def load_data():
    """Load FAISS recommendations and movie data"""
    try:
        with open('faiss_recommendations.pkl', 'rb') as f:
            data = pickle.load(f)
        return data
    except FileNotFoundError:
        st.error("❌ FAISS data file not found! Please run the notebook to generate it.")
        st.stop()

# Initialize session state
if 'selected_movie_id' not in st.session_state:
    st.session_state.selected_movie_id = None
if 'view_history' not in st.session_state:
    st.session_state.view_history = []
if 'user_ratings' not in st.session_state:
    st.session_state.user_ratings = load_user_ratings()
if 'show_personalized' not in st.session_state:
    st.session_state.show_personalized = True
if 'show_loading_animation' not in st.session_state:
    st.session_state.show_loading_animation = False

def show_center_loader(message="Loading movie details..."):
    """Show a centered loading animation overlay"""
    loader_placeholder = st.empty()
    loader_placeholder.markdown(
        f"""
        <style>
        .movie-loader-overlay {{
            position: fixed;
            inset: 0;
            background: rgba(0, 0, 0, 0.35);
            z-index: 9999;
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .movie-loader-content {{
            text-align: center;
            color: white;
            font-weight: 600;
            font-size: 18px;
        }}
        .movie-loader-spinner {{
            width: 52px;
            height: 52px;
            border: 5px solid rgba(255, 255, 255, 0.35);
            border-top-color: #ffffff;
            border-radius: 50%;
            animation: movie-spin 1s linear infinite;
            margin: 0 auto 12px auto;
        }}
        @keyframes movie-spin {{
            to {{ transform: rotate(360deg); }}
        }}
        </style>
        <div class="movie-loader-overlay">
            <div class="movie-loader-content">
                <div class="movie-loader-spinner"></div>
                <div>{message}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    return loader_placeholder

def fetch_poster(movie_id):
    """Fetch movie poster from TMDB API"""
    try:
        url = f"{BASE_API_URL}/movie/{movie_id}?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            poster_path = data.get('poster_path')
            if poster_path:
                return f"{BASE_POSTER_URL}{poster_path}"
        return None
    except:
        return None

def parse_list_field(value):
    """Parse string representation of list to actual list"""
    if pd.isna(value) or value == '':
        return []
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                if len(parsed) > 0 and isinstance(parsed[0], dict):
                    return [d.get('name', '') for d in parsed if isinstance(d, dict)]
                return [str(v) for v in parsed]
            return [str(parsed)]
        except:
            # If parsing fails, try splitting by comma or pipe
            if '|' in str(value):
                return [v.strip() for v in str(value).split('|') if v.strip()]
            if ',' in str(value):
                return [v.strip() for v in str(value).split(',') if v.strip()]
            return [str(value)]
    return []

def get_similar_movies(movie_id, df3, D, I, n=20):
    """Get similar movies using FAISS indices"""
    try:
        # Find movie in df3
        movie_mask = df3['id'] == movie_id
        if not movie_mask.any():
            return []
        
        movie_idx = df3[movie_mask].index[0]
        movie_pos_idx = df3.index.get_loc(movie_idx)
        
        # Get similar movies (skip first one as it's the movie itself)
        similar_indices = I[movie_pos_idx][1:n+1]
        similar_scores = D[movie_pos_idx][1:n+1]
        
        # Get movie IDs
        similar_movie_ids = df3.iloc[similar_indices]['id'].values
        
        return list(zip(similar_movie_ids, similar_scores))
    except Exception as e:
        st.error(f"Error getting similar movies: {e}")
        return []

def get_personalized_recommendations(user_ratings, df3, D, I, df_full, n=50):
    """Generate personalized recommendations based on user ratings"""
    if not user_ratings:
        return []
    
    # Get highly rated movies (4 stars and above)
    high_rated_movies = {int(movie_id): rating for movie_id, rating in user_ratings.items() if rating >= 4}
    
    if not high_rated_movies:
        # If no high ratings, use all ratings
        high_rated_movies = {int(movie_id): rating for movie_id, rating in user_ratings.items()}
    
    if not high_rated_movies:
        return []
    
    # Collect similar movies with weighted scores
    movie_scores = {}
    
    for movie_id, user_rating in high_rated_movies.items():
        # Get similar movies for this rated movie
        similar = get_similar_movies(movie_id, df3, D, I, n=30)
        
        # Weight the similarity by user rating
        rating_weight = user_rating / 5.0  # Normalize to 0-1
        
        for sim_movie_id, sim_score in similar:
            # Skip if user already rated this movie
            if str(sim_movie_id) in user_ratings:
                continue
            
            # Weighted score = similarity * rating_weight
            weighted_score = sim_score * rating_weight
            
            if sim_movie_id in movie_scores:
                # Average if movie appears multiple times
                movie_scores[sim_movie_id] = (movie_scores[sim_movie_id] + weighted_score) / 2
            else:
                movie_scores[sim_movie_id] = weighted_score
    
    # Sort by score and return top N
    sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_movies[:n]

def add_rating_widget(movie_id, movie_title):
    """Add a star rating widget for a movie"""
    # Get current rating
    current_rating = st.session_state.user_ratings.get(str(movie_id), 0)
    
    # Create rating widget
    st.markdown("**Rate this movie:**")
    
    # Use columns for star buttons
    cols = st.columns([1, 1, 1, 1, 1, 0.5])
    
    for i in range(5):
        with cols[i]:
            star_label = "⭐" if i < current_rating else "☆"
            if st.button(star_label, key=f"rate_{movie_id}_{i}", use_container_width=True):
                new_rating = i + 1
                st.session_state.user_ratings[str(movie_id)] = new_rating
                save_user_ratings(st.session_state.user_ratings)
                st.rerun()
    
    # Clear rating button
    with cols[5]:
        if current_rating > 0:
            if st.button("✖", key=f"clear_{movie_id}", help="Clear rating"):
                del st.session_state.user_ratings[str(movie_id)]
                save_user_ratings(st.session_state.user_ratings)
                st.rerun()
    
    # Show current rating
    if current_rating > 0:
        st.caption(f"Your rating: {'⭐' * current_rating} ({current_rating}/5)")
    else:
        st.caption("Not rated yet")

def display_movie_details(movie_row, df3, D, I):
    """Display movie details and similar movies"""
    movie_id = movie_row['id']
    
    # Movie Header
    col1, col2 = st.columns([1, 2])
    
    with col1:
        poster_url = fetch_poster(movie_id)
        if poster_url:
            st.image(poster_url, use_container_width=True)
        else:
            st.info("Poster not available")
        
        # Add rating widget below poster
        st.markdown("---")
        add_rating_widget(movie_id, movie_row['title'])
    
    with col2:
        st.title(movie_row['title'])
        
        # Rating and metadata
        col_rating, col_year, col_runtime = st.columns(3)
        with col_rating:
            if pd.notna(movie_row.get('imdb_rating')):
                st.metric("IMDB Rating", f"{movie_row['imdb_rating']:.1f}")
            elif pd.notna(movie_row.get('vote_average')):
                st.metric("TMDB Rating", f"{movie_row['vote_average']:.1f}")
        
        with col_year:
            if pd.notna(movie_row.get('release_date')):
                year = str(movie_row['release_date'])[:4] if len(str(movie_row['release_date'])) >= 4 else "N/A"
                st.metric("Year", year)
        
        with col_runtime:
            if pd.notna(movie_row.get('runtime')):
                st.metric("Runtime", f"{int(movie_row['runtime'])} min")
        
        # Overview
        if pd.notna(movie_row.get('overview')):
            st.subheader("Overview")
            st.write(movie_row['overview'])
        
        # Tagline
        if pd.notna(movie_row.get('tagline')) and movie_row['tagline']:
            st.caption(f"*{movie_row['tagline']}*")
        
        # Genres
        genres = parse_list_field(movie_row.get('genres', []))
        if genres:
            st.subheader("Genres")
            st.write(", ".join(genres[:10]))
        
        # Director
        directors = parse_list_field(movie_row.get('director', []))
        if directors:
            st.subheader("Director")
            st.write(", ".join(directors[:5]))
        
        # Cast
        cast = parse_list_field(movie_row.get('cast', []))
        if cast:
            st.subheader("Cast")
            st.write(", ".join(cast[:10]))
        
        # Writers
        writers = parse_list_field(movie_row.get('writers', []))
        if writers:
            st.subheader("Writers")
            st.write(", ".join(writers[:5]))
        
        # Production Companies
        companies = parse_list_field(movie_row.get('production_companies', []))
        if companies:
            st.subheader("Production Companies")
            st.write(", ".join(companies[:5]))

def display_movie_grid(movies, title="Movies", cols_per_row=5, show_scores=False):
    """Display movies in a grid layout with clickable buttons"""
    if len(movies) == 0:
        st.info(f"No {title.lower()} to display")
        return
    
    st.subheader(title)
    
    # Display in rows
    for i in range(0, len(movies), cols_per_row):
        cols = st.columns(cols_per_row)
        row_movies = movies[i:i+cols_per_row]
        
        for col_idx, (col, movie_info) in enumerate(zip(cols, row_movies)):
            if isinstance(movie_info, tuple):
                movie_id, score = movie_info
                movie_row = df_full[df_full['id'] == movie_id]
                if movie_row.empty:
                    continue
                movie_row = movie_row.iloc[0]
            else:
                movie_row = movie_info
                movie_id = movie_row['id']
            
            with col:
                poster_url = fetch_poster(movie_id)
                
                # Movie title (truncated if too long)
                title_text = movie_row['title']
                
                # Create a clickable button with the movie title
                button_key = f"movie_btn_{movie_id}_{i}_{col_idx}"
                if st.button(title_text, key=button_key, use_container_width=True):
                    st.session_state.selected_movie_id = movie_id
                    st.session_state.show_loading_animation = True
                    if movie_id not in st.session_state.view_history:
                        st.session_state.view_history.append(movie_id)
                    st.rerun()
                
                # Show poster
                if poster_url:
                    st.image(poster_url, use_container_width=True)
                else:
                    st.info("No poster")
                
                # Show user rating if exists (no widget, just display)
                user_rating = st.session_state.user_ratings.get(str(movie_id), 0)
                if user_rating > 0:
                    st.caption(f"Your rating: {'⭐' * user_rating}")
                
                # Show similarity score if available
                if show_scores and isinstance(movie_info, tuple):
                    score = movie_info[1]
                    st.caption(f"Similarity: {score:.3f}")
                
                # Show IMDB rating for popular movies
                if not show_scores and pd.notna(movie_row.get('imdb_rating')):
                    st.caption(f"IMDB: {movie_row['imdb_rating']:.1f}")

# Load data
data = load_data()
df_full = data['df_full']
df3 = data['df3']
D = data['similarity_scores']
I = data['similarity_indices']

# Sidebar
with st.sidebar:
    st.title("🎬 MovieMind")
    st.markdown("---")
    
    # Show rating statistics
    if st.session_state.user_ratings:
        num_ratings = len(st.session_state.user_ratings)
        avg_rating = sum(st.session_state.user_ratings.values()) / num_ratings
        st.metric("Your Ratings", f"{num_ratings} movies")
        st.metric("Average Rating", f"{avg_rating:.1f} ⭐")
        
        # Toggle between personalized and popular
        st.markdown("---")
        view_mode = st.radio(
            "Home Page View:",
            ["Personalized For You", "Popular Movies"],
            index=0 if st.session_state.show_personalized else 1
        )
        st.session_state.show_personalized = (view_mode == "Personalized For You")
        
        if st.button("🔄 Refresh Recommendations"):
            st.rerun()
        
        st.markdown("---")
    
    # Search functionality
    st.subheader("Search Movie")
    search_query = st.text_input("Enter movie title:", key="search")
    
    if search_query:
        search_results = df_full[df_full['title'].str.contains(search_query, case=False, na=False)]
        if not search_results.empty:
            selected = st.selectbox(
                "Select from results:",
                search_results['title'].tolist(),
                key="search_select"
            )
            if st.button("View Movie", key="search_btn"):
                movie_id = search_results[search_results['title'] == selected]['id'].iloc[0]
                st.session_state.selected_movie_id = movie_id
                st.session_state.show_loading_animation = True
                st.session_state.view_history.append(movie_id)
                st.rerun()
    
    st.markdown("---")
    
    # Back to popular movies
    if st.button("🏠 Home"):
        st.session_state.selected_movie_id = None
        st.session_state.show_loading_animation = False
        st.rerun()
    
    # View history
    if st.session_state.view_history:
        st.markdown("---")
        st.subheader("Recently Viewed")
        # Get unique recent movies (last 5, removing duplicates but keeping order)
        seen = set()
        unique_history = []
        for hist_id in reversed(st.session_state.view_history):
            if hist_id not in seen:
                seen.add(hist_id)
                unique_history.append(hist_id)
                if len(unique_history) >= 5:
                    break
        
        for idx, hist_id in enumerate(unique_history, 1):
            hist_movie = df_full[df_full['id'] == hist_id]
            if not hist_movie.empty:
                if st.button(f"{idx}. {hist_movie.iloc[0]['title']}", key=f"hist_{hist_id}_{idx}"):
                    st.session_state.selected_movie_id = hist_id
                    st.session_state.show_loading_animation = True
                    st.rerun()
    
    # Clear all ratings button
    if st.session_state.user_ratings:
        st.markdown("---")
        if st.button("🗑️ Clear All Ratings", type="secondary"):
            st.session_state.user_ratings = {}
            save_user_ratings({})
            st.rerun()

# Main content
if st.session_state.selected_movie_id is None:
    # Check if we should show personalized recommendations
    show_personalized = (
        st.session_state.show_personalized and 
        len(st.session_state.user_ratings) > 0
    )
    
    if show_personalized:
        # Show personalized recommendations
        st.title("Personalized Recommendations")
        st.markdown("*Based on your highly rated movies*")
        st.markdown("---")
        
        # Get personalized recommendations
        personalized = get_personalized_recommendations(
            st.session_state.user_ratings, 
            df3, D, I, df_full, 
            n=50
        )
        
        if personalized:
            # Show which movies influenced these recommendations
            high_rated = {int(mid): rating for mid, rating in st.session_state.user_ratings.items() if rating >= 4}
            if high_rated:
                
                # Show top rated movies that influenced recommendations
                with st.expander("View your highly rated movies"):
                    rated_cols = st.columns(5)
                    for idx, (movie_id, rating) in enumerate(list(high_rated.items())[:5]):
                        movie_row = df_full[df_full['id'] == movie_id]
                        if not movie_row.empty:
                            with rated_cols[idx]:
                                st.caption(f"{movie_row.iloc[0]['title']}")
                                st.caption(f"{'⭐' * rating}")
            
            # Display recommended movies in grid
            for i in range(0, len(personalized), 5):
                cols = st.columns(5)
                row_movies = personalized[i:i+5]
                
                for col_idx, (col, (movie_id, score)) in enumerate(zip(cols, row_movies)):
                    movie_row = df_full[df_full['id'] == movie_id]
                    if movie_row.empty:
                        continue
                    movie_row = movie_row.iloc[0]
                    
                    with col:
                        # Movie title button
                        title_text = movie_row['title']
                        if len(title_text) > 30:
                            title_text = title_text[:27] + "..."
                        
                        button_key = f"pers_{movie_id}_{i}_{col_idx}"
                        if st.button(title_text, key=button_key, use_container_width=True):
                            st.session_state.selected_movie_id = movie_id
                            st.session_state.show_loading_animation = True
                            if movie_id not in st.session_state.view_history:
                                st.session_state.view_history.append(movie_id)
                            st.rerun()
                        
                        # Poster
                        poster_url = fetch_poster(movie_id)
                        if poster_url:
                            st.image(poster_url, use_container_width=True)
                        else:
                            st.info("No poster")
                        
                        # Show user rating if exists (no widget, just display)
                        user_rating = st.session_state.user_ratings.get(str(movie_id), 0)
                        if user_rating > 0:
                            st.caption(f"Your rating: {'⭐' * user_rating}")
                        
                        # Recommendation score
                        st.caption(f"Match: {score:.3f}")
                        
                        # IMDB Rating
                        if pd.notna(movie_row.get('imdb_rating')):
                            st.caption(f"IMDB: {movie_row['imdb_rating']:.1f}")
        else:
            st.warning("Not enough ratings to generate personalized recommendations. Rate some movies with 4+ stars!")
            show_personalized = False
    
    if not show_personalized:
        # Show popular movies by IMDB rating
        st.title("🎬 Most Popular Movies")
        st.markdown("*Start rating movies to get personalized recommendations!*")
        st.markdown("---")
        
        # Filter movies with valid IMDB ratings
        popular_movies = df_full[df_full['imdb_rating'].notna()].copy()
        popular_movies = popular_movies.sort_values('imdb_rating', ascending=False)
        
        # Also consider vote_count for popularity
        popular_movies['popularity_score'] = (
            popular_movies['imdb_rating'] * 0.7 + 
            (popular_movies['vote_count'] / popular_movies['vote_count'].max() * 10) * 0.3
        )
        popular_movies = popular_movies.sort_values('popularity_score', ascending=False)
        
        # Display top 50 popular movies
        top_movies = popular_movies.head(50)
        
        # Display in grid
        for i in range(0, len(top_movies), 5):
            cols = st.columns(5)
            row_movies = top_movies.iloc[i:i+5]
            
            for col_idx, (col, (idx, movie)) in enumerate(zip(cols, row_movies.iterrows())):
                with col:
                    # Movie title button
                    title_text = movie['title']
                    if len(title_text) > 30:
                        title_text = title_text[:27] + "..."
                    
                    button_key = f"popular_{movie['id']}_{i}_{col_idx}"
                    if st.button(title_text, key=button_key, use_container_width=True):
                        st.session_state.selected_movie_id = movie['id']
                        st.session_state.show_loading_animation = True
                        if movie['id'] not in st.session_state.view_history:
                            st.session_state.view_history.append(movie['id'])
                        st.rerun()
                    
                    # Poster
                    poster_url = fetch_poster(movie['id'])
                    if poster_url:
                        st.image(poster_url, use_container_width=True)
                    else:
                        st.info("No poster")
                    
                    # Show user rating if exists (no widget, just display)
                    user_rating = st.session_state.user_ratings.get(str(movie['id']), 0)
                    if user_rating > 0:
                        st.caption(f"Your rating: {'⭐' * user_rating}")
                    
                    # IMDB Rating
                    if pd.notna(movie['imdb_rating']):
                        st.caption(f"IMDB: {movie['imdb_rating']:.1f}")
                    elif pd.notna(movie.get('vote_average')):
                        st.caption(f"TMDB: {movie['vote_average']:.1f}")

else:
    # Back button
    if st.button("← Back"):
        st.session_state.selected_movie_id = None
        st.session_state.show_loading_animation = False
        st.rerun()

    # Show selected movie details
    if st.session_state.show_loading_animation:
        loader_placeholder = show_center_loader("Loading movie details...")

        selected_movie = df_full[df_full['id'] == st.session_state.selected_movie_id]
        
        if selected_movie.empty:
            loader_placeholder.empty()
            st.error("Movie not found!")
            st.session_state.selected_movie_id = None
            st.session_state.show_loading_animation = False
            st.rerun()
        
        selected_movie = selected_movie.iloc[0]
        
        # Display movie details
        display_movie_details(selected_movie, df3, D, I)
        
        st.markdown("---")
        
        # Get and display similar movies
        similar_movies = get_similar_movies(selected_movie['id'], df3, D, I, n=20)
        
        if similar_movies:
            # Convert to list of movie rows for display
            similar_movie_list = []
            for movie_id, score in similar_movies:
                movie_row = df_full[df_full['id'] == movie_id]
                if not movie_row.empty:
                    similar_movie_list.append((movie_id, score))
            
            # Display similar movies in grid
            st.markdown("## Similar Movies")
            st.markdown("Click on any movie below to view its details and find more similar movies!")
            
            for i in range(0, len(similar_movie_list), 5):
                cols = st.columns(5)
                row_movies = similar_movie_list[i:i+5]
                
                for col_idx, (col, (movie_id, score)) in enumerate(zip(cols, row_movies)):
                    movie_row = df_full[df_full['id'] == movie_id].iloc[0]
                    
                    with col:
                        # Movie title button
                        title_text = movie_row['title']
                        if len(title_text) > 30:
                            title_text = title_text[:27] + "..."
                        
                        button_key = f"similar_{movie_id}_{i}_{col_idx}"
                        if st.button(title_text, key=button_key, use_container_width=True):
                            st.session_state.selected_movie_id = movie_id
                            st.session_state.show_loading_animation = True
                            if movie_id not in st.session_state.view_history:
                                st.session_state.view_history.append(movie_id)
                            st.rerun()
                        
                        # Poster
                        poster_url = fetch_poster(movie_id)
                        if poster_url:
                            st.image(poster_url, use_container_width=True)
                        else:
                            st.info("No poster")
                        
                        # Show user rating if exists (no widget, just display)
                        user_rating = st.session_state.user_ratings.get(str(movie_id), 0)
                        if user_rating > 0:
                            st.caption(f"Your rating: {'⭐' * user_rating}")
                        
                        # Similarity score
                        st.caption(f"Similarity: {score:.3f}")

        loader_placeholder.empty()
        st.session_state.show_loading_animation = False
    else:
        selected_movie = df_full[df_full['id'] == st.session_state.selected_movie_id]
        
        if selected_movie.empty:
            st.error("Movie not found!")
            st.session_state.selected_movie_id = None
            st.rerun()
        
        selected_movie = selected_movie.iloc[0]
        
        # Display movie details
        display_movie_details(selected_movie, df3, D, I)
        
        st.markdown("---")
        
        # Get and display similar movies
        similar_movies = get_similar_movies(selected_movie['id'], df3, D, I, n=20)
        
        if similar_movies:
            # Convert to list of movie rows for display
            similar_movie_list = []
            for movie_id, score in similar_movies:
                movie_row = df_full[df_full['id'] == movie_id]
                if not movie_row.empty:
                    similar_movie_list.append((movie_id, score))
            
            # Display similar movies in grid
            st.markdown("## Similar Movies")
            st.markdown("Click on any movie below to view its details and find more similar movies!")
            
            for i in range(0, len(similar_movie_list), 5):
                cols = st.columns(5)
                row_movies = similar_movie_list[i:i+5]
                
                for col_idx, (col, (movie_id, score)) in enumerate(zip(cols, row_movies)):
                    movie_row = df_full[df_full['id'] == movie_id].iloc[0]
                    
                    with col:
                        # Movie title button
                        title_text = movie_row['title']
                        if len(title_text) > 30:
                            title_text = title_text[:27] + "..."
                        
                        button_key = f"similar_{movie_id}_{i}_{col_idx}"
                        if st.button(title_text, key=button_key, use_container_width=True):
                            st.session_state.selected_movie_id = movie_id
                            st.session_state.show_loading_animation = True
                            if movie_id not in st.session_state.view_history:
                                st.session_state.view_history.append(movie_id)
                            st.rerun()
                        
                        # Poster
                        poster_url = fetch_poster(movie_id)
                        if poster_url:
                            st.image(poster_url, use_container_width=True)
                        else:
                            st.info("No poster")
                        
                        # Show user rating if exists (no widget, just display)
                        user_rating = st.session_state.user_ratings.get(str(movie_id), 0)
                        if user_rating > 0:
                            st.caption(f"Your rating: {'⭐' * user_rating}")
                        
                        # Similarity score
                        st.caption(f"Similarity: {score:.3f}")

