"""
Data preprocessing and loading module for MovieLens 100k dataset.
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path


def load_raw_data(data_dir: str = "data/ml-100k"):
    """Load raw MovieLens 100k data files."""
    
    # Load ratings data
    ratings_path = os.path.join(data_dir, "u.data")
    ratings = pd.read_csv(
        ratings_path,
        sep='\t',
        names=['user_id', 'movie_id', 'rating', 'timestamp'],
        encoding='latin-1'
    )
    
    # Load movie metadata
    movies_path = os.path.join(data_dir, "u.item")
    movies = pd.read_csv(
        movies_path,
        sep='|',
        names=[
            'movie_id', 'title', 'release_date', 'video_release_date',
            'imdb_url', 'unknown', 'action', 'adventure', 'animation',
            'children', 'comedy', 'crime', 'documentary', 'drama',
            'fantasy', 'film_noir', 'horror', 'musical', 'mystery',
            'romance', 'sci_fi', 'thriller', 'war', 'western'
        ],
        encoding='latin-1'
    )
    
    # Load user data
    user_path = os.path.join(data_dir, "u.user")
    users = pd.read_csv(
        user_path,
        sep='|',
        names=['user_id', 'age', 'gender', 'occupation', 'zip_code'],
        encoding='latin-1'
    )
    
    return ratings, movies, users


def create_genre_string(movie_row):
    """Create pipe-separated genre string from binary columns."""
    genre_cols = [
        'unknown', 'action', 'adventure', 'animation', 'children',
        'comedy', 'crime', 'documentary', 'drama', 'fantasy',
        'film_noir', 'horror', 'musical', 'mystery', 'romance',
        'sci_fi', 'thriller', 'war', 'western'
    ]
    
    genres = [col.replace('_', ' ').title() for col in genre_cols if movie_row[col] == 1]
    return '|'.join(genres) if genres else 'Unknown'


def preprocess_data(data_dir: str = "data/ml-100k", output_dir: str = "data"):
    """
    Preprocess MovieLens 100k data and save cleaned dataset.
    
    Args:
        data_dir: Path to raw MovieLens data
        output_dir: Path to save processed data
    """
    
    print("Loading raw data...")
    ratings, movies, users = load_raw_data(data_dir)
    
    print("Processing movies and creating genres...")
    movies['genres'] = movies.apply(create_genre_string, axis=1)
    
    # Keep only required columns
    movies_clean = movies[['movie_id', 'title', 'genres']].copy()
    
    print("Merging data...")
    # Merge ratings with movies
    merged = ratings.merge(movies_clean, on='movie_id', how='left')
    
    # Select and reorder columns
    processed = merged[['user_id', 'movie_id', 'rating', 'title', 'genres']].copy()
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save processed data
    output_path = os.path.join(output_dir, "processed_movies.csv")
    processed.to_csv(output_path, index=False)
    
    print(f"Processed data saved to {output_path}")
    print(f"Shape: {processed.shape}")
    print(f"Columns: {list(processed.columns)}")
    
    return processed


if __name__ == "__main__":
    preprocess_data()
