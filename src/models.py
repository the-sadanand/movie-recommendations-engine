"""
Recommendation models implementation using various algorithms.
"""
import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import SVD, Dataset, Reader
import warnings
warnings.filterwarnings('ignore')


class UserBasedCF:
    """User-Based Collaborative Filtering using k-NN."""
    
    def __init__(self, k=5):
        self.k = k
        self.model = None
        self.user_item_matrix = None
        self.user_ids = None
        self.movie_ids = None
        
    def fit(self, data: pd.DataFrame):
        """
        Fit the model on rating data.
        
        Args:
            data: DataFrame with columns [user_id, movie_id, rating]
        """
        # Create user-item matrix
        self.user_item_matrix = data.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating',
            fill_value=0
        )
        
        self.user_ids = self.user_item_matrix.index.values
        self.movie_ids = self.user_item_matrix.columns.values
        
        # Fit k-NN model
        self.model = NearestNeighbors(n_neighbors=self.k, metric='cosine')
        self.model.fit(self.user_item_matrix)
        
    def recommend(self, user_id: int, movies_df: pd.DataFrame, n=10) -> pd.DataFrame:
        """Generate top-N recommendations for a user."""
        if user_id not in self.user_ids:
            return pd.DataFrame()
        
        user_idx = np.where(self.user_ids == user_id)[0][0]
        
        # Find similar users
        distances, indices = self.model.kneighbors(
            self.user_item_matrix.iloc[user_idx:user_idx+1],
            n_neighbors=self.k+1
        )
        
        # Get movies rated by similar users
        similar_user_ids = [self.user_ids[i] for i in indices[0] if self.user_ids[i] != user_id]
        
        # Get user's rated movies
        user_rated = set(
            self.user_item_matrix.columns[
                self.user_item_matrix.iloc[user_idx] > 0
            ].values
        )
        
        # Aggregate recommendations from similar users
        recommendations = {}
        for sim_user_id in similar_user_ids:
            sim_user_idx = np.where(self.user_ids == sim_user_id)[0][0]
            rated_movies = self.user_item_matrix.columns[
                self.user_item_matrix.iloc[sim_user_idx] > 0
            ].values
            
            for movie_id in rated_movies:
                if movie_id not in user_rated:
                    rating = self.user_item_matrix.iloc[sim_user_idx][movie_id]
                    if movie_id not in recommendations:
                        recommendations[movie_id] = []
                    recommendations[movie_id].append(rating)
        
        # Average ratings and sort
        avg_ratings = {
            movie_id: np.mean(ratings)
            for movie_id, ratings in recommendations.items()
        }
        
        top_movies = sorted(avg_ratings.items(), key=lambda x: x[1], reverse=True)[:n]
        
        # Create result dataframe
        result_data = []
        for movie_id, est_rating in top_movies:
            movie_info = movies_df[movies_df['movie_id'] == movie_id]
            if not movie_info.empty:
                result_data.append({
                    'movie_id': int(movie_id),
                    'title': movie_info.iloc[0]['title'],
                    'estimated_rating': float(est_rating)
                })
        
        return pd.DataFrame(result_data).head(n)


class ItemBasedCF:
    """Item-Based Collaborative Filtering using k-NN."""
    
    def __init__(self, k=5):
        self.k = k
        self.model = None
        self.user_item_matrix = None
        self.user_ids = None
        self.movie_ids = None
        
    def fit(self, data: pd.DataFrame):
        """Fit the model on rating data."""
        self.user_item_matrix = data.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating',
            fill_value=0
        )
        
        self.user_ids = self.user_item_matrix.index.values
        self.movie_ids = self.user_item_matrix.columns.values
        
        # Fit k-NN on transposed matrix (movies as rows)
        self.model = NearestNeighbors(n_neighbors=self.k, metric='cosine')
        self.model.fit(self.user_item_matrix.T)
        
    def recommend(self, user_id: int, movies_df: pd.DataFrame, n=10) -> pd.DataFrame:
        """Generate top-N recommendations for a user."""
        if user_id not in self.user_ids:
            return pd.DataFrame()
        
        user_idx = np.where(self.user_ids == user_id)[0][0]
        user_ratings = self.user_item_matrix.iloc[user_idx]
        
        # Get user's rated movies
        rated_mask = user_ratings > 0
        rated_movie_ids = self.user_item_matrix.columns[rated_mask].values
        
        # Find similar items for each rated movie
        recommendations = {}
        for movie_id in rated_movie_ids:
            movie_idx = np.where(self.movie_ids == movie_id)[0][0]
            distances, indices = self.model.kneighbors(
                self.user_item_matrix.T.iloc[movie_idx:movie_idx+1],
                n_neighbors=self.k+1
            )
            
            for dist, idx in zip(distances[0], indices[0]):
                if idx < len(self.movie_ids):
                    similar_movie_id = self.movie_ids[idx]
                    if similar_movie_id not in rated_movie_ids:
                        similarity = 1 - dist
                        if similar_movie_id not in recommendations:
                            recommendations[similar_movie_id] = []
                        recommendations[similar_movie_id].append(similarity)
        
        # Average similarities and sort
        avg_sims = {
            movie_id: np.mean(sims)
            for movie_id, sims in recommendations.items()
        }
        
        top_movies = sorted(avg_sims.items(), key=lambda x: x[1], reverse=True)[:n]
        
        # Create result dataframe
        result_data = []
        for movie_id, est_rating in top_movies:
            movie_info = movies_df[movies_df['movie_id'] == movie_id]
            if not movie_info.empty:
                result_data.append({
                    'movie_id': int(movie_id),
                    'title': movie_info.iloc[0]['title'],
                    'estimated_rating': float(est_rating)
                })
        
        return pd.DataFrame(result_data).head(n)


class SVDModel:
    """Matrix Factorization using SVD (Surprise library)."""
    
    def __init__(self, n_factors=100, n_epochs=20, lr_all=0.005):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.model = SVD(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            random_state=42
        )
        self.trainset = None
        self.reader = Reader(rating_scale=(1, 5))
        
    def fit(self, data: pd.DataFrame):
        """Fit SVD model."""
        dataset = Dataset.load_from_df(
            data[['user_id', 'movie_id', 'rating']],
            self.reader
        )
        self.trainset = dataset.build_full_trainset()
        self.model.fit(self.trainset)
        
    def recommend(self, user_id: int, movies_df: pd.DataFrame, n=10) -> pd.DataFrame:
        """Generate top-N recommendations."""
        # Get all movies
        all_movies = movies_df['movie_id'].unique()
        
        # Get user's rated movies
        user_ratings = self.trainset.ur.get(self.trainset.to_inner_uid(user_id), [])
        user_rated_movies = set(self.trainset.to_raw_iid(item_id) for item_id, _ in user_ratings)
        
        # Generate predictions for all unrated movies
        predictions = []
        for movie_id in all_movies:
            if movie_id not in user_rated_movies:
                pred = self.model.predict(user_id, movie_id)
                predictions.append((movie_id, pred.est))
        
        # Sort and get top N
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_movies = predictions[:n]
        
        # Create result dataframe
        result_data = []
        for movie_id, est_rating in top_movies:
            movie_info = movies_df[movies_df['movie_id'] == movie_id]
            if not movie_info.empty:
                result_data.append({
                    'movie_id': int(movie_id),
                    'title': movie_info.iloc[0]['title'],
                    'estimated_rating': float(est_rating)
                })
        
        return pd.DataFrame(result_data).head(n)


class ContentBasedFiltering:
    """Content-based filtering using TF-IDF on genres."""
    
    def __init__(self):
        self.tfidf = TfidfVectorizer(analyzer='char', ngram_range=(1, 2))
        self.genre_matrix = None
        self.movies_df = None
        
    def fit(self, movies_df: pd.DataFrame):
        """Fit the model on movie genres."""
        self.movies_df = movies_df.copy().reset_index(drop=True)
        # TF-IDF vectorization on genres
        self.genre_matrix = self.tfidf.fit_transform(self.movies_df['genres'].fillna(''))
        
    def recommend(self, user_id: int, data: pd.DataFrame, movies_df: pd.DataFrame, n=10) -> pd.DataFrame:
        """Generate recommendations based on user's history."""
        # Get user's rated movies
        user_data = data[data['user_id'] == user_id]
        
        if user_data.empty:
            return pd.DataFrame()
        
        # Get user's liked movies (high ratings)
        liked_movies = user_data[user_data['rating'] >= 4]['movie_id'].unique()
        
        if len(liked_movies) == 0:
            return pd.DataFrame()
        
        # Calculate mean similarity with liked movies
        recommendations = {}
        
        for liked_movie_id in liked_movies:
            liked_idx_list = self.movies_df[self.movies_df['movie_id'] == liked_movie_id].index.tolist()
            if not liked_idx_list:
                continue
            liked_idx = liked_idx_list[0]
            # Calculate similarity with all other movies
            similarities = cosine_similarity(
                self.genre_matrix[liked_idx:liked_idx+1],
                self.genre_matrix
            )[0]
            # Add similar movies to recommendations (exclude already rated)
            for idx, row in self.movies_df.iterrows():
                movie_id = row['movie_id']
                if movie_id not in user_data['movie_id'].values and movie_id != liked_movie_id:
                    sim_score = similarities[idx]
                    if movie_id not in recommendations:
                        recommendations[movie_id] = []
                    recommendations[movie_id].append(sim_score)
        
        # Average similarities
        avg_sims = {
            movie_id: np.mean(sims)
            for movie_id, sims in recommendations.items()
        }
        
        top_movies = sorted(avg_sims.items(), key=lambda x: x[1], reverse=True)[:n]
        
        # Create result dataframe
        result_data = []
        for movie_id, sim_score in top_movies:
            movie_info = movies_df[movies_df['movie_id'] == movie_id]
            if not movie_info.empty:
                result_data.append({
                    'movie_id': int(movie_id),
                    'title': movie_info.iloc[0]['title'],
                    'similarity_score': float(sim_score)
                })
        
        return pd.DataFrame(result_data).head(n)
