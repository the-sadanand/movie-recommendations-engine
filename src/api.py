"""
FastAPI application for serving movie recommendations.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import pickle
import os
from typing import List, Optional

app = FastAPI(title="Movie Recommendation Engine", version="1.0.0")

# Global variables to store model and data
svd_model = None
movies_df = None
processed_data = None


class Recommendation(BaseModel):
    """Single recommendation response."""
    movie_id: int
    title: str
    estimated_rating: float


class RecommendationResponse(BaseModel):
    """Recommendation API response."""
    user_id: int
    recommendations: List[Recommendation]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str


def load_model_and_data():
    """Load trained model and data into memory."""
    global svd_model, movies_df, processed_data
    
    print("Loading model and data...")
    
    # Load processed data
    processed_path = "data/processed_movies.csv"
    if os.path.exists(processed_path):
        processed_data = pd.read_csv(processed_path)
        print(f"Loaded processed data: {processed_path}")
    
    # Load movies
    movies_path = "data/ml-100k/u.item"
    if os.path.exists(movies_path):
        movies_df = pd.read_csv(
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
        print(f"Loaded movies data: {movies_path}")
    
    # Load trained SVD model
    model_path = "output/svd_model.pkl"
    if os.path.exists(model_path):
        try:
            with open(model_path, 'rb') as f:
                svd_model = pickle.load(f)
            print(f"Loaded SVD model: {model_path}")
        except Exception as e:
            print(f"Warning: Could not load SVD model: {e}")


@app.on_event("startup")
async def startup_event():
    """Load model and data on startup."""
    load_model_and_data()


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        {"status": "ok"}
    """
    return {"status": "ok"}


def get_cold_start_recommendations(n=10):
    """Get most popular movies for cold-start recommendations."""
    if processed_data is None:
        return []
    
    # Calculate average rating per movie
    avg_ratings = processed_data.groupby('movie_id')['rating'].mean().sort_values(ascending=False)
    
    top_movies = avg_ratings.head(n).index.tolist()
    recommendations = []
    
    for movie_id in top_movies:
        movie_info = movies_df[movies_df['movie_id'] == movie_id]
        if not movie_info.empty:
            recommendations.append({
                'movie_id': int(movie_id),
                'title': movie_info.iloc[0]['title'],
                'estimated_rating': float(avg_ratings[movie_id])
            })
    
    return recommendations


@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
async def get_recommendations(user_id: int):
    """
    Get movie recommendations for a user.
    
    Args:
        user_id: The ID of the user
    
    Returns:
        List of top 10 movie recommendations
    """
    
    if processed_data is None or movies_df is None:
        raise HTTPException(status_code=503, detail="Model or data not loaded")
    
    # Check if user exists in training data
    user_exists = user_id in processed_data['user_id'].values
    
    if not user_exists:
        # Return cold-start recommendations
        recommendations = get_cold_start_recommendations(n=10)
    else:
        # Use SVD model for recommendations
        if svd_model is None:
            # Fallback to cold-start
            recommendations = get_cold_start_recommendations(n=10)
        else:
            try:
                # Get all movies
                all_movies = movies_df['movie_id'].unique()
                
                # Get user's rated movies
                user_ratings = processed_data[processed_data['user_id'] == user_id]
                user_rated_movies = set(user_ratings['movie_id'].values)
                
                # Generate predictions for all unrated movies
                predictions = []
                for movie_id in all_movies:
                    if movie_id not in user_rated_movies:
                        try:
                            pred = svd_model.model.predict(user_id, movie_id)
                            predictions.append((movie_id, pred.est))
                        except:
                            pass
                
                # Sort and get top 10
                predictions.sort(key=lambda x: x[1], reverse=True)
                top_movies = predictions[:10]
                
                # Create recommendation list
                recommendations = []
                for movie_id, est_rating in top_movies:
                    movie_info = movies_df[movies_df['movie_id'] == movie_id]
                    if not movie_info.empty:
                        recommendations.append({
                            'movie_id': int(movie_id),
                            'title': movie_info.iloc[0]['title'],
                            'estimated_rating': float(est_rating)
                        })
                
                if len(recommendations) < 10:
                    # Fill with cold-start recommendations if needed
                    cold_start = get_cold_start_recommendations(n=10)
                    existing_ids = set(r['movie_id'] for r in recommendations)
                    for rec in cold_start:
                        if len(recommendations) >= 10:
                            break
                        if rec['movie_id'] not in existing_ids:
                            recommendations.append(rec)
                
            except Exception as e:
                # Fallback to cold-start
                print(f"Error generating recommendations: {e}")
                recommendations = get_cold_start_recommendations(n=10)
    
    # Ensure we have exactly 10 recommendations
    recommendations = recommendations[:10]
    
    return {
        "user_id": user_id,
        "recommendations": recommendations
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
