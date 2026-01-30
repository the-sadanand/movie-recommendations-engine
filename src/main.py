"""
Main orchestration script for training models and generating recommendations.
"""
import os
import sys
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Import local modules
from src.data_loader import preprocess_data
from src.models import UserBasedCF, ItemBasedCF, SVDModel, ContentBasedFiltering
from src.evaluate import evaluate_model, save_evaluation_metrics


def create_output_directory():
    """Create output directory if it doesn't exist."""
    os.makedirs('output', exist_ok=True)
    print("Output directory ready: output/")


def main():
    """Main orchestration pipeline."""
    
    print("=" * 60)
    print("Movie Recommendation Engine - Training Pipeline")
    print("=" * 60)
    
    # Step 1: Data Preprocessing
    print("\n[STEP 1] Data Preprocessing")
    print("-" * 60)
    
    create_output_directory()
    
    # Check if processed data already exists
    processed_path = "data/processed_movies.csv"
    if not os.path.exists(processed_path):
        print("Processing raw MovieLens data...")
        processed_data = preprocess_data()
    else:
        print(f"Loading existing processed data: {processed_path}")
        processed_data = pd.read_csv(processed_path)
    
    print(f"Data shape: {processed_data.shape}")
    print(f"Unique users: {processed_data['user_id'].nunique()}")
    print(f"Unique movies: {processed_data['movie_id'].nunique()}")
    print(f"Unique ratings: {processed_data['rating'].nunique()}")
    
    # Load movies metadata
    movies_df = pd.read_csv(
        "data/ml-100k/u.item",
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
    
    print(f"Movies metadata loaded: {movies_df.shape}")
    
    # Step 2: Train-Test Split
    print("\n[STEP 2] Train-Test Split")
    print("-" * 60)
    
    train_data, test_data = train_test_split(
        processed_data,
        test_size=0.2,
        random_state=42
    )
    
    print(f"Training set size: {train_data.shape[0]}")
    print(f"Test set size: {test_data.shape[0]}")
    
    # Step 3: Train Models
    print("\n[STEP 3] Training Recommendation Models")
    print("-" * 60)
    
    # User-Based CF
    print("\n3.1 Training User-Based Collaborative Filtering...")
    user_based_cf = UserBasedCF(k=5)
    user_based_cf.fit(train_data)
    print("✓ User-Based CF trained")
    
    # Item-Based CF
    print("\n3.2 Training Item-Based Collaborative Filtering...")
    item_based_cf = ItemBasedCF(k=5)
    item_based_cf.fit(train_data)
    print("✓ Item-Based CF trained")
    
    # SVD Model
    print("\n3.3 Training SVD (Matrix Factorization)...")
    svd_model = SVDModel(n_factors=100, n_epochs=20)
    svd_model.fit(train_data)
    print("✓ SVD model trained")
    
    # Content-Based Filtering
    print("\n3.4 Training Content-Based Filtering...")
    content_based = ContentBasedFiltering()
    # Use processed_data for genres, reset index for alignment
    cb_movies = processed_data[['movie_id', 'title', 'genres']].drop_duplicates().reset_index(drop=True)
    content_based.fit(cb_movies)
    print("✓ Content-Based Filtering trained")
    
    # Step 4: Generate Recommendations for User ID 1
    print("\n[STEP 4] Generating Recommendations for User ID 1")
    print("-" * 60)
    
    user_id = 1
    
    # User-Based CF Recommendations
    print(f"\n4.1 User-Based CF recommendations for user {user_id}...")
    user_based_recs = user_based_cf.recommend(user_id, movies_df, n=10)
    user_based_path = "output/user_based_recommendations.csv"
    user_based_recs.to_csv(user_based_path, index=False)
    print(f"✓ Saved to {user_based_path} ({len(user_based_recs)} recommendations)")
    
    # SVD Recommendations
    print(f"\n4.2 SVD recommendations for user {user_id}...")
    svd_recs = svd_model.recommend(user_id, movies_df, n=10)
    svd_path = "output/svd_recommendations.csv"
    svd_recs.to_csv(svd_path, index=False)
    print(f"✓ Saved to {svd_path} ({len(svd_recs)} recommendations)")
    
    # Content-Based Recommendations
    print(f"\n4.3 Content-Based recommendations for user {user_id}...")
    cb_movies = processed_data[['movie_id', 'title', 'genres']].drop_duplicates().reset_index(drop=True)
    content_recs = content_based.recommend(user_id, train_data, cb_movies, n=10)
    content_path = "output/content_based_recommendations.csv"
    content_recs.to_csv(content_path, index=False)
    print(f"✓ Saved to {content_path} ({len(content_recs)} recommendations)")
    
    # Step 5: Cold-Start Recommendations
    print("\n[STEP 5] Generating Cold-Start Recommendations")
    print("-" * 60)
    
    print("Calculating most popular movies...")
    avg_ratings = processed_data.groupby('movie_id')['rating'].mean().sort_values(ascending=False)
    top_movie_ids = avg_ratings.head(10).index.tolist()
    
    cold_start_recs = []
    for movie_id in top_movie_ids:
        movie_info = movies_df[movies_df['movie_id'] == movie_id]
        if not movie_info.empty:
            cold_start_recs.append({
                'movie_id': int(movie_id),
                'title': movie_info.iloc[0]['title'],
                'average_rating': float(avg_ratings[movie_id])
            })
    
    cold_start_df = pd.DataFrame(cold_start_recs)
    cold_start_path = "output/cold_start_recommendations.csv"
    cold_start_df.to_csv(cold_start_path, index=False)
    print(f"✓ Saved to {cold_start_path} ({len(cold_start_df)} recommendations)")
    
    # Step 6: Model Evaluation
    print("\n[STEP 6] Evaluating Models")
    print("-" * 60)
    
    print("\n6.1 Evaluating User-Based CF...")
    user_based_metrics = evaluate_model(
        user_based_cf,
        train_data,
        test_data,
        movies_df,
        "User-Based CF"
    )
    print(f"  RMSE: {user_based_metrics['rmse']:.4f}")
    print(f"  Precision@10: {user_based_metrics['precision_at_10']:.4f}")
    print(f"  NDCG@10: {user_based_metrics['ndcg_at_10']:.4f}")
    
    print("\n6.2 Evaluating SVD...")
    svd_metrics = evaluate_model(
        svd_model,
        train_data,
        test_data,
        movies_df,
        "SVD"
    )
    print(f"  RMSE: {svd_metrics['rmse']:.4f}")
    print(f"  Precision@10: {svd_metrics['precision_at_10']:.4f}")
    print(f"  NDCG@10: {svd_metrics['ndcg_at_10']:.4f}")
    
    # Save evaluation metrics
    metrics = {
        'user_based_cf': user_based_metrics,
        'svd': svd_metrics
    }
    
    metrics_path = "output/evaluation_metrics.json"
    save_evaluation_metrics(metrics, metrics_path)
    print(f"\n✓ Evaluation metrics saved to {metrics_path}")
    
    # Step 7: Save Models for API
    print("\n[STEP 7] Saving Trained Models")
    print("-" * 60)
    
    svd_model_path = "output/svd_model.pkl"
    with open(svd_model_path, 'wb') as f:
        pickle.dump(svd_model, f)
    print(f"✓ SVD model saved to {svd_model_path}")
    
    # Step 8: Summary
    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 60)
    print("\nGenerated Files:")
    print(f"  • {user_based_path}")
    print(f"  • {svd_path}")
    print(f"  • {content_path}")
    print(f"  • {cold_start_path}")
    print(f"  • {metrics_path}")
    print(f"  • {svd_model_path}")
    print("\nReady to start API server...")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error during pipeline execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
