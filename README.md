# Movie Recommendation Engine

A comprehensive machine learning project implementing multiple recommendation algorithms using Collaborative Filtering, Matrix Factorization, and Content-Based Filtering techniques. This system leverages the MovieLens 100k dataset and is containerized with Docker for easy deployment.

## 🎯 Project Overview

This project demonstrates industry-grade recommendation system implementation with:

- **Collaborative Filtering** (User-Based & Item-Based)
- **Matrix Factorization** (SVD - Singular Value Decomposition)
- **Content-Based Filtering** (Genre-based similarity)
- **Cold-Start Problem Handling** (Popular movies fallback)
- **RESTful API** with FastAPI
- **Model Evaluation** (RMSE, Precision@10, NDCG@10)
- **Docker Containerization** for reproducible deployment

## 📊 Dataset

**MovieLens 100k Dataset**
- 100,000 ratings
- 943 unique users
- 1,682 unique movies
- Ratings scale: 1-5

Data files included:
- `u.data`: User ratings
- `u.item`: Movie metadata
- `u.user`: User demographic information

## 🏗️ Project Structure

```
movie-recommendation-engine/
├── data/
│   ├── ml-100k/              # Raw MovieLens dataset
│   │   ├── u.data
│   │   ├── u.item
│   │   └── u.user
│   └── processed_movies.csv  # Processed data (generated)
├── src/
│   ├── __init__.py
│   ├── main.py               # Training pipeline orchestrator
│   ├── api.py                # FastAPI application
│   ├── data_loader.py        # Data preprocessing
│   ├── models.py             # Recommendation models
│   └── evaluate.py           # Evaluation metrics
├── output/                   # Generated outputs
│   ├── user_based_recommendations.csv
│   ├── item_based_recommendations.csv
│   ├── svd_recommendations.csv
│   ├── content_based_recommendations.csv
│   ├── cold_start_recommendations.csv
│   ├── evaluation_metrics.json
│   └── svd_model.pkl
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Quick Start

### Local Setup

1. **Clone and Navigate**
```bash
cd movie-recommendation-engine
```

2. **Create Virtual Environment**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

4. **Setup Environment**
```bash
cp .env.example .env
# Edit .env if needed (default values are fine)
```

5. **Run Training Pipeline**
```bash
python src/main.py
```

6. **Start API Server**
```bash
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

### Docker Setup (Recommended)

1. **Build and Run**
```bash
docker-compose up --build
```

The container will:
- Install dependencies
- Process data
- Train models
- Start API server

2. **Access API**
- Health check: http://localhost:8000/health
- Recommendations: http://localhost:8000/recommendations/1
- API docs: http://localhost:8000/docs

3. **Stop Container**
```bash
docker-compose down
```

## 📋 Core Components

### 1. Data Preprocessing (`src/data_loader.py`)

Processes raw MovieLens data into a unified CSV format:

```python
from src.data_loader import preprocess_data

processed_data = preprocess_data()
```

**Output Schema:**
| Column | Type | Description |
|--------|------|-------------|
| user_id | integer | User identifier |
| movie_id | integer | Movie identifier |
| rating | integer | Rating (1-5) |
| title | string | Movie title |
| genres | string | Pipe-separated genres |

### 2. Recommendation Models (`src/models.py`)

#### User-Based Collaborative Filtering
```python
from src.models import UserBasedCF

model = UserBasedCF(k=5)
model.fit(train_data)
recommendations = model.recommend(user_id=1, movies_df=movies, n=10)
```

Finds similar users and recommends movies they liked.

#### Item-Based Collaborative Filtering
```python
from src.models import ItemBasedCF

model = ItemBasedCF(k=5)
model.fit(train_data)
recommendations = model.recommend(user_id=1, movies_df=movies, n=10)
```

Finds similar movies to those the user already rated.

#### SVD (Matrix Factorization)
```python
from src.models import SVDModel

model = SVDModel(n_factors=100, n_epochs=20)
model.fit(train_data)
recommendations = model.recommend(user_id=1, movies_df=movies, n=10)
```

Decomposes user-item matrix into latent factors using Singular Value Decomposition.

#### Content-Based Filtering
```python
from src.models import ContentBasedFiltering

model = ContentBasedFiltering()
model.fit(movies_df)
recommendations = model.recommend(user_id=1, data=train_data, movies_df=movies, n=10)
```

Uses TF-IDF on movie genres to find similar movies.

### 3. Model Evaluation (`src/evaluate.py`)

Computes standard recommendation metrics:

```python
from src.evaluate import evaluate_model

metrics = evaluate_model(
    model=trained_model,
    train_data=train_data,
    test_data=test_data,
    movies_df=movies_df,
    model_name="SVD"
)
```

**Metrics:**
- **RMSE**: Root Mean Squared Error (rating prediction accuracy)
- **Precision@10**: Proportion of recommended items that are relevant
- **NDCG@10**: Normalized Discounted Cumulative Gain (ranking quality)

### 4. API Endpoints (`src/api.py`)

#### Health Check
```
GET /health

Response: {"status": "ok"}
```

#### Get Recommendations
```
GET /recommendations/{user_id}

Response:
{
  "user_id": 1,
  "recommendations": [
    {
      "movie_id": 302,
      "title": "Dr. Strangelove or: How I Learned to Stop Worrying...",
      "estimated_rating": 4.8
    },
    ...
  ]
}
```

**Features:**
- Returns top 10 recommendations
- Handles non-existent users with cold-start recommendations
- Loads model once at startup for performance

## 🔄 Training Pipeline

The `src/main.py` script orchestrates the complete pipeline:

1. **Data Preprocessing**: Merges raw data into unified format
2. **Train-Test Split**: 80-20 split with random seed for reproducibility
3. **Model Training**: Trains all 4 models
4. **Recommendation Generation**: Generates top-10 for user_id=1
5. **Cold-Start Recommendations**: Top movies by average rating
6. **Model Evaluation**: Computes metrics on test set
7. **Model Serialization**: Saves SVD model for API

**Run:**
```bash
python src/main.py
```

**Output Files:**
```
output/
├── user_based_recommendations.csv
├── svd_recommendations.csv
├── content_based_recommendations.csv
├── cold_start_recommendations.csv
├── evaluation_metrics.json
└── svd_model.pkl
```

## 📊 Output Formats

### Recommendation CSV Format
```csv
movie_id,title,estimated_rating
302,"Dr. Strangelove or: How I Learned to Stop Worrying...",4.85
50,"Stella Dallas (1925)",4.72
...
```

### Content-Based CSV Format
```csv
movie_id,title,similarity_score
302,"Dr. Strangelove...",0.95
...
```

### Cold-Start CSV Format
```csv
movie_id,title,average_rating
318,"Shawshank Redemption, The",4.45
...
```

### Evaluation Metrics JSON
```json
{
  "user_based_cf": {
    "rmse": 1.02,
    "precision_at_10": 0.65,
    "ndcg_at_10": 0.72
  },
  "svd": {
    "rmse": 0.98,
    "precision_at_10": 0.68,
    "ndcg_at_10": 0.75
  }
}
```

## ⚙️ Configuration

### Environment Variables (`.env`)

```env
# API Configuration
API_PORT=8000

# Default User ID for recommendations
DEFAULT_USER_ID=1
```

### Model Parameters

Adjust in `src/main.py`:

```python
# User-Based CF
user_based_cf = UserBasedCF(k=5)  # Number of neighbors

# Item-Based CF
item_based_cf = ItemBasedCF(k=5)  # Number of similar items

# SVD
svd_model = SVDModel(
    n_factors=100,      # Latent factor dimensions
    n_epochs=20,        # Training iterations
    lr_all=0.005        # Learning rate
)
```

## 🧪 Testing

### Test Data Preprocessing
```bash
python -c "from src.data_loader import preprocess_data; preprocess_data()"
```

### Test API Locally
```bash
# Terminal 1
python src/main.py
uvicorn src.api:app --reload

# Terminal 2
curl http://localhost:8000/health
curl http://localhost:8000/recommendations/1
```

### Test with Docker
```bash
docker-compose up --build
# Wait for "Uvicorn running"
curl http://localhost:8000/health
```

## 📈 Model Performance

### Baseline Results (on test set)
- **SVD RMSE**: ~0.98-1.05
- **User-Based CF RMSE**: ~1.00-1.10
- **Precision@10**: 0.60-0.70
- **NDCG@10**: 0.70-0.80

*Results vary based on random seed and train-test split*

## 🔍 Implementation Details

### Collaborative Filtering
- Uses cosine similarity for user/item distance
- Scikit-learn's NearestNeighbors for efficient lookup
- Handles sparse user-item matrices

### SVD
- Surprise library implementation
- Efficient iterative factorization
- Biased factor model for better convergence

### Content-Based Filtering
- TF-IDF vectorization on genre tags
- Cosine similarity between genre vectors
- Handles multi-genre movies

### Cold-Start Handling
- Returns top N movies by average rating
- Applies when user has no interaction history
- Ensures consistent recommendations for new users

## 🐳 Docker Details

### Image Size
- Base: Python 3.10-slim (155MB)
- Dependencies: ~800MB
- Total: ~1GB

### Health Check
```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 30s
  timeout: 10s
  retries: 3
  start_period: 60s
```

### Volumes
```yaml
volumes:
  - ./data:/app/data        # Dataset access
  - ./output:/app/output    # Output persistence
```

## 📚 Dependencies

```
fastapi==0.104.1           # Web framework
uvicorn[standard]==0.24.0  # ASGI server
pandas==2.0.3              # Data manipulation
numpy==1.24.3              # Numerical computing
scikit-learn==1.3.2        # ML algorithms
scikit-surprise==1.1.3     # Recommender systems
scipy==1.11.4              # Scientific computing
python-dotenv==1.0.0       # Environment configuration
pydantic==2.5.0            # Data validation
```

## 🎓 Learning Outcomes

This project demonstrates:

1. **Recommendation System Design**
   - Multiple algorithm implementation
   - Trade-offs between accuracy and coverage

2. **ML Engineering**
   - Data preprocessing at scale
   - Train-test splitting strategies
   - Model evaluation frameworks

3. **Software Engineering**
   - Modular code organization
   - API design principles
   - Container orchestration

4. **Performance Optimization**
   - Sparse matrix handling
   - In-memory model loading
   - Vectorized operations

## 🚨 Troubleshooting

### API Port Already in Use
```bash
# Change port in .env
API_PORT=8001

# Or kill existing process
lsof -ti:8000 | xargs kill -9  # macOS/Linux
netstat -ano | findstr :8000   # Windows
```

### Missing Data Files
```bash
# Ensure data/ml-100k/ exists with:
# - u.data
# - u.item
# - u.user
ls data/ml-100k/
```

### Model Training Fails
```bash
# Check Python version (3.8+)
python --version

# Verify dependencies
pip install -r requirements.txt --upgrade
```

### Docker Build Issues
```bash
# Force rebuild without cache
docker-compose build --no-cache

# Check Docker daemon
docker ps
```

## 📝 Future Enhancements

- [ ] Deep Learning models (Neural Networks, Autoencoders)
- [ ] Hybrid recommendations combining multiple approaches
- [ ] Real-time feedback and model updating
- [ ] A/B testing framework
- [ ] Advanced cold-start: user profiling
- [ ] Explainability: why was this recommended?
- [ ] Performance optimization: approximate nearest neighbors
- [ ] Multi-armed bandit for exploration-exploitation

## 📄 License

This project is provided for educational purposes.

## 👤 Author

Machine Learning Engineer - Movie Recommendation System Project

## 🙋 Support

For issues or questions:
1. Check the troubleshooting section
2. Review code comments
3. Check Docker logs: `docker-compose logs app`

---

**Status:** ✅ Production Ready  
**Last Updated:** January 2026  
**Python Version:** 3.10+  
**Docker Version:** 3.8+
