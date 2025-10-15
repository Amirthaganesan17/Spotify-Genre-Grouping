# Spotify Songs' Genre Segmentation Project

## 🎵 Project Overview

This project builds an automated music recommendation system using clustering algorithms to group songs with similar audio features. The system analyzes Spotify songs and creates clusters that can be used to recommend music based on audio characteristics.

## 📊 Project Objectives

1. **Data Preprocessing**: Clean and prepare the Spotify dataset for analysis
2. **Data Analysis & Visualization**: Create comprehensive visualizations to understand the data
3. **Correlation Analysis**: Show relationships between different audio features
4. **Clustering**: Group songs into clusters based on playlist genres and audio features
5. **Build Model**: Create a K-Means clustering model for music recommendation

## 🚀 Features

- ✅ Comprehensive data preprocessing (missing values, duplicates, outliers)
- ✅ Extensive data visualization (20+ plots)
- ✅ Correlation matrix analysis
- ✅ Multiple clustering metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz)
- ✅ Optimal cluster determination using Elbow method
- ✅ 2D and 3D cluster visualization using PCA
- ✅ Cluster profiling and analysis
- ✅ Genre distribution analysis within clusters
- ✅ Export clustered data for recommendation system

## 📁 Project Structure

```
Music Genre Classifier/
├── spotify_genre_segmentation.py    # Main analysis script
├── spotify_dataset.csv              # Dataset file
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── Output files (generated):
    ├── distribution_plots.png
    ├── boxplots_outliers.png
    ├── correlation_matrix.png
    ├── pairplot_features.png
    ├── genre_distribution.png
    ├── genre_feature_comparison.png
    ├── top_playlists.png
    ├── cluster_optimization.png
    ├── cluster_pca_2d.png
    ├── cluster_pca_3d.png
    ├── cluster_distribution.png
    ├── cluster_characteristics.png
    ├── cluster_radar_charts.png
    ├── cluster_genre_distribution.png
    ├── spotify_clustered_data.csv
    └── cluster_summary.txt
```

## 🛠️ Installation

1. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

## ▶️ Usage

### Run the complete analysis:

```bash
python spotify_genre_segmentation.py
```

This will execute the complete pipeline including:
- Data loading and exploration
- Data preprocessing
- Comprehensive visualizations
- Cluster optimization
- Model building and evaluation
- Cluster analysis and profiling
- Results export

## 📈 Output Files

### Visualizations

1. **distribution_plots.png** - Distribution of all audio features
2. **boxplots_outliers.png** - Box plots for outlier detection
3. **correlation_matrix.png** - Correlation between audio features
4. **pairplot_features.png** - Pairwise relationships between key features
5. **genre_distribution.png** - Distribution of playlist genres
6. **genre_feature_comparison.png** - Average features by genre
7. **top_playlists.png** - Top 20 playlists by song count
8. **cluster_optimization.png** - Metrics for determining optimal clusters
9. **cluster_pca_2d.png** - 2D cluster visualization
10. **cluster_pca_3d.png** - 3D cluster visualization
11. **cluster_distribution.png** - Distribution of songs across clusters
12. **cluster_characteristics.png** - Average features per cluster
13. **cluster_radar_charts.png** - Radar charts showing cluster profiles
14. **cluster_genre_distribution.png** - Genre distribution within clusters

### Data Files

1. **spotify_clustered_data.csv** - Original data with cluster assignments
2. **cluster_summary.txt** - Detailed text summary of each cluster

## 🎯 Audio Features Used

The clustering algorithm uses the following Spotify audio features:

- **Acousticness**: Confidence measure of whether the track is acoustic
- **Danceability**: How suitable a track is for dancing
- **Energy**: Perceptual measure of intensity and activity
- **Instrumentalness**: Predicts whether a track contains vocals
- **Liveness**: Detects presence of audience in the recording
- **Loudness**: Overall loudness of a track in decibels
- **Speechiness**: Detects presence of spoken words
- **Tempo**: Overall estimated tempo in beats per minute
- **Valence**: Musical positiveness conveyed by a track
- **Duration**: Length of the track in milliseconds
- **Key**: Key the track is in
- **Mode**: Major or minor mode
- **Time Signature**: Estimated time signature

## 🔍 Model Evaluation Metrics

The project uses multiple metrics to evaluate clustering quality:

- **Silhouette Score**: Measures how similar objects are to their own cluster compared to other clusters (-1 to 1, higher is better)
- **Davies-Bouldin Score**: Ratio of within-cluster to between-cluster distances (lower is better)
- **Calinski-Harabasz Score**: Ratio of between-cluster to within-cluster variance (higher is better)
- **Elbow Method**: Identifies optimal number of clusters by plotting inertia

## 💡 How to Use for Recommendations

Once the clustering model is built, you can use it for music recommendations:

1. **For existing songs**: Check which cluster they belong to
2. **For new songs**: Calculate audio features and assign to nearest cluster
3. **Make recommendations**: Suggest songs from the same cluster
4. **Similarity search**: Find songs with similar cluster characteristics

### Example Usage:

```python
# Load the trained model and scaler
spotify_project = SpotifyGenreSegmentation('spotify_dataset.csv')
spotify_project.load_data()
spotify_project.preprocess_data()
spotify_project.build_clustering_model()

# For a new song, get its features
new_song_features = [0.5, 0.7, 0.6, ...]  # Audio features

# Scale and predict cluster
new_song_scaled = spotify_project.scaler.transform([new_song_features])
cluster = spotify_project.kmeans_model.predict(new_song_scaled)[0]

# Get recommendations from the same cluster
recommendations = spotify_project.df_processed[
    spotify_project.df_processed['cluster'] == cluster
].sample(10)
```

## 📊 Expected Results

- **Data Understanding**: Comprehensive view of audio features and their distributions
- **Feature Relationships**: Correlation insights between different audio characteristics
- **Optimal Clusters**: Data-driven determination of the best number of clusters
- **Cluster Profiles**: Clear characterization of each cluster's audio signature
- **Genre Insights**: Understanding of how genres relate to audio features
- **Recommendation Ready**: Clustered data ready for building recommendation system

## 🎓 Key Insights

The project reveals:
- Which audio features are most correlated
- How different genres cluster based on audio characteristics
- Natural groupings of songs with similar properties
- Feature patterns that define different music styles
- Optimal segmentation for recommendation systems

## 🔧 Customization

You can customize the analysis by modifying:

- **Number of clusters**: Change `n_clusters` parameter
- **Features used**: Modify `numeric_features` list
- **Visualization style**: Adjust matplotlib/seaborn parameters
- **Outlier handling**: Change IQR multiplier or use different methods
- **Scaling method**: Use MinMaxScaler or RobustScaler instead

## 📝 Notes

- The script automatically saves all visualizations as high-resolution PNG files
- Cluster assignments are added to the dataset and saved as CSV
- The model uses StandardScaler for feature normalization
- PCA is used only for visualization, not for clustering
- Multiple evaluation metrics ensure robust cluster quality

## 🤝 Contributing

Feel free to enhance the project by:
- Adding more clustering algorithms (DBSCAN, Hierarchical, etc.)
- Implementing advanced recommendation techniques
- Adding interactive visualizations (Plotly, Bokeh)
- Creating a web interface for the recommendation system
- Optimizing performance for larger datasets

## 📄 License

This project is created for educational and research purposes.

## 👤 Author

Music Genre Classifier Project - Spotify Genre Segmentation

---

**Happy Clustering! 🎵🎶**
