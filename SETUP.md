# Setup and Installation Guide

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## 🚀 Quick Setup

### Step 1: Install Dependencies

Open PowerShell in the project directory and run:

```powershell
pip install -r requirements.txt
```

This will install:
- pandas (Data manipulation)
- numpy (Numerical computing)
- matplotlib (Plotting)
- seaborn (Statistical visualization)
- scikit-learn (Machine learning)

### Step 2: Verify Dataset

Make sure `spotify_dataset.csv` is in the project directory:

```powershell
Test-Path spotify_dataset.csv
```

Should return `True`

## ▶️ Running the Project

### Option 1: Python Script (Automated)

Run the complete analysis pipeline:

```powershell
python spotify_genre_segmentation.py
```

### Option 2: Quick Start Script (Interactive)

Run with prompts:

```powershell
python run_analysis.py
```

### Option 3: Jupyter Notebook (Interactive Analysis)

1. Install Jupyter:
```powershell
pip install jupyter
```

2. Start Jupyter:
```powershell
jupyter notebook
```

3. Open `spotify_analysis.ipynb` and run cells sequentially

## 📊 Expected Output

After running the analysis, you will get:

### Visualization Files (PNG):
1. `distribution_plots.png` - Feature distributions
2. `boxplots_outliers.png` - Outlier detection
3. `correlation_matrix.png` - Feature correlations
4. `pairplot_features.png` - Pairwise feature relationships
5. `genre_distribution.png` - Genre counts
6. `genre_feature_comparison.png` - Features by genre
7. `top_playlists.png` - Most popular playlists
8. `cluster_optimization.png` - Cluster optimization metrics
9. `cluster_pca_2d.png` - 2D cluster visualization
10. `cluster_pca_3d.png` - 3D cluster visualization
11. `cluster_distribution.png` - Cluster sizes
12. `cluster_characteristics.png` - Feature averages per cluster
13. `cluster_radar_charts.png` - Cluster profiles
14. `cluster_genre_distribution.png` - Genres in clusters

### Data Files:
- `spotify_clustered_data.csv` - Original data with cluster assignments
- `cluster_summary.txt` - Detailed cluster report

## 🔧 Troubleshooting

### Issue: Module not found

**Solution:** Make sure all dependencies are installed:
```powershell
pip install --upgrade -r requirements.txt
```

### Issue: Dataset not found

**Solution:** Verify the CSV file is in the correct location:
```powershell
Get-ChildItem *.csv
```

### Issue: Memory errors with large dataset

**Solution:** The script samples data for visualizations. If needed, reduce sample size in the code:
```python
sample_size = min(5000, len(df))  # Reduce 5000 to a smaller number
```

### Issue: Plotting errors

**Solution:** If using SSH or remote session, add this at the beginning:
```python
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
```

## 🎯 Customization

### Change Number of Clusters

Edit in `spotify_genre_segmentation.py`:
```python
spotify_project.build_clustering_model(n_clusters=6)  # Set desired number
```

### Select Different Features

Modify the feature list:
```python
numeric_features = ['danceability', 'energy', 'valence', 'acousticness']
```

### Adjust Visualization Style

Change plot style:
```python
plt.style.use('ggplot')  # or 'seaborn', 'fivethirtyeight', etc.
sns.set_palette("Set2")
```

## 📚 Additional Resources

### Understanding the Features

- **Acousticness** (0-1): Confidence that track is acoustic
- **Danceability** (0-1): How suitable for dancing
- **Energy** (0-1): Perceptual intensity and activity
- **Instrumentalness** (0-1): Predicts no vocals
- **Liveness** (0-1): Audience presence probability
- **Loudness** (dB): Overall volume (-60 to 0)
- **Speechiness** (0-1): Presence of spoken words
- **Tempo** (BPM): Speed of the track
- **Valence** (0-1): Musical positiveness

### Clustering Metrics

- **Silhouette Score** (-1 to 1): Higher is better, measures cluster cohesion
- **Davies-Bouldin Score** (0+): Lower is better, measures cluster separation
- **Calinski-Harabasz Score** (0+): Higher is better, variance ratio criterion
- **Inertia**: Sum of squared distances to centroids (lower is better)

## 💡 Next Steps

After completing the analysis:

1. **Explore the clusters**: Open `cluster_summary.txt` to understand each cluster
2. **Review visualizations**: Check all PNG files for insights
3. **Build recommendations**: Use `spotify_clustered_data.csv` to create a recommendation engine
4. **Experiment**: Try different cluster numbers or features
5. **Deploy**: Create a web app or API for real-time recommendations

## 📞 Support

If you encounter issues:
1. Check Python version: `python --version`
2. Check installed packages: `pip list`
3. Verify dataset format: `python -c "import pandas as pd; print(pd.read_csv('spotify_dataset.csv').head())"`

---

**Ready to start? Run:**
```powershell
python spotify_genre_segmentation.py
```
