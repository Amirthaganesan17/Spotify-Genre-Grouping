
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class SpotifyGenreSegmentation:
   
    
    def __init__(self, dataset_path):

        self.dataset_path = dataset_path
        self.df = None
        self.df_processed = None
        self.numeric_features = None
        self.scaler = StandardScaler()
        self.kmeans_model = None
        
    def load_data(self):

        print("=" * 80)
        print("LOADING DATA")
        print("=" * 80)
        
        self.df = pd.read_csv(self.dataset_path)
        print(f"\n✓ Dataset loaded successfully!")
        print(f"  Shape: {self.df.shape}")
        print(f"  Rows: {self.df.shape[0]:,}")
        print(f"  Columns: {self.df.shape[1]}")
        
        return self.df
    
    def explore_data(self):
        """Perform initial data exploration"""
        print("\n" + "=" * 80)
        print("DATA EXPLORATION")
        print("=" * 80)
        
        print("\n1. Dataset Info:")
        print("-" * 40)
        self.df.info()
        
        print("\n2. First Few Rows:")
        print("-" * 40)
        print(self.df.head())
        
        print("\n3. Statistical Summary:")
        print("-" * 40)
        print(self.df.describe())
        
        print("\n4. Column Names:")
        print("-" * 40)
        print(self.df.columns.tolist())
        
        print("\n5. Data Types:")
        print("-" * 40)
        print(self.df.dtypes)
        
    def preprocess_data(self):
        """Perform data preprocessing operations"""
        print("\n" + "=" * 80)
        print("DATA PREPROCESSING")
        print("=" * 80)
        
        self.df_processed = self.df.copy()
        
        # 1. Check for missing values
        print("\n1. Checking Missing Values:")
        print("-" * 40)
        missing_values = self.df_processed.isnull().sum()
        missing_percent = (missing_values / len(self.df_processed)) * 100
        missing_df = pd.DataFrame({
            'Missing Values': missing_values,
            'Percentage': missing_percent
        })
        print(missing_df[missing_df['Missing Values'] > 0])
        
        if missing_df['Missing Values'].sum() == 0:
            print("✓ No missing values found!")
        else:
            print("\n  Handling missing values...")
            # Drop rows with missing values or fill them appropriately
            self.df_processed = self.df_processed.dropna()
            print(f"  ✓ Rows after handling missing values: {len(self.df_processed):,}")
        
        # 2. Check for duplicates
        print("\n2. Checking Duplicate Rows:")
        print("-" * 40)
        duplicates = self.df_processed.duplicated().sum()
        print(f"  Duplicate rows found: {duplicates}")
        
        if duplicates > 0:
            self.df_processed = self.df_processed.drop_duplicates()
            print(f"  ✓ Duplicates removed. Rows after removal: {len(self.df_processed):,}")
        else:
            print("  ✓ No duplicates found!")
        
        # 3. Identify numeric and categorical columns
        print("\n3. Identifying Column Types:")
        print("-" * 40)
        numeric_cols = self.df_processed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df_processed.select_dtypes(include=['object']).columns.tolist()
        
        print(f"  Numeric columns ({len(numeric_cols)}): {numeric_cols}")
        print(f"  Categorical columns ({len(categorical_cols)}): {categorical_cols}")
        
        # 4. Remove non-feature columns (like IDs, names, URIs)
        print("\n4. Selecting Relevant Features:")
        print("-" * 40)
        
        # Identify audio features for clustering
        potential_features = [
            'acousticness', 'danceability', 'duration_ms', 'energy', 
            'instrumentalness', 'key', 'liveness', 'loudness', 
            'mode', 'speechiness', 'tempo', 'time_signature', 'valence'
        ]
        
        self.numeric_features = [col for col in potential_features if col in self.df_processed.columns]
        print(f"  Selected audio features for clustering: {self.numeric_features}")
        
        # 5. Check for outliers using IQR method
        print("\n5. Checking for Outliers (IQR Method):")
        print("-" * 40)
        outlier_count = {}
        
        for col in self.numeric_features:
            Q1 = self.df_processed[col].quantile(0.25)
            Q3 = self.df_processed[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = ((self.df_processed[col] < lower_bound) | (self.df_processed[col] > upper_bound)).sum()
            outlier_count[col] = outliers
            
        outlier_df = pd.DataFrame(list(outlier_count.items()), columns=['Feature', 'Outliers'])
        outlier_df['Percentage'] = (outlier_df['Outliers'] / len(self.df_processed)) * 100
        print(outlier_df)
        
        print("\n6. Feature Scaling:")
        print("-" * 40)
        print("  Standardizing numeric features using StandardScaler...")
        # Note: We'll scale during clustering to preserve original data for visualization
        
        print("\n✓ Preprocessing completed successfully!")
        print(f"  Final dataset shape: {self.df_processed.shape}")
        
        return self.df_processed
    
    def visualize_data(self):
        """Create comprehensive visualizations for data analysis"""
        print("\n" + "=" * 80)
        print("DATA VISUALIZATION & ANALYSIS")
        print("=" * 80)
        
        # 1. Distribution of numeric features
        print("\n1. Creating distribution plots for audio features...")
        fig, axes = plt.subplots(5, 3, figsize=(18, 20))
        fig.suptitle('Distribution of Audio Features', fontsize=16, fontweight='bold', y=0.995)
        
        for idx, col in enumerate(self.numeric_features):
            row = idx // 3
            col_idx = idx % 3
            
            axes[row, col_idx].hist(self.df_processed[col], bins=50, edgecolor='black', alpha=0.7)
            axes[row, col_idx].set_title(f'{col.capitalize()}', fontweight='bold')
            axes[row, col_idx].set_xlabel(col)
            axes[row, col_idx].set_ylabel('Frequency')
            axes[row, col_idx].grid(True, alpha=0.3)
        
        # Remove extra subplots
        for idx in range(len(self.numeric_features), 15):
            row = idx // 3
            col_idx = idx % 3
            fig.delaxes(axes[row, col_idx])
        
        plt.tight_layout()
        plt.savefig('distribution_plots.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: distribution_plots.png")
        plt.show()
        
        # 2. Box plots for outlier detection
        print("\n2. Creating box plots for outlier detection...")
        fig, axes = plt.subplots(5, 3, figsize=(18, 20))
        fig.suptitle('Box Plots - Outlier Detection', fontsize=16, fontweight='bold', y=0.995)
        
        for idx, col in enumerate(self.numeric_features):
            row = idx // 3
            col_idx = idx % 3
            
            axes[row, col_idx].boxplot(self.df_processed[col].dropna(), vert=True)
            axes[row, col_idx].set_title(f'{col.capitalize()}', fontweight='bold')
            axes[row, col_idx].set_ylabel(col)
            axes[row, col_idx].grid(True, alpha=0.3)
        
        # Remove extra subplots
        for idx in range(len(self.numeric_features), 15):
            row = idx // 3
            col_idx = idx % 3
            fig.delaxes(axes[row, col_idx])
        
        plt.tight_layout()
        plt.savefig('boxplots_outliers.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: boxplots_outliers.png")
        plt.show()
        
        # 3. Correlation matrix
        print("\n3. Creating correlation matrix...")
        plt.figure(figsize=(14, 12))
        correlation_matrix = self.df_processed[self.numeric_features].corr()
        
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
                    cmap='coolwarm', center=0, square=True, linewidths=1,
                    cbar_kws={"shrink": 0.8})
        plt.title('Correlation Matrix of Audio Features', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: correlation_matrix.png")
        plt.show()
        
        # 4. Pairplot for key features
        print("\n4. Creating pairplot for key features...")
        key_features = ['danceability', 'energy', 'valence', 'acousticness', 'loudness']
        key_features = [f for f in key_features if f in self.numeric_features]
        
        if len(key_features) >= 3:
            sample_size = min(5000, len(self.df_processed))
            sample_df = self.df_processed[key_features].sample(n=sample_size, random_state=42)
            
            pairplot = sns.pairplot(sample_df, diag_kind='kde', plot_kws={'alpha': 0.6})
            pairplot.fig.suptitle('Pairplot of Key Audio Features', y=1.01, fontsize=16, fontweight='bold')
            plt.savefig('pairplot_features.png', dpi=300, bbox_inches='tight')
            print("  ✓ Saved: pairplot_features.png")
            plt.show()
        
        # 5. Categorical analysis (if applicable)
        categorical_cols = self.df_processed.select_dtypes(include=['object']).columns.tolist()
        
        if 'playlist_genre' in categorical_cols:
            print("\n5. Analyzing playlist genres...")
            
            plt.figure(figsize=(12, 6))
            genre_counts = self.df_processed['playlist_genre'].value_counts()
            sns.barplot(x=genre_counts.values, y=genre_counts.index, palette='viridis')
            plt.title('Distribution of Playlist Genres', fontsize=14, fontweight='bold')
            plt.xlabel('Count')
            plt.ylabel('Genre')
            plt.tight_layout()
            plt.savefig('genre_distribution.png', dpi=300, bbox_inches='tight')
            print("  ✓ Saved: genre_distribution.png")
            plt.show()
            
            # Genre-wise feature analysis
            print("\n6. Creating genre-wise feature comparison...")
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            fig.suptitle('Average Audio Features by Genre', fontsize=16, fontweight='bold')
            
            key_features_for_genre = ['danceability', 'energy', 'valence', 'acousticness', 'speechiness', 'instrumentalness']
            key_features_for_genre = [f for f in key_features_for_genre if f in self.numeric_features]
            
            for idx, feature in enumerate(key_features_for_genre[:6]):
                row = idx // 3
                col = idx % 3
                
                genre_feature_mean = self.df_processed.groupby('playlist_genre')[feature].mean().sort_values(ascending=False)
                sns.barplot(x=genre_feature_mean.values, y=genre_feature_mean.index, ax=axes[row, col], palette='coolwarm')
                axes[row, col].set_title(f'{feature.capitalize()}', fontweight='bold')
                axes[row, col].set_xlabel('Average Value')
                axes[row, col].set_ylabel('')
            
            plt.tight_layout()
            plt.savefig('genre_feature_comparison.png', dpi=300, bbox_inches='tight')
            print("  ✓ Saved: genre_feature_comparison.png")
            plt.show()
        
        if 'playlist_name' in categorical_cols:
            print("\n7. Analyzing top playlists...")
            
            plt.figure(figsize=(14, 8))
            top_playlists = self.df_processed['playlist_name'].value_counts().head(20)
            sns.barplot(y=top_playlists.index, x=top_playlists.values, palette='mako')
            plt.title('Top 20 Playlists by Song Count', fontsize=14, fontweight='bold')
            plt.xlabel('Number of Songs')
            plt.ylabel('Playlist Name')
            plt.tight_layout()
            plt.savefig('top_playlists.png', dpi=300, bbox_inches='tight')
            print("  ✓ Saved: top_playlists.png")
            plt.show()
        
        print("\n✓ All visualizations completed!")
    
    def determine_optimal_clusters(self, max_clusters=10):
        """
        Determine optimal number of clusters using Elbow Method and Silhouette Score
        
        Parameters:
        -----------
        max_clusters : int
            Maximum number of clusters to test
        """
        print("\n" + "=" * 80)
        print("DETERMINING OPTIMAL NUMBER OF CLUSTERS")
        print("=" * 80)
        
        # Prepare data for clustering
        X = self.df_processed[self.numeric_features].values
        X_scaled = self.scaler.fit_transform(X)
        
        inertias = []
        silhouette_scores = []
        db_scores = []
        ch_scores = []
        
        K_range = range(2, max_clusters + 1)
        
        print("\nCalculating metrics for different cluster numbers...")
        for k in K_range:
            print(f"  Testing k={k}...", end=" ")
            
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X_scaled, labels))
            db_scores.append(davies_bouldin_score(X_scaled, labels))
            ch_scores.append(calinski_harabasz_score(X_scaled, labels))
            
            print("✓")
        
        # Plot results
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Cluster Optimization Metrics', fontsize=16, fontweight='bold')
        
        # Elbow Method
        axes[0, 0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
        axes[0, 0].set_xlabel('Number of Clusters (k)', fontsize=12)
        axes[0, 0].set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
        axes[0, 0].set_title('Elbow Method', fontweight='bold', fontsize=14)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Silhouette Score
        axes[0, 1].plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Number of Clusters (k)', fontsize=12)
        axes[0, 1].set_ylabel('Silhouette Score', fontsize=12)
        axes[0, 1].set_title('Silhouette Score (Higher is Better)', fontweight='bold', fontsize=14)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Davies-Bouldin Score
        axes[1, 0].plot(K_range, db_scores, 'ro-', linewidth=2, markersize=8)
        axes[1, 0].set_xlabel('Number of Clusters (k)', fontsize=12)
        axes[1, 0].set_ylabel('Davies-Bouldin Score', fontsize=12)
        axes[1, 0].set_title('Davies-Bouldin Score (Lower is Better)', fontweight='bold', fontsize=14)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Calinski-Harabasz Score
        axes[1, 1].plot(K_range, ch_scores, 'mo-', linewidth=2, markersize=8)
        axes[1, 1].set_xlabel('Number of Clusters (k)', fontsize=12)
        axes[1, 1].set_ylabel('Calinski-Harabasz Score', fontsize=12)
        axes[1, 1].set_title('Calinski-Harabasz Score (Higher is Better)', fontweight='bold', fontsize=14)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('cluster_optimization.png', dpi=300, bbox_inches='tight')
        print("\n✓ Saved: cluster_optimization.png")
        plt.show()
        
        # Recommend optimal k
        optimal_k_silhouette = K_range[np.argmax(silhouette_scores)]
        optimal_k_db = K_range[np.argmin(db_scores)]
        optimal_k_ch = K_range[np.argmax(ch_scores)]
        
        print("\n" + "=" * 80)
        print("OPTIMIZATION RESULTS")
        print("=" * 80)
        print(f"\n  Optimal k based on Silhouette Score: {optimal_k_silhouette}")
        print(f"  Optimal k based on Davies-Bouldin Score: {optimal_k_db}")
        print(f"  Optimal k based on Calinski-Harabasz Score: {optimal_k_ch}")
        
        # Calculate elbow point (simple method)
        differences = np.diff(inertias)
        second_differences = np.diff(differences)
        elbow_k = K_range[np.argmin(second_differences) + 1]
        print(f"  Optimal k based on Elbow Method: {elbow_k}")
        
        recommended_k = optimal_k_silhouette  # Use silhouette score as primary metric
        print(f"\n  ⭐ Recommended number of clusters: {recommended_k}")
        
        return recommended_k
    
    def build_clustering_model(self, n_clusters=None):
        """
        Build and train K-Means clustering model
        
        Parameters:
        -----------
        n_clusters : int, optional
            Number of clusters. If None, will use optimal number
        """
        print("\n" + "=" * 80)
        print("BUILDING CLUSTERING MODEL")
        print("=" * 80)
        
        if n_clusters is None:
            n_clusters = self.determine_optimal_clusters()
        
        print(f"\nBuilding K-Means model with {n_clusters} clusters...")
        
        # Prepare data
        X = self.df_processed[self.numeric_features].values
        X_scaled = self.scaler.fit_transform(X)
        
        # Build model
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        self.df_processed['cluster'] = self.kmeans_model.fit_predict(X_scaled)
        
        print("✓ Model training completed!")
        
        # Model evaluation
        print("\n" + "=" * 80)
        print("MODEL EVALUATION METRICS")
        print("=" * 80)
        
        silhouette = silhouette_score(X_scaled, self.df_processed['cluster'])
        db_score = davies_bouldin_score(X_scaled, self.df_processed['cluster'])
        ch_score = calinski_harabasz_score(X_scaled, self.df_processed['cluster'])
        
        print(f"\n  Silhouette Score: {silhouette:.4f} (Range: -1 to 1, Higher is better)")
        print(f"  Davies-Bouldin Score: {db_score:.4f} (Lower is better)")
        print(f"  Calinski-Harabasz Score: {ch_score:.4f} (Higher is better)")
        print(f"  Inertia: {self.kmeans_model.inertia_:.2f}")
        
        # Cluster distribution
        print("\n" + "=" * 80)
        print("CLUSTER DISTRIBUTION")
        print("=" * 80)
        
        cluster_counts = self.df_processed['cluster'].value_counts().sort_index()
        print("\n  Cluster | Count | Percentage")
        print("  " + "-" * 35)
        for cluster, count in cluster_counts.items():
            percentage = (count / len(self.df_processed)) * 100
            print(f"  {cluster:7d} | {count:5d} | {percentage:6.2f}%")
        
        return self.kmeans_model
    
    def visualize_clusters(self):
        """Create visualizations for clustering results"""
        print("\n" + "=" * 80)
        print("CLUSTER VISUALIZATION")
        print("=" * 80)
        
        X = self.df_processed[self.numeric_features].values
        X_scaled = self.scaler.transform(X)
        
        # 1. PCA for 2D visualization
        print("\n1. Creating 2D cluster visualization using PCA...")
        pca_2d = PCA(n_components=2, random_state=42)
        X_pca_2d = pca_2d.fit_transform(X_scaled)
        
        self.df_processed['pca1'] = X_pca_2d[:, 0]
        self.df_processed['pca2'] = X_pca_2d[:, 1]
        
        plt.figure(figsize=(14, 10))
        scatter = plt.scatter(self.df_processed['pca1'], self.df_processed['pca2'], 
                             c=self.df_processed['cluster'], cmap='tab10', 
                             alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        
        # Plot centroids
        centroids_pca = pca_2d.transform(self.kmeans_model.cluster_centers_)
        plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
                   c='red', marker='X', s=300, edgecolors='black', linewidth=2,
                   label='Centroids')
        
        plt.xlabel(f'First Principal Component ({pca_2d.explained_variance_ratio_[0]:.2%} variance)', fontsize=12)
        plt.ylabel(f'Second Principal Component ({pca_2d.explained_variance_ratio_[1]:.2%} variance)', fontsize=12)
        plt.title('Cluster Visualization using PCA (2D)', fontsize=16, fontweight='bold')
        plt.colorbar(scatter, label='Cluster')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('cluster_pca_2d.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: cluster_pca_2d.png")
        plt.show()
        
        # 2. PCA for 3D visualization
        print("\n2. Creating 3D cluster visualization using PCA...")
        pca_3d = PCA(n_components=3, random_state=42)
        X_pca_3d = pca_3d.fit_transform(X_scaled)
        
        fig = plt.figure(figsize=(16, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2],
                            c=self.df_processed['cluster'], cmap='tab10',
                            alpha=0.6, s=50, edgecolors='black', linewidth=0.3)
        
        # Plot centroids
        centroids_pca_3d = pca_3d.transform(self.kmeans_model.cluster_centers_)
        ax.scatter(centroids_pca_3d[:, 0], centroids_pca_3d[:, 1], centroids_pca_3d[:, 2],
                  c='red', marker='X', s=300, edgecolors='black', linewidth=2,
                  label='Centroids')
        
        ax.set_xlabel(f'PC1 ({pca_3d.explained_variance_ratio_[0]:.2%})', fontsize=10)
        ax.set_ylabel(f'PC2 ({pca_3d.explained_variance_ratio_[1]:.2%})', fontsize=10)
        ax.set_zlabel(f'PC3 ({pca_3d.explained_variance_ratio_[2]:.2%})', fontsize=10)
        ax.set_title('Cluster Visualization using PCA (3D)', fontsize=16, fontweight='bold', pad=20)
        plt.colorbar(scatter, label='Cluster', shrink=0.8)
        ax.legend()
        plt.tight_layout()
        plt.savefig('cluster_pca_3d.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: cluster_pca_3d.png")
        plt.show()
        
        # 3. Cluster distribution
        print("\n3. Creating cluster distribution plot...")
        plt.figure(figsize=(12, 6))
        cluster_counts = self.df_processed['cluster'].value_counts().sort_index()
        sns.barplot(x=cluster_counts.index, y=cluster_counts.values, palette='viridis')
        plt.xlabel('Cluster', fontsize=12)
        plt.ylabel('Number of Songs', fontsize=12)
        plt.title('Distribution of Songs Across Clusters', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add count labels on bars
        for i, count in enumerate(cluster_counts.values):
            plt.text(i, count, str(count), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('cluster_distribution.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: cluster_distribution.png")
        plt.show()
        
        # 4. Cluster characteristics heatmap
        print("\n4. Creating cluster characteristics heatmap...")
        cluster_means = self.df_processed.groupby('cluster')[self.numeric_features].mean()
        
        plt.figure(figsize=(14, 10))
        sns.heatmap(cluster_means.T, annot=True, fmt='.2f', cmap='YlGnBu', 
                   linewidths=1, cbar_kws={"shrink": 0.8})
        plt.xlabel('Cluster', fontsize=12)
        plt.ylabel('Audio Features', fontsize=12)
        plt.title('Average Feature Values per Cluster', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('cluster_characteristics.png', dpi=300, bbox_inches='tight')
        print("  ✓ Saved: cluster_characteristics.png")
        plt.show()
        
        # 5. Radar chart for cluster profiles
        print("\n5. Creating radar charts for cluster profiles...")
        n_clusters = len(cluster_means)
        
        # Normalize features for radar chart
        cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
        
        # Select key features for radar chart
        radar_features = ['danceability', 'energy', 'valence', 'acousticness', 'loudness', 'speechiness']
        radar_features = [f for f in radar_features if f in self.numeric_features]
        
        if len(radar_features) >= 3:
            n_features = len(radar_features)
            angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist()
            angles += angles[:1]
            
            fig, axes = plt.subplots(2, 3, figsize=(18, 12), subplot_kw=dict(projection='polar'))
            axes = axes.flatten()
            
            for cluster_id in range(min(n_clusters, 6)):
                ax = axes[cluster_id]
                
                values = cluster_means_norm.loc[cluster_id, radar_features].tolist()
                values += values[:1]
                
                ax.plot(angles, values, 'o-', linewidth=2, label=f'Cluster {cluster_id}')
                ax.fill(angles, values, alpha=0.25)
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(radar_features, size=9)
                ax.set_ylim(0, 1)
                ax.set_title(f'Cluster {cluster_id} Profile', fontweight='bold', size=12, pad=20)
                ax.grid(True)
            
            # Remove extra subplots
            for i in range(n_clusters, 6):
                fig.delaxes(axes[i])
            
            plt.suptitle('Cluster Profiles - Radar Charts', fontsize=16, fontweight='bold', y=0.98)
            plt.tight_layout()
            plt.savefig('cluster_radar_charts.png', dpi=300, bbox_inches='tight')
            print("  ✓ Saved: cluster_radar_charts.png")
            plt.show()
        
        # 6. Genre distribution within clusters (if genre column exists)
        if 'playlist_genre' in self.df_processed.columns:
            print("\n6. Analyzing genre distribution within clusters...")
            
            plt.figure(figsize=(14, 8))
            cluster_genre = pd.crosstab(self.df_processed['cluster'], 
                                       self.df_processed['playlist_genre'], 
                                       normalize='index') * 100
            
            cluster_genre.plot(kind='bar', stacked=True, ax=plt.gca(), 
                              colormap='tab10', edgecolor='black', linewidth=0.5)
            plt.xlabel('Cluster', fontsize=12)
            plt.ylabel('Percentage', fontsize=12)
            plt.title('Genre Distribution within Each Cluster', fontsize=14, fontweight='bold')
            plt.legend(title='Genre', bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.xticks(rotation=0)
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig('cluster_genre_distribution.png', dpi=300, bbox_inches='tight')
            print("  ✓ Saved: cluster_genre_distribution.png")
            plt.show()
        
        print("\n✓ All cluster visualizations completed!")
    
    def analyze_clusters(self):
        """Provide detailed analysis of each cluster"""
        print("\n" + "=" * 80)
        print("DETAILED CLUSTER ANALYSIS")
        print("=" * 80)
        
        for cluster_id in sorted(self.df_processed['cluster'].unique()):
            print(f"\n{'='*80}")
            print(f"CLUSTER {cluster_id}")
            print(f"{'='*80}")
            
            cluster_data = self.df_processed[self.df_processed['cluster'] == cluster_id]
            
            print(f"\nNumber of songs: {len(cluster_data):,}")
            print(f"Percentage of total: {(len(cluster_data) / len(self.df_processed)) * 100:.2f}%")
            
            print("\nAverage Audio Features:")
            print("-" * 40)
            for feature in self.numeric_features:
                avg_value = cluster_data[feature].mean()
                print(f"  {feature:20s}: {avg_value:8.3f}")
            
            # Top genres in this cluster
            if 'playlist_genre' in cluster_data.columns:
                print("\nTop Genres in this Cluster:")
                print("-" * 40)
                top_genres = cluster_data['playlist_genre'].value_counts().head(5)
                for genre, count in top_genres.items():
                    percentage = (count / len(cluster_data)) * 100
                    print(f"  {genre:20s}: {count:5d} songs ({percentage:5.2f}%)")
            
            # Sample tracks
            if 'track_name' in cluster_data.columns:
                print("\nSample Tracks from this Cluster:")
                print("-" * 40)
                sample_tracks = cluster_data['track_name'].sample(min(5, len(cluster_data)), random_state=42)
                for i, track in enumerate(sample_tracks, 1):
                    print(f"  {i}. {track}")
        
        print("\n" + "=" * 80)
    
    def save_results(self):
        """Save the clustered data to CSV"""
        print("\n" + "=" * 80)
        print("SAVING RESULTS")
        print("=" * 80)
        
        output_file = 'spotify_clustered_data.csv'
        self.df_processed.to_csv(output_file, index=False)
        print(f"\n✓ Clustered data saved to: {output_file}")
        
        # Save cluster summary
        summary_file = 'cluster_summary.txt'
        with open(summary_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("SPOTIFY GENRE SEGMENTATION - CLUSTER SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            
            f.write(f"Total songs: {len(self.df_processed):,}\n")
            f.write(f"Number of clusters: {len(self.df_processed['cluster'].unique())}\n")
            f.write(f"Features used: {', '.join(self.numeric_features)}\n\n")
            
            for cluster_id in sorted(self.df_processed['cluster'].unique()):
                cluster_data = self.df_processed[self.df_processed['cluster'] == cluster_id]
                
                f.write(f"\n{'='*80}\n")
                f.write(f"CLUSTER {cluster_id}\n")
                f.write(f"{'='*80}\n")
                f.write(f"Number of songs: {len(cluster_data):,}\n")
                f.write(f"Percentage: {(len(cluster_data) / len(self.df_processed)) * 100:.2f}%\n\n")
                
                f.write("Average Features:\n")
                for feature in self.numeric_features:
                    f.write(f"  {feature:20s}: {cluster_data[feature].mean():8.3f}\n")
                
                if 'playlist_genre' in cluster_data.columns:
                    f.write("\nTop Genres:\n")
                    top_genres = cluster_data['playlist_genre'].value_counts().head(3)
                    for genre, count in top_genres.items():
                        f.write(f"  {genre:20s}: {count:5d} songs\n")
        
        print(f"✓ Cluster summary saved to: {summary_file}")
        
        return output_file
    
    def run_complete_pipeline(self):
        """Run the complete analysis and clustering pipeline"""
        print("\n" + "=" * 80)
        print("SPOTIFY SONGS' GENRE SEGMENTATION PROJECT")
        print("=" * 80)
        print("\nStarting complete analysis pipeline...")
        
        # Load data
        self.load_data()
        
        # Explore data
        self.explore_data()
        
        # Preprocess
        self.preprocess_data()
        
        # Visualize
        self.visualize_data()
        
        # Build model
        self.build_clustering_model()
        
        # Visualize clusters
        self.visualize_clusters()
        
        # Analyze clusters
        self.analyze_clusters()
        
        # Save results
        self.save_results()
        
        print("\n" + "=" * 80)
        print("PROJECT COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\n✓ All preprocessing, analysis, clustering, and visualizations completed!")
        print("✓ The recommendation system can now be built based on these clusters.")
        print("\nHow it works for recommendations:")
        print("  1. New songs can be assigned to clusters based on their audio features")
        print("  2. Songs in the same cluster have similar audio characteristics")
        print("  3. Recommend songs from the same cluster as the user's favorites")
        print("  4. Use cluster centroids to find the best matching cluster for any song")
        print("\n" + "=" * 80)


def main():
    """Main function to run the project"""
    
    # Initialize the project
    dataset_path = 'spotify_dataset.csv'
    
    spotify_project = SpotifyGenreSegmentation(dataset_path)
    
    # Run the complete pipeline
    spotify_project.run_complete_pipeline()


if __name__ == "__main__":
    main()
