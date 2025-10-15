
from spotify_genre_segmentation import SpotifyGenreSegmentation

def main():
    print("\n" + "🎵" * 40)
    print("SPOTIFY SONGS' GENRE SEGMENTATION")
    print("Automated Music Recommendation System")
    print("🎵" * 40 + "\n")
    
    # Dataset path
    dataset_path = 'spotify_dataset.csv'
    
    print("Initializing the analysis...")
    spotify_project = SpotifyGenreSegmentation(dataset_path)
    
    print("\nStarting the complete analysis pipeline...")
    print("This will:")
    print("  ✓ Load and explore the dataset")
    print("  ✓ Preprocess the data")
    print("  ✓ Create comprehensive visualizations")
    print("  ✓ Build clustering model")
    print("  ✓ Analyze and visualize clusters")
    print("  ✓ Save results and reports")
    
    input("\nPress Enter to start the analysis...")
    
    # Run the complete pipeline
    spotify_project.run_complete_pipeline()
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  📊 15+ visualization plots (PNG)")
    print("  📁 spotify_clustered_data.csv (Data with cluster assignments)")
    print("  📄 cluster_summary.txt (Detailed cluster report)")
    print("\nYou can now use the clustered data to build a recommendation system!")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
