from sarenv import DatasetLoader
import numpy as np

loader = DatasetLoader(
    dataset_directory="sarenv_dataset/19"
)

env = loader.load_environment("xlarge")

print("Radius (km):", env.radius_km)
print("Center:", env.center_point)
print("Bounds:", env.bounds)
print("Heatmap shape:", env.heatmap.shape)
print("Heatmap min:", np.min(env.heatmap))
print("Heatmap max:", np.max(env.heatmap))
print("Heatmap total:", np.sum(env.heatmap))
print("HEAT MAP (first 5 rows):", env.heatmap[:5])