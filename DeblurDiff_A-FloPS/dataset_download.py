import kagglehub

# Download latest version
path = kagglehub.dataset_download("jishnuparayilshibu/a-curated-list-of-image-deblurring-datasets")

print("Path to dataset files:", path)