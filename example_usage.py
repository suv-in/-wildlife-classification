"""
Example script demonstrating how to load and use the Wild Animals dataset.
"""

from datasets import load_dataset
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

# Method 1: Load from local directory
dataset = load_dataset(
    "wild_animals.py",
    data_dir=".",  # Current directory
    split="train"
)

print(f"Dataset size: {len(dataset)}")
print(f"Dataset features: {dataset.features}")
print(f"\nFirst example:")
print(dataset[0])

# Method 2: Visualize an example with bounding boxes
def visualize_example(example, save_path=None):
    """Visualize an image with its bounding boxes."""
    
    # Load image
    img = example["image"]
    
    # Create figure
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(img)
    
    # Draw bounding boxes
    colors = {'monkey': 'red', 'panda': 'green', 'wolf': 'blue'}
    
    for obj in example["objects"]:
        category = dataset.features["objects"].feature["category"].int2str(obj["category"])
        bbox = obj["bbox"]  # [x_min, y_min, width, height]
        
        # Create rectangle patch
        rect = patches.Rectangle(
            (bbox[0], bbox[1]),
            bbox[2],
            bbox[3],
            linewidth=2,
            edgecolor=colors.get(category, 'yellow'),
            facecolor='none'
        )
        ax.add_patch(rect)
        
        # Add label
        ax.text(
            bbox[0],
            bbox[1] - 5,
            f"{category}",
            color='white',
            fontsize=10,
            bbox=dict(facecolor=colors.get(category, 'yellow'), alpha=0.7)
        )
    
    ax.axis('off')
    plt.title(f"Image ID: {example['image_id']}")
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.show()

# Visualize first example
print("\nVisualizing first example...")
visualize_example(dataset[0])

# Method 3: Filter by category
def filter_by_category(dataset, category_name):
    """Filter dataset to only include images with specific category."""
    return dataset.filter(
        lambda x: category_name in [
            dataset.features["objects"].feature["category"].int2str(obj["category"]) 
            for obj in x["objects"]
        ]
    )

# Get all images containing pandas
panda_dataset = filter_by_category(dataset, "panda")
print(f"\nImages containing pandas: {len(panda_dataset)}")

# Method 4: Get statistics
def get_dataset_statistics(dataset):
    """Calculate dataset statistics."""
    category_counts = {"monkey": 0, "panda": 0, "wolf": 0}
    total_objects = 0
    
    for example in dataset:
        for obj in example["objects"]:
            category = dataset.features["objects"].feature["category"].int2str(obj["category"])
            category_counts[category] += 1
            total_objects += 1
    
    return {
        "total_images": len(dataset),
        "total_objects": total_objects,
        "objects_per_image": total_objects / len(dataset),
        "category_distribution": category_counts
    }

stats = get_dataset_statistics(dataset)
print("\nDataset Statistics:")
print(f"Total images: {stats['total_images']}")
print(f"Total objects: {stats['total_objects']}")
print(f"Average objects per image: {stats['objects_per_image']:.2f}")
print(f"Category distribution:")
for category, count in stats['category_distribution'].items():
    print(f"  {category}: {count}")

# Method 5: Split dataset for training
train_test_split = dataset.train_test_split(test_size=0.2, seed=42)
train_val_split = train_test_split['train'].train_test_split(test_size=0.125, seed=42)  # 0.125 * 0.8 = 0.1

print(f"\nDataset splits:")
print(f"Train: {len(train_val_split['train'])} images")
print(f"Validation: {len(train_val_split['test'])} images")
print(f"Test: {len(train_test_split['test'])} images")

# Save splits
train_val_split['train'].save_to_disk("data/train")
train_val_split['test'].save_to_disk("data/val")
train_test_split['test'].save_to_disk("data/test")
print("\nSplits saved to data/ directory")
