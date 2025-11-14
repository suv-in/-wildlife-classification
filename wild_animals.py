import os
import xml.etree.ElementTree as ET
import datasets
from pathlib import Path


_DESCRIPTION = """\
Wildlife object detection dataset with 2,476 images containing three animal classes: 
Monkey, Panda, and Wolf. Images are annotated in Pascal VOC format with bounding boxes.
"""

_CITATION = """\
@dataset{wild_animals_2024,
  title={Wild Animals Object Detection Dataset},
  year={2024}
}
"""

_HOMEPAGE = ""

_LICENSE = "CC0-1.0"

_CATEGORIES = ["monkey", "panda", "wolf"]


class WildAnimalsConfig(datasets.BuilderConfig):
    """BuilderConfig for Wild Animals Dataset."""

    def __init__(self, **kwargs):
        super(WildAnimalsConfig, self).__init__(**kwargs)


class WildAnimals(datasets.GeneratorBasedBuilder):
    """Wild Animals Object Detection Dataset."""

    VERSION = datasets.Version("1.0.0")

    BUILDER_CONFIGS = [
        WildAnimalsConfig(
            name="default",
            version=VERSION,
            description="Wild animals object detection dataset",
        ),
    ]

    DEFAULT_CONFIG_NAME = "default"

    def _info(self):
        features = datasets.Features(
            {
                "image_id": datasets.Value("string"),
                "image": datasets.Image(),
                "width": datasets.Value("int32"),
                "height": datasets.Value("int32"),
                "objects": datasets.Sequence(
                    {
                        "id": datasets.Value("int64"),
                        "area": datasets.Value("int64"),
                        "bbox": datasets.Sequence(datasets.Value("float32"), length=4),
                        "category": datasets.ClassLabel(names=_CATEGORIES),
                    }
                ),
            }
        )

        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=features,
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager):
        """Returns SplitGenerators."""
        data_dir = Path(self.config.data_dir) if self.config.data_dir else Path(dl_manager.manual_dir)
        
        image_dir = data_dir / "wild_animals" / "wild_animals" / "image"
        xml_dir = data_dir / "wild_animals" / "wild_animals" / "xml"

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "image_dir": image_dir,
                    "xml_dir": xml_dir,
                    "split": "train",
                },
            ),
        ]

    def _generate_examples(self, image_dir, xml_dir, split):
        """Yields examples."""
        image_dir = Path(image_dir)
        xml_dir = Path(xml_dir)

        # Get all image files
        image_files = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.JPG"))

        for idx, image_path in enumerate(image_files):
            image_id = image_path.stem
            xml_path = xml_dir / f"{image_id}.xml"

            if not xml_path.exists():
                continue

            # Parse XML annotation
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # Get image dimensions
            size = root.find("size")
            width = int(size.find("width").text)
            height = int(size.find("height").text)

            # Parse objects
            objects = []
            for obj_idx, obj in enumerate(root.findall("object")):
                category_name = obj.find("name").text.lower()
                
                # Get bounding box
                bbox_elem = obj.find("bndbox")
                xmin = float(bbox_elem.find("xmin").text)
                ymin = float(bbox_elem.find("ymin").text)
                xmax = float(bbox_elem.find("xmax").text)
                ymax = float(bbox_elem.find("ymax").text)

                # Convert to [x_min, y_min, width, height] format
                bbox_width = xmax - xmin
                bbox_height = ymax - ymin
                area = int(bbox_width * bbox_height)

                objects.append(
                    {
                        "id": obj_idx,
                        "area": area,
                        "bbox": [xmin, ymin, bbox_width, bbox_height],
                        "category": category_name,
                    }
                )

            yield idx, {
                "image_id": image_id,
                "image": str(image_path),
                "width": width,
                "height": height,
                "objects": objects,
            }
