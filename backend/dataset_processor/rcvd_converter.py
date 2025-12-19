"""
RCVD (Railway Crossing Video Dataset) to YOLO format converter.

This module converts RCVD dataset annotations to YOLO format for training.
RCVD format typically contains bounding box annotations in various formats
that need to be normalized to YOLO's [class_id, center_x, center_y, width, height] format.
"""
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import yaml
from PIL import Image
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)


class RCVDConverter:
    """
    Converter for Railway Crossing Video Dataset to YOLO format.

    Supports multiple annotation formats commonly used in railway datasets:
    - XML (Pascal VOC format)
    - JSON (COCO format)
    - TXT (Custom format)

    Attributes:
        source_dir: Source directory containing RCVD data
        output_dir: Output directory for YOLO format dataset
        class_mapping: Mapping of RCVD classes to YOLO class indices
    """

    def __init__(self, source_dir: str, output_dir: str):
        """
        Initialize RCVD converter.

        Args:
            source_dir: Path to RCVD dataset directory
            output_dir: Path to output YOLO format directory
        """
        self.source_dir = Path(source_dir)
        self.output_dir = Path(output_dir)

        # Railway-specific class mapping for YOLO training
        # Reason: Map railway objects to indices for YOLOv8 training
        self.class_mapping = {
            'person': 0,
            'pedestrian': 0,  # Alternative name for person
            'car': 1,
            'vehicle': 1,     # Generic vehicle
            'train': 2,
            'locomotive': 2,  # Alternative name for train
            'barrier': 3,
            'gate': 3,        # Alternative name for barrier
            'signal': 4,
            'traffic_light': 4,  # Alternative name for signal
            'crossing': 5,
            'railway_crossing': 5,  # Alternative name for crossing
        }

        self.reverse_mapping = {v: k for k, v in self.class_mapping.items() if not any(alt in k for alt in ['pedestrian', 'vehicle', 'locomotive', 'gate', 'traffic_light', 'railway_crossing'])}

        logger.info(f"Initialized RCVD converter: {source_dir} -> {output_dir}")

    def setup_output_structure(self) -> None:
        """
        Create YOLO dataset directory structure.

        Creates:
        - images/train/, images/val/, images/test/
        - labels/train/, labels/val/, labels/test/
        - dataset.yaml configuration file
        """
        logger.info("Setting up YOLO dataset structure")

        # Create directory structure
        dirs = [
            'images/train', 'images/val', 'images/test',
            'labels/train', 'labels/val', 'labels/test'
        ]

        for dir_path in dirs:
            (self.output_dir / dir_path).mkdir(parents=True, exist_ok=True)

        # Create dataset.yaml
        dataset_config = {
            'train': str(self.output_dir / 'images' / 'train'),
            'val': str(self.output_dir / 'images' / 'val'),
            'test': str(self.output_dir / 'images' / 'test'),
            'nc': len(self.reverse_mapping),
            'names': list(self.reverse_mapping.values())
        }

        with open(self.output_dir / 'dataset.yaml', 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)

        logger.info("YOLO dataset structure created")

    def convert_xml_annotation(self, xml_path: Path, image_path: Path) -> List[str]:
        """
        Convert Pascal VOC XML annotation to YOLO format.

        Args:
            xml_path: Path to XML annotation file
            image_path: Path to corresponding image file

        Returns:
            List of YOLO format annotation lines
        """
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            # Get image dimensions
            size = root.find('size')
            img_width = int(size.find('width').text)
            img_height = int(size.find('height').text)

            annotations = []

            for obj in root.findall('object'):
                class_name = obj.find('name').text.lower()
                if class_name not in self.class_mapping:
                    logger.warning(f"Unknown class '{class_name}' in {xml_path}")
                    continue

                class_id = self.class_mapping[class_name]

                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)

                # Convert to YOLO format (normalized center coordinates and dimensions)
                center_x = (xmin + xmax) / 2 / img_width
                center_y = (ymin + ymax) / 2 / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height

                annotations.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")

            return annotations

        except Exception as e:
            logger.error(f"Failed to convert XML annotation {xml_path}: {e}")
            return []

    def convert_json_annotation(self, json_path: Path, image_path: Path) -> List[str]:
        """
        Convert COCO JSON annotation to YOLO format.

        Args:
            json_path: Path to JSON annotation file
            image_path: Path to corresponding image file

        Returns:
            List of YOLO format annotation lines
        """
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)

            # Get image dimensions
            with Image.open(image_path) as img:
                img_width, img_height = img.size

            annotations = []

            # Handle different JSON formats
            if 'annotations' in data:  # COCO format
                for ann in data['annotations']:
                    if 'category_id' in ann and 'bbox' in ann:
                        category_id = ann['category_id']
                        # Map category to class name (this might need adjustment based on actual format)
                        class_name = data.get('categories', [{}])[category_id].get('name', '').lower()

                        if class_name not in self.class_mapping:
                            continue

                        class_id = self.class_mapping[class_name]

                        # COCO bbox format: [x, y, width, height]
                        x, y, w, h = ann['bbox']

                        # Convert to YOLO format
                        center_x = (x + w / 2) / img_width
                        center_y = (y + h / 2) / img_height
                        width = w / img_width
                        height = h / img_height

                        annotations.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")

            return annotations

        except Exception as e:
            logger.error(f"Failed to convert JSON annotation {json_path}: {e}")
            return []

    def convert_txt_annotation(self, txt_path: Path, image_path: Path) -> List[str]:
        """
        Convert custom TXT annotation to YOLO format.

        Args:
            txt_path: Path to TXT annotation file
            image_path: Path to corresponding image file

        Returns:
            List of YOLO format annotation lines
        """
        try:
            with open(txt_path, 'r') as f:
                lines = f.readlines()

            # Get image dimensions
            with Image.open(image_path) as img:
                img_width, img_height = img.size

            annotations = []

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()
                if len(parts) < 5:
                    continue

                # Assume format: class_name x1 y1 x2 y2
                class_name = parts[0].lower()
                if class_name not in self.class_mapping:
                    continue

                class_id = self.class_mapping[class_name]

                try:
                    x1, y1, x2, y2 = map(float, parts[1:5])

                    # Convert to YOLO format
                    center_x = (x1 + x2) / 2 / img_width
                    center_y = (y1 + y2) / 2 / img_height
                    width = (x2 - x1) / img_width
                    height = (y2 - y1) / img_height

                    annotations.append(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}")

                except ValueError:
                    logger.warning(f"Invalid bbox coordinates in {txt_path}: {line}")
                    continue

            return annotations

        except Exception as e:
            logger.error(f"Failed to convert TXT annotation {txt_path}: {e}")
            return []

    def split_dataset(self, images: List[Path], train_ratio: float = 0.7, val_ratio: float = 0.2) -> Tuple[List[Path], List[Path], List[Path]]:
        """
        Split dataset into train/validation/test sets.

        Args:
            images: List of image paths
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set

        Returns:
            Tuple of (train_images, val_images, test_images)
        """
        import random

        # Shuffle images for random split
        images_shuffled = images.copy()
        random.shuffle(images_shuffled)

        total = len(images_shuffled)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)

        train_images = images_shuffled[:train_end]
        val_images = images_shuffled[train_end:val_end]
        test_images = images_shuffled[val_end:]

        logger.info(f"Dataset split: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")

        return train_images, val_images, test_images

    def convert_dataset(self, train_ratio: float = 0.7, val_ratio: float = 0.2) -> Dict[str, Any]:
        """
        Convert complete RCVD dataset to YOLO format.

        Args:
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set

        Returns:
            Dictionary with conversion statistics
        """
        logger.info("Starting RCVD to YOLO conversion")

        # Setup output structure
        self.setup_output_structure()

        # Find all images in source directory
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        images = []

        for ext in image_extensions:
            images.extend(self.source_dir.rglob(f'*{ext}'))
            images.extend(self.source_dir.rglob(f'*{ext.upper()}'))

        if not images:
            logger.warning("No images found in source directory")
            return {"status": "error", "message": "No images found"}

        logger.info(f"Found {len(images)} images")

        # Split dataset
        train_images, val_images, test_images = self.split_dataset(images, train_ratio, val_ratio)

        stats = {
            "total_images": len(images),
            "train_images": len(train_images),
            "val_images": len(val_images),
            "test_images": len(test_images),
            "converted_annotations": 0,
            "skipped_annotations": 0
        }

        # Process each split
        for split_name, split_images in [("train", train_images), ("val", val_images), ("test", test_images)]:
            logger.info(f"Processing {split_name} split: {len(split_images)} images")

            for image_path in split_images:
                # Copy image to appropriate directory
                dest_image_path = self.output_dir / 'images' / split_name / image_path.name
                shutil.copy2(image_path, dest_image_path)

                # Look for corresponding annotation file
                annotation_found = False
                base_name = image_path.stem

                # Try different annotation formats
                for ann_ext, converter in [
                    ('.xml', self.convert_xml_annotation),
                    ('.json', self.convert_json_annotation),
                    ('.txt', self.convert_txt_annotation)
                ]:
                    ann_path = image_path.parent / f"{base_name}{ann_ext}"
                    if ann_path.exists():
                        annotations = converter(ann_path, image_path)
                        if annotations:
                            # Write YOLO format annotation
                            dest_ann_path = self.output_dir / 'labels' / split_name / f"{base_name}.txt"
                            with open(dest_ann_path, 'w') as f:
                                f.write('\n'.join(annotations))

                            stats["converted_annotations"] += 1
                            annotation_found = True
                            break

                if not annotation_found:
                    stats["skipped_annotations"] += 1
                    logger.warning(f"No annotation found for {image_path}")

        # Update dataset.yaml with actual statistics
        dataset_config_path = self.output_dir / 'dataset.yaml'
        with open(dataset_config_path, 'r') as f:
            config = yaml.safe_load(f)

        config['stats'] = stats

        with open(dataset_config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Conversion completed. Stats: {stats}")
        return stats


def main():
    """
    Main function for command-line usage.
    """
    import argparse

    parser = argparse.ArgumentParser(description='Convert RCVD dataset to YOLO format')
    parser.add_argument('source_dir', help='Path to RCVD dataset directory')
    parser.add_argument('output_dir', help='Path to output YOLO dataset directory')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='Validation set ratio')

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    converter = RCVDConverter(args.source_dir, args.output_dir)
    stats = converter.convert_dataset(args.train_ratio, args.val_ratio)

    print(f"Conversion completed: {stats}")


if __name__ == "__main__":
    main()