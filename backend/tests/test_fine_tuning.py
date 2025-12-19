"""
Unit tests for fine-tuning functionality.

Tests the dataset converter, fine-tuning script, and updated YOLO detector
functionality for railway-specific model training.
"""
import pytest
import tempfile
import json
import yaml
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from dataset_processor.rcvd_converter import RCVDConverter
from fine_tune_model import YOLOFineTuner
from detection.yolo_detector import YOLODetector


class TestRCVDConverter:
    """Test cases for RCVD dataset converter."""

    def test_initialization(self):
        """Test RCVDConverter initialization."""
        converter = RCVDConverter("source_dir", "output_dir")

        assert converter.source_dir == Path("source_dir")
        assert converter.output_dir == Path("output_dir")
        assert converter.class_mapping["person"] == 0
        assert converter.class_mapping["car"] == 1
        assert converter.class_mapping["train"] == 2

    def test_class_mapping(self):
        """Test railway-specific class mapping."""
        converter = RCVDConverter(".", ".")

        # Test primary class names
        assert converter.class_mapping["person"] == 0
        assert converter.class_mapping["car"] == 1
        assert converter.class_mapping["train"] == 2
        assert converter.class_mapping["barrier"] == 3
        assert converter.class_mapping["signal"] == 4
        assert converter.class_mapping["crossing"] == 5

        # Test alternative names
        assert converter.class_mapping["pedestrian"] == 0  # Same as person
        assert converter.class_mapping["vehicle"] == 1     # Same as car
        assert converter.class_mapping["gate"] == 3        # Same as barrier

    def test_setup_output_structure(self):
        """Test dataset structure creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "output"
            converter = RCVDConverter(".", str(output_dir))

            converter.setup_output_structure()

            # Check directories were created
            assert (output_dir / "images" / "train").exists()
            assert (output_dir / "images" / "val").exists()
            assert (output_dir / "images" / "test").exists()
            assert (output_dir / "labels" / "train").exists()
            assert (output_dir / "labels" / "val").exists()
            assert (output_dir / "labels" / "test").exists()

            # Check dataset.yaml was created
            yaml_path = output_dir / "dataset.yaml"
            assert yaml_path.exists()

            with open(yaml_path, 'r') as f:
                config = yaml.safe_load(f)

            assert config["nc"] == 6
            assert len(config["names"]) == 6
            assert "person" in config["names"]

    def test_split_dataset(self):
        """Test dataset splitting functionality."""
        converter = RCVDConverter(".", ".")

        # Create mock image list
        images = [Path(f"image_{i}.jpg") for i in range(100)]

        train, val, test = converter.split_dataset(images, 0.7, 0.2)

        assert len(train) == 70
        assert len(val) == 20
        assert len(test) == 10

        # Check no overlap
        assert len(set(train) & set(val)) == 0
        assert len(set(train) & set(test)) == 0
        assert len(set(val) & set(test)) == 0

    def test_convert_xml_annotation(self):
        """Test XML annotation conversion."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create mock XML annotation
            xml_content = """<?xml version="1.0"?>
<annotation>
    <size>
        <width>640</width>
        <height>480</height>
    </size>
    <object>
        <name>person</name>
        <bndbox>
            <xmin>100</xmin>
            <ymin>50</ymin>
            <xmax>200</xmax>
            <ymax>150</ymax>
        </bndbox>
    </object>
</annotation>"""

            xml_path = temp_path / "test.xml"
            with open(xml_path, 'w') as f:
                f.write(xml_content)

            # Mock image path
            image_path = temp_path / "test.jpg"

            converter = RCVDConverter(".", ".")
            annotations = converter.convert_xml_annotation(xml_path, image_path)

            assert len(annotations) == 1

            # Parse YOLO format: class_id center_x center_y width height
            parts = annotations[0].split()
            assert parts[0] == "0"  # person class

            # Check normalized coordinates
            center_x = float(parts[1])
            center_y = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            assert 0 <= center_x <= 1
            assert 0 <= center_y <= 1
            assert 0 <= width <= 1
            assert 0 <= height <= 1

    def test_convert_json_annotation(self):
        """Test JSON annotation conversion."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create mock JSON annotation (COCO format)
            json_data = {
                "annotations": [
                    {
                        "category_id": 0,
                        "bbox": [100, 50, 100, 100]  # [x, y, width, height]
                    }
                ],
                "categories": [
                    {"id": 0, "name": "person"}
                ]
            }

            json_path = temp_path / "test.json"
            with open(json_path, 'w') as f:
                json.dump(json_data, f)

            # Create mock image for dimensions
            from PIL import Image
            img = Image.new('RGB', (640, 480))
            image_path = temp_path / "test.jpg"
            img.save(image_path)

            converter = RCVDConverter(".", ".")
            annotations = converter.convert_json_annotation(json_path, image_path)

            assert len(annotations) == 1

            # Check YOLO format
            parts = annotations[0].split()
            assert parts[0] == "0"  # person class


class TestYOLOFineTuner:
    """Test cases for YOLO fine-tuning functionality."""

    def test_initialization(self):
        """Test YOLOFineTuner initialization."""
        fine_tuner = YOLOFineTuner()

        assert fine_tuner.base_model_path == Path("yolov8n.pt")
        assert fine_tuner.dataset_path == Path("datasets/rcvd")
        assert fine_tuner.output_dir == Path("models")
        assert "epochs" in fine_tuner.config
        assert fine_tuner.config["epochs"] == 50

    def test_initialization_with_custom_config(self):
        """Test initialization with custom configuration."""
        custom_config = {
            "epochs": 100,
            "batch": 32,
            "lr0": 0.001
        }

        fine_tuner = YOLOFineTuner(config=custom_config)

        assert fine_tuner.config["epochs"] == 100
        assert fine_tuner.config["batch"] == 32
        assert fine_tuner.config["lr0"] == 0.001

    def test_validate_dataset_missing_yaml(self):
        """Test dataset validation with missing yaml file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            fine_tuner = YOLOFineTuner(dataset_path=temp_dir)

            result = fine_tuner.validate_dataset()
            assert result is False

    def test_validate_dataset_valid_structure(self):
        """Test dataset validation with valid structure."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create directory structure
            (temp_path / "images" / "train").mkdir(parents=True)
            (temp_path / "images" / "val").mkdir(parents=True)

            # Create dataset.yaml
            config = {
                "train": str(temp_path / "images" / "train"),
                "val": str(temp_path / "images" / "val"),
                "nc": 6,
                "names": ["person", "car", "train", "barrier", "signal", "crossing"]
            }

            with open(temp_path / "dataset.yaml", 'w') as f:
                yaml.dump(config, f)

            fine_tuner = YOLOFineTuner(dataset_path=str(temp_path))

            result = fine_tuner.validate_dataset()
            assert result is True

    @patch('fine_tune_model.YOLO')
    def test_load_base_model(self, mock_yolo):
        """Test base model loading."""
        mock_model = MagicMock()
        mock_model.task = "detect"
        mock_yolo.return_value = mock_model

        fine_tuner = YOLOFineTuner()
        model = fine_tuner.load_base_model()

        assert model is not None
        mock_yolo.assert_called_once()

    def test_create_production_model(self):
        """Test production model creation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create mock trained model file
            trained_model = temp_path / "trained.pt"
            trained_model.write_text("mock model content")

            fine_tuner = YOLOFineTuner(output_dir=str(temp_path))
            production_path = fine_tuner.create_production_model(
                str(trained_model),
                "test_railway.pt"
            )

            assert Path(production_path).exists()
            assert Path(production_path).name == "test_railway.pt"


class TestYOLODetectorUpdates:
    """Test cases for updated YOLODetector with fine-tuning support."""

    def test_model_path_resolution_no_fine_tuned(self):
        """Test model path resolution when no fine-tuned model exists."""
        detector = YOLODetector("yolov8n.pt")

        # Should fall back to provided path
        assert "yolov8n.pt" in detector.model_path

    @patch('detection.yolo_detector.YOLO')
    def test_model_path_resolution_with_fine_tuned(self, mock_yolo):
        """Test model path resolution when fine-tuned model exists."""
        mock_model = MagicMock()
        mock_model.names = {0: 'person', 1: 'car'}
        mock_yolo.return_value = mock_model

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create mock fine-tuned model
            fine_tuned_path = Path(temp_dir) / "yolov8_railway.pt"
            fine_tuned_path.touch()  # Create empty file

            # Change to temp directory to test relative path resolution
            import os
            original_cwd = os.getcwd()
            try:
                os.chdir(temp_dir)
                detector = YOLODetector("yolov8n.pt")

                # Should detect and use fine-tuned model
                assert "railway" in detector.model_path.lower()
            finally:
                os.chdir(original_cwd)

    def test_get_model_info_base_model(self):
        """Test model info for base model."""
        detector = YOLODetector("yolov8n.pt")
        info = detector.get_model_info()

        assert info["status"] == "loaded"
        assert info["model_type"] == "base_yolo"
        assert info["is_fine_tuned"] is False

    @patch('detection.yolo_detector.YOLO')
    def test_get_model_info_fine_tuned_model(self, mock_yolo):
        """Test model info for fine-tuned model."""
        mock_model = MagicMock()
        mock_model.names = {0: 'person', 1: 'car'}
        mock_yolo.return_value = mock_model

        with patch.object(YOLODetector, '_resolve_model_path') as mock_resolve:
            mock_resolve.return_value = "yolov8_railway.pt"

            detector = YOLODetector()
            info = detector.get_model_info()

            assert info["model_type"] == "fine_tuned_railway"
            assert info["is_fine_tuned"] is True


class TestIntegration:
    """Integration tests for fine-tuning components."""

    def test_converter_to_fine_tuner_pipeline(self):
        """Test complete pipeline from converter to fine-tuner."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Step 1: Setup converter
            converter = RCVDConverter(str(temp_path), str(temp_path / "output"))
            converter.setup_output_structure()

            # Step 2: Validate with fine-tuner
            fine_tuner = YOLOFineTuner(dataset_path=str(temp_path / "output"))

            is_valid = fine_tuner.validate_dataset()
            assert is_valid is True

    @patch('detection.yolo_detector.YOLO')
    def test_model_detection_priority(self, mock_yolo):
        """Test that YOLODetector prioritizes fine-tuned models."""
        mock_model = MagicMock()
        mock_model.names = {0: 'person', 1: 'car'}
        mock_yolo.return_value = mock_model

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            # Create both base and fine-tuned models
            base_model = temp_path / "yolov8n.pt"
            base_model.touch()  # Create empty file

            fine_tuned_model = temp_path / "yolov8_railway.pt"
            fine_tuned_model.touch()  # Create empty file

            import os
            original_cwd = os.getcwd()
            try:
                os.chdir(temp_dir)
                detector = YOLODetector()

                # Should prioritize fine-tuned model
                assert "railway" in detector.model_path.lower()
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])