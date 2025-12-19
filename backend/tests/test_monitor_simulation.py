"""
Unit tests for the monitor_simulation evaluation module.
"""
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from detection.yolo_detector import DetectionResult
from services.tracking import ObjectTracker
from services.safety_rules import Alert, ViolationType, AlertSeverity, SafetyRulesEngine
from simulator.monitor_simulation import (
    DetectionMetrics,
    AlertMetrics,
    PerformanceMetrics,
    EvaluationReport,
    GroundTruth,
    SystemMonitor,
    EvaluationEngine,
    BatchEvaluator,
    create_default_test_scenarios
)


class TestDetectionMetrics:
    """Test DetectionMetrics model."""

    def test_detection_metrics_creation(self):
        """Test DetectionMetrics creation with valid data."""
        metrics = DetectionMetrics(
            precision=0.85,
            recall=0.78,
            f1_score=0.81,
            accuracy=0.82,
            true_positives=85,
            false_positives=15,
            true_negatives=200,
            false_negatives=25
        )

        assert metrics.precision == 0.85
        assert metrics.recall == 0.78
        assert metrics.f1_score == 0.81
        assert metrics.accuracy == 0.82
        assert metrics.true_positives == 85
        assert metrics.false_positives == 15
        assert metrics.true_negatives == 200
        assert metrics.false_negatives == 25

    def test_detection_metrics_validation(self):
        """Test DetectionMetrics validation constraints."""
        # Test invalid precision (> 1.0)
        with pytest.raises(ValueError):
            DetectionMetrics(
                precision=1.5,
                recall=0.8,
                f1_score=0.8,
                accuracy=0.8,
                true_positives=10,
                false_positives=5,
                true_negatives=20,
                false_negatives=3
            )

        # Test negative true_positives
        with pytest.raises(ValueError):
            DetectionMetrics(
                precision=0.8,
                recall=0.8,
                f1_score=0.8,
                accuracy=0.8,
                true_positives=-5,
                false_positives=5,
                true_negatives=20,
                false_negatives=3
            )


class TestAlertMetrics:
    """Test AlertMetrics model."""

    def test_alert_metrics_creation(self):
        """Test AlertMetrics creation with valid data."""
        metrics = AlertMetrics(
            true_positive_rate=0.9,
            false_positive_rate=0.1,
            alert_precision=0.85,
            alert_recall=0.88,
            response_time_ms=45.5,
            total_alerts=20,
            valid_alerts=17,
            false_alerts=3
        )

        assert metrics.true_positive_rate == 0.9
        assert metrics.false_positive_rate == 0.1
        assert metrics.alert_precision == 0.85
        assert metrics.alert_recall == 0.88
        assert metrics.response_time_ms == 45.5
        assert metrics.total_alerts == 20
        assert metrics.valid_alerts == 17
        assert metrics.false_alerts == 3


class TestPerformanceMetrics:
    """Test PerformanceMetrics model."""

    def test_performance_metrics_creation(self):
        """Test PerformanceMetrics creation with valid data."""
        metrics = PerformanceMetrics(
            avg_fps=25.3,
            min_fps=20.1,
            max_fps=30.0,
            avg_processing_latency_ms=35.2,
            max_processing_latency_ms=65.8,
            avg_memory_usage_mb=512.5,
            max_memory_usage_mb=768.2,
            cpu_usage_percent=45.6,
            total_frames_processed=1500
        )

        assert metrics.avg_fps == 25.3
        assert metrics.min_fps == 20.1
        assert metrics.max_fps == 30.0
        assert metrics.avg_processing_latency_ms == 35.2
        assert metrics.max_processing_latency_ms == 65.8
        assert metrics.avg_memory_usage_mb == 512.5
        assert metrics.max_memory_usage_mb == 768.2
        assert metrics.cpu_usage_percent == 45.6
        assert metrics.total_frames_processed == 1500


class TestSystemMonitor:
    """Test SystemMonitor functionality."""

    def test_system_monitor_initialization(self):
        """Test SystemMonitor initialization."""
        monitor = SystemMonitor()

        assert monitor.frame_times == []
        assert monitor.processing_times == []
        assert monitor.memory_readings == []
        assert monitor.cpu_readings == []
        assert monitor.start_time > 0

    def test_record_frame_time(self):
        """Test recording frame times."""
        monitor = SystemMonitor()

        monitor.record_frame_time(0.033)  # ~30 FPS
        monitor.record_frame_time(0.040)  # 25 FPS

        assert len(monitor.frame_times) == 2
        assert monitor.frame_times[0] == 0.033
        assert monitor.frame_times[1] == 0.040

    def test_record_processing_time(self):
        """Test recording processing times."""
        monitor = SystemMonitor()

        monitor.record_processing_time(0.025)
        monitor.record_processing_time(0.030)

        assert len(monitor.processing_times) == 2
        assert monitor.processing_times[0] == 0.025
        assert monitor.processing_times[1] == 0.030

    @patch('psutil.Process')
    def test_record_system_metrics(self, mock_process_class):
        """Test recording system metrics."""
        # Mock psutil.Process
        mock_process = Mock()
        mock_process.memory_info.return_value.rss = 536870912  # 512 MB in bytes
        mock_process.cpu_percent.return_value = 25.5
        mock_process_class.return_value = mock_process

        monitor = SystemMonitor()
        monitor.record_system_metrics()

        assert len(monitor.memory_readings) == 1
        assert len(monitor.cpu_readings) == 1
        assert monitor.memory_readings[0] == 512.0  # 512 MB
        assert monitor.cpu_readings[0] == 25.5

    def test_get_performance_metrics_empty(self):
        """Test getting performance metrics with no data."""
        monitor = SystemMonitor()
        metrics = monitor.get_performance_metrics()

        assert metrics.avg_fps == 0.0
        assert metrics.min_fps == 0.0
        assert metrics.max_fps == 0.0
        assert metrics.total_frames_processed == 0

    def test_get_performance_metrics_with_data(self):
        """Test getting performance metrics with recorded data."""
        monitor = SystemMonitor()

        # Record some frame times (30 FPS and 25 FPS)
        monitor.record_frame_time(0.033)
        monitor.record_frame_time(0.040)

        # Record processing times
        monitor.record_processing_time(0.020)
        monitor.record_processing_time(0.025)

        # Record system metrics
        monitor.memory_readings = [500.0, 520.0]
        monitor.cpu_readings = [20.0, 25.0]

        metrics = monitor.get_performance_metrics()

        assert metrics.total_frames_processed == 2
        assert 27.0 < metrics.avg_fps < 28.0  # Average of ~30 and 25 FPS
        assert metrics.min_fps == 25.0
        assert metrics.max_fps > 30.0
        assert metrics.avg_processing_latency_ms == 22.5  # (20 + 25) / 2
        assert metrics.max_processing_latency_ms == 25.0
        assert metrics.avg_memory_usage_mb == 510.0
        assert metrics.max_memory_usage_mb == 520.0
        assert metrics.cpu_usage_percent == 22.5


class TestEvaluationEngine:
    """Test EvaluationEngine functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.mock_detector = Mock()
        self.mock_tracker = Mock()
        self.mock_safety_engine = Mock()

        self.engine = EvaluationEngine(
            self.mock_detector,
            self.mock_tracker,
            self.mock_safety_engine
        )

    def test_evaluation_engine_initialization(self):
        """Test EvaluationEngine initialization."""
        assert self.engine.detector == self.mock_detector
        assert self.engine.tracker == self.mock_tracker
        assert self.engine.safety_engine == self.mock_safety_engine
        assert isinstance(self.engine.monitor, SystemMonitor)

    def test_calculate_detection_metrics_perfect_match(self):
        """Test detection metrics calculation with perfect matches."""
        predicted = [
            DetectionResult(
                class_id=0,
                class_name="person",
                confidence=0.9,
                bbox=[100.0, 100.0, 50.0, 100.0],
                center_point=[125.0, 150.0]
            )
        ]

        ground_truth = [
            DetectionResult(
                class_id=0,
                class_name="person",
                confidence=1.0,
                bbox=[105.0, 105.0, 45.0, 95.0],  # Slightly different but overlapping
                center_point=[127.5, 152.5]
            )
        ]

        metrics = self.engine.calculate_detection_metrics(predicted, ground_truth)

        assert metrics.true_positives == 1
        assert metrics.false_positives == 0
        assert metrics.false_negatives == 0
        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.f1_score == 1.0

    def test_calculate_detection_metrics_no_match(self):
        """Test detection metrics calculation with no matches."""
        predicted = [
            DetectionResult(
                class_id=0,
                class_name="person",
                confidence=0.9,
                bbox=[100.0, 100.0, 50.0, 100.0],
                center_point=[125.0, 150.0]
            )
        ]

        ground_truth = [
            DetectionResult(
                class_id=0,
                class_name="person",
                confidence=1.0,
                bbox=[300.0, 300.0, 50.0, 100.0],  # Far away, no overlap
                center_point=[325.0, 350.0]
            )
        ]

        metrics = self.engine.calculate_detection_metrics(predicted, ground_truth)

        assert metrics.true_positives == 0
        assert metrics.false_positives == 1
        assert metrics.false_negatives == 1
        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.f1_score == 0.0

    def test_calculate_alert_metrics(self):
        """Test alert metrics calculation."""
        generated_alerts = [
            Alert(
                alert_id="alert_1",
                violation_type=ViolationType.BARRIER_VIOLATION,
                severity=AlertSeverity.HIGH,
                track_id="track_1",
                object_class="person",
                position=[100.0, 200.0],
                timestamp=datetime.now(),
                description="Person crossed barrier",
                is_active=True
            )
        ]

        expected_alerts = ["barrier_violation"]
        response_times = [45.5, 52.3]

        metrics = self.engine.calculate_alert_metrics(
            generated_alerts, expected_alerts, response_times
        )

        assert metrics.total_alerts == 1
        assert metrics.valid_alerts == 1
        assert metrics.false_alerts == 0
        assert metrics.true_positive_rate == 1.0
        assert metrics.false_positive_rate == 0.0
        assert metrics.alert_precision == 1.0
        assert metrics.alert_recall == 1.0
        assert metrics.response_time_ms == (45.5 + 52.3) / 2

    def test_evaluate_scenario(self):
        """Test scenario evaluation."""
        # Create mock ground truth data
        ground_truth = [
            GroundTruth(
                frame_number=1,
                timestamp=datetime.now(),
                objects=[
                    DetectionResult(
                        class_id=0,
                        class_name="person",
                        confidence=0.9,
                        bbox=[100.0, 100.0, 50.0, 100.0],
                        center_point=[125.0, 150.0]
                    )
                ],
                expected_alerts=["barrier_violation"],
                barrier_state="down"
            )
        ]

        config = {"test_config": "value"}

        # Run evaluation without mocking time for simplicity
        report = self.engine.evaluate_scenario("test_scenario", ground_truth, config)

        assert report.test_name == "test_scenario"
        assert isinstance(report.timestamp, datetime)
        assert report.duration_seconds >= 0
        assert isinstance(report.detection_metrics, DetectionMetrics)
        assert isinstance(report.alert_metrics, AlertMetrics)
        assert isinstance(report.performance_metrics, PerformanceMetrics)
        assert report.configuration == config
        assert "test_scenario" in report.summary


class TestBatchEvaluator:
    """Test BatchEvaluator functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        mock_detector = Mock()
        mock_tracker = Mock()
        mock_safety_engine = Mock()

        self.engine = EvaluationEngine(mock_detector, mock_tracker, mock_safety_engine)
        self.batch_evaluator = BatchEvaluator(self.engine)

    def test_batch_evaluator_initialization(self):
        """Test BatchEvaluator initialization."""
        assert self.batch_evaluator.evaluation_engine == self.engine
        assert self.batch_evaluator.reports == []

    def test_generate_mock_ground_truth(self):
        """Test mock ground truth generation."""
        scenario_config = {
            "num_frames": 10,  # Smaller for faster testing
            "has_violations": True
        }

        ground_truth = self.batch_evaluator._generate_mock_ground_truth(scenario_config)

        assert len(ground_truth) == 10
        assert all(isinstance(gt, GroundTruth) for gt in ground_truth)
        assert all(len(gt.objects) > 0 for gt in ground_truth)

        # Check that violations are present in later frames (after frame 5 for 10 frame test)
        later_frames = ground_truth[5:]
        assert any(len(gt.expected_alerts) > 0 for gt in later_frames)

    def test_run_batch_evaluation(self):
        """Test running batch evaluation."""
        test_scenarios = {
            "scenario_1": {"num_frames": 5, "has_violations": False},  # Smaller for faster testing
            "scenario_2": {"num_frames": 5, "has_violations": True}
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)

            # Run batch evaluation without time mocking
            reports = self.batch_evaluator.run_batch_evaluation(
                test_scenarios, output_dir
            )

            assert len(reports) == 2
            assert all(isinstance(report, EvaluationReport) for report in reports)

            # Check that individual report files were created
            assert (output_dir / "scenario_1_report.json").exists()
            assert (output_dir / "scenario_2_report.json").exists()

            # Check that aggregate report was created
            assert (output_dir / "aggregate_evaluation_report.json").exists()

            # Verify aggregate report content
            with open(output_dir / "aggregate_evaluation_report.json") as f:
                aggregate_data = json.load(f)

            assert aggregate_data["summary"]["total_scenarios"] == 2
            assert "avg_detection_f1" in aggregate_data["summary"]
            assert len(aggregate_data["individual_reports"]) == 2

    def test_save_aggregate_report(self):
        """Test saving aggregate report."""
        # Set up some mock reports
        self.batch_evaluator.reports = [
            EvaluationReport(
                test_name="test1",
                timestamp=datetime.now(),
                duration_seconds=10.0,
                detection_metrics=DetectionMetrics(
                    precision=0.8, recall=0.75, f1_score=0.77, accuracy=0.8,
                    true_positives=8, false_positives=2, true_negatives=15, false_negatives=3
                ),
                alert_metrics=AlertMetrics(
                    true_positive_rate=0.9, false_positive_rate=0.1,
                    alert_precision=0.85, alert_recall=0.88, response_time_ms=45.0,
                    total_alerts=10, valid_alerts=8, false_alerts=2
                ),
                performance_metrics=PerformanceMetrics(
                    avg_fps=25.0, min_fps=20.0, max_fps=30.0,
                    avg_processing_latency_ms=40.0, max_processing_latency_ms=60.0,
                    avg_memory_usage_mb=500.0, max_memory_usage_mb=600.0,
                    cpu_usage_percent=30.0, total_frames_processed=250
                ),
                configuration={"test": "config"},
                summary="Test summary"
            )
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            self.batch_evaluator._save_aggregate_report(output_dir)

            assert (output_dir / "aggregate_evaluation_report.json").exists()

            with open(output_dir / "aggregate_evaluation_report.json") as f:
                data = json.load(f)

            assert data["summary"]["total_scenarios"] == 1
            assert data["summary"]["avg_detection_f1"] == 0.77
            assert len(data["individual_reports"]) == 1


class TestDefaultTestScenarios:
    """Test default test scenarios creation."""

    def test_create_default_test_scenarios(self):
        """Test creation of default test scenarios."""
        scenarios = create_default_test_scenarios()

        assert isinstance(scenarios, dict)
        assert len(scenarios) > 0

        # Check that all scenarios have required fields
        for scenario_name, scenario_config in scenarios.items():
            assert isinstance(scenario_name, str)
            assert isinstance(scenario_config, dict)
            assert "description" in scenario_config
            assert "num_frames" in scenario_config
            assert "has_violations" in scenario_config
            assert "object_count" in scenario_config
            assert "duration" in scenario_config

        # Check specific scenarios
        assert "normal_crossing" in scenarios
        assert "barrier_violation" in scenarios
        assert scenarios["normal_crossing"]["has_violations"] is False
        assert scenarios["barrier_violation"]["has_violations"] is True


class TestGroundTruth:
    """Test GroundTruth dataclass."""

    def test_ground_truth_creation(self):
        """Test GroundTruth creation."""
        detection = DetectionResult(
            class_id=0,
            class_name="person",
            confidence=0.9,
            bbox=[100.0, 100.0, 50.0, 100.0],
            center_point=[125.0, 150.0]
        )

        gt = GroundTruth(
            frame_number=1,
            timestamp=datetime.now(),
            objects=[detection],
            expected_alerts=["barrier_violation"],
            barrier_state="down"
        )

        assert gt.frame_number == 1
        assert isinstance(gt.timestamp, datetime)
        assert len(gt.objects) == 1
        assert gt.objects[0] == detection
        assert gt.expected_alerts == ["barrier_violation"]
        assert gt.barrier_state == "down"


if __name__ == "__main__":
    pytest.main([__file__])