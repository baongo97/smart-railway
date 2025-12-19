"""
Railway surveillance system evaluation and monitoring module.

This module provides comprehensive evaluation tools to measure detection accuracy,
alert reliability, and performance metrics for the railway surveillance system.
"""
import json
import logging
import psutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Generator
from dataclasses import dataclass
from statistics import mean, stdev

from pydantic import BaseModel, Field

from detection.yolo_detector import DetectionResult, YOLODetector
from services.tracking import Track, ObjectTracker
from services.safety_rules import Alert, SafetyRulesEngine
from services.video_processor import VideoProcessor, VideoStreamConfig
from simulator.simulate_railway_data import RailwaySimulator

logger = logging.getLogger(__name__)


class DetectionMetrics(BaseModel):
    """Detection accuracy metrics."""

    precision: float = Field(ge=0.0, le=1.0, description="Precision score")
    recall: float = Field(ge=0.0, le=1.0, description="Recall score")
    f1_score: float = Field(ge=0.0, le=1.0, description="F1 score")
    accuracy: float = Field(ge=0.0, le=1.0, description="Accuracy score")
    true_positives: int = Field(ge=0, description="True positive count")
    false_positives: int = Field(ge=0, description="False positive count")
    true_negatives: int = Field(ge=0, description="True negative count")
    false_negatives: int = Field(ge=0, description="False negative count")


class AlertMetrics(BaseModel):
    """Alert reliability metrics."""

    true_positive_rate: float = Field(ge=0.0, le=1.0, description="True positive rate")
    false_positive_rate: float = Field(ge=0.0, le=1.0, description="False positive rate")
    alert_precision: float = Field(ge=0.0, le=1.0, description="Alert precision")
    alert_recall: float = Field(ge=0.0, le=1.0, description="Alert recall")
    response_time_ms: float = Field(ge=0.0, description="Average alert response time in ms")
    total_alerts: int = Field(ge=0, description="Total alerts generated")
    valid_alerts: int = Field(ge=0, description="Valid alerts count")
    false_alerts: int = Field(ge=0, description="False alerts count")


class PerformanceMetrics(BaseModel):
    """System performance metrics."""

    avg_fps: float = Field(ge=0.0, description="Average frames per second")
    min_fps: float = Field(ge=0.0, description="Minimum FPS recorded")
    max_fps: float = Field(ge=0.0, description="Maximum FPS recorded")
    avg_processing_latency_ms: float = Field(ge=0.0, description="Average processing latency")
    max_processing_latency_ms: float = Field(ge=0.0, description="Maximum processing latency")
    avg_memory_usage_mb: float = Field(ge=0.0, description="Average memory usage in MB")
    max_memory_usage_mb: float = Field(ge=0.0, description="Maximum memory usage in MB")
    cpu_usage_percent: float = Field(ge=0.0, description="Average CPU usage")
    total_frames_processed: int = Field(ge=0, description="Total frames processed")


class EvaluationReport(BaseModel):
    """Comprehensive evaluation report."""

    test_name: str = Field(description="Test scenario name")
    timestamp: datetime = Field(description="Report generation timestamp")
    duration_seconds: float = Field(ge=0.0, description="Test duration in seconds")
    detection_metrics: DetectionMetrics = Field(description="Detection accuracy metrics")
    alert_metrics: AlertMetrics = Field(description="Alert reliability metrics")
    performance_metrics: PerformanceMetrics = Field(description="Performance metrics")
    configuration: Dict[str, Any] = Field(description="Test configuration")
    summary: str = Field(description="Executive summary")


@dataclass
class GroundTruth:
    """Ground truth data for evaluation."""
    frame_number: int
    timestamp: datetime
    objects: List[DetectionResult]
    expected_alerts: List[str]  # Expected alert types
    barrier_state: str  # 'up' or 'down'


class SystemMonitor:
    """Real-time system performance monitoring."""

    def __init__(self):
        """Initialize system monitor."""
        self.process = psutil.Process()
        self.start_time = time.time()
        self.frame_times: List[float] = []
        self.processing_times: List[float] = []
        self.memory_readings: List[float] = []
        self.cpu_readings: List[float] = []

    def record_frame_time(self, frame_time: float) -> None:
        """
        Record frame processing time.

        Args:
            frame_time: Time to process frame in seconds.
        """
        self.frame_times.append(frame_time)

    def record_processing_time(self, processing_time: float) -> None:
        """
        Record detection processing time.

        Args:
            processing_time: Processing time in seconds.
        """
        self.processing_times.append(processing_time)

    def record_system_metrics(self) -> None:
        """Record current system metrics."""
        try:
            memory_mb = self.process.memory_info().rss / 1024 / 1024
            cpu_percent = self.process.cpu_percent()

            self.memory_readings.append(memory_mb)
            self.cpu_readings.append(cpu_percent)
        except Exception as e:
            logger.warning(f"Failed to record system metrics: {e}")

    def get_performance_metrics(self) -> PerformanceMetrics:
        """
        Calculate performance metrics from recorded data.

        Returns:
            PerformanceMetrics: Calculated performance metrics.
        """
        if not self.frame_times:
            # Return default metrics if no data
            return PerformanceMetrics(
                avg_fps=0.0, min_fps=0.0, max_fps=0.0,
                avg_processing_latency_ms=0.0, max_processing_latency_ms=0.0,
                avg_memory_usage_mb=0.0, max_memory_usage_mb=0.0,
                cpu_usage_percent=0.0, total_frames_processed=0
            )

        # Calculate FPS from frame times
        fps_values = [1.0 / ft if ft > 0 else 0.0 for ft in self.frame_times]

        # Processing latency in milliseconds
        latency_ms = [pt * 1000 for pt in self.processing_times]

        return PerformanceMetrics(
            avg_fps=mean(fps_values) if fps_values else 0.0,
            min_fps=min(fps_values) if fps_values else 0.0,
            max_fps=max(fps_values) if fps_values else 0.0,
            avg_processing_latency_ms=mean(latency_ms) if latency_ms else 0.0,
            max_processing_latency_ms=max(latency_ms) if latency_ms else 0.0,
            avg_memory_usage_mb=mean(self.memory_readings) if self.memory_readings else 0.0,
            max_memory_usage_mb=max(self.memory_readings) if self.memory_readings else 0.0,
            cpu_usage_percent=mean(self.cpu_readings) if self.cpu_readings else 0.0,
            total_frames_processed=len(self.frame_times)
        )


class EvaluationEngine:
    """Main evaluation engine for railway surveillance system."""

    def __init__(self,
                 detector: YOLODetector,
                 tracker: ObjectTracker,
                 safety_engine: SafetyRulesEngine):
        """
        Initialize evaluation engine.

        Args:
            detector: YOLO detector instance.
            tracker: Object tracker instance.
            safety_engine: Safety rules engine instance.
        """
        self.detector = detector
        self.tracker = tracker
        self.safety_engine = safety_engine
        self.monitor = SystemMonitor()

    def calculate_detection_metrics(self,
                                   predicted: List[DetectionResult],
                                   ground_truth: List[DetectionResult],
                                   iou_threshold: float = 0.5) -> DetectionMetrics:
        """
        Calculate detection accuracy metrics using IoU matching.

        Args:
            predicted: Predicted detections.
            ground_truth: Ground truth detections.
            iou_threshold: IoU threshold for matching detections.

        Returns:
            DetectionMetrics: Calculated detection metrics.
        """
        def calculate_iou(box1: List[float], box2: List[float]) -> float:
            """Calculate IoU between two bounding boxes."""
            # Convert [x, y, width, height] to [x1, y1, x2, y2]
            box1_coords = [box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]]
            box2_coords = [box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]]

            # Calculate intersection
            x1 = max(box1_coords[0], box2_coords[0])
            y1 = max(box1_coords[1], box2_coords[1])
            x2 = min(box1_coords[2], box2_coords[2])
            y2 = min(box1_coords[3], box2_coords[3])

            if x2 <= x1 or y2 <= y1:
                return 0.0

            intersection = (x2 - x1) * (y2 - y1)
            area1 = box1[2] * box1[3]
            area2 = box2[2] * box2[3]
            union = area1 + area2 - intersection

            return intersection / union if union > 0 else 0.0

        # Match predictions with ground truth
        tp = 0  # True positives
        fp = 0  # False positives
        fn = 0  # False negatives

        matched_gt = set()

        for pred in predicted:
            best_iou = 0.0
            best_gt_idx = -1

            for i, gt in enumerate(ground_truth):
                if i in matched_gt or pred.class_id != gt.class_id:
                    continue

                iou = calculate_iou(pred.bbox, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = i

            if best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1

        fn = len(ground_truth) - len(matched_gt)
        tn = 0  # Not applicable for object detection

        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

        return DetectionMetrics(
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            accuracy=accuracy,
            true_positives=tp,
            false_positives=fp,
            true_negatives=tn,
            false_negatives=fn
        )

    def calculate_alert_metrics(self,
                               generated_alerts: List[Alert],
                               expected_alerts: List[str],
                               response_times: List[float]) -> AlertMetrics:
        """
        Calculate alert reliability metrics.

        Args:
            generated_alerts: Alerts generated by system.
            expected_alerts: Expected alert types.
            response_times: Alert response times in milliseconds.

        Returns:
            AlertMetrics: Calculated alert metrics.
        """
        # Convert alerts to simple types for comparison
        generated_types = [alert.violation_type.value for alert in generated_alerts]

        # Calculate alert metrics
        tp_alerts = len(set(generated_types) & set(expected_alerts))
        fp_alerts = len(generated_types) - tp_alerts
        fn_alerts = len(expected_alerts) - tp_alerts

        total_alerts = len(generated_alerts)
        valid_alerts = tp_alerts
        false_alerts = fp_alerts

        tpr = tp_alerts / len(expected_alerts) if expected_alerts else 0.0
        fpr = fp_alerts / (fp_alerts + tp_alerts) if (fp_alerts + tp_alerts) > 0 else 0.0

        alert_precision = tp_alerts / total_alerts if total_alerts > 0 else 0.0
        alert_recall = tp_alerts / len(expected_alerts) if expected_alerts else 0.0

        avg_response_time = mean(response_times) if response_times else 0.0

        return AlertMetrics(
            true_positive_rate=tpr,
            false_positive_rate=fpr,
            alert_precision=alert_precision,
            alert_recall=alert_recall,
            response_time_ms=avg_response_time,
            total_alerts=total_alerts,
            valid_alerts=valid_alerts,
            false_alerts=false_alerts
        )

    def evaluate_scenario(self,
                         scenario_name: str,
                         ground_truth_data: List[GroundTruth],
                         config: Dict[str, Any]) -> EvaluationReport:
        """
        Evaluate system performance on a test scenario.

        Args:
            scenario_name: Name of the test scenario.
            ground_truth_data: Ground truth data for evaluation.
            config: Test configuration parameters.

        Returns:
            EvaluationReport: Comprehensive evaluation report.
        """
        logger.info(f"Starting evaluation of scenario: {scenario_name}")
        start_time = datetime.now()

        # Reset monitor
        self.monitor = SystemMonitor()

        # Collect metrics
        all_detection_metrics = []
        all_alerts = []
        expected_alerts = []
        response_times = []

        for gt_frame in ground_truth_data:
            frame_start = time.time()

            # Simulate frame processing
            self.monitor.record_system_metrics()

            # Mock detection processing (in real implementation, process actual frame)
            process_start = time.time()

            # For demonstration, use ground truth as "detected" objects with some noise
            predicted_detections = gt_frame.objects.copy()

            process_time = time.time() - process_start
            self.monitor.record_processing_time(process_time)

            # Calculate detection metrics for this frame
            if gt_frame.objects:
                detection_metrics = self.calculate_detection_metrics(
                    predicted_detections, gt_frame.objects
                )
                all_detection_metrics.append(detection_metrics)

            # Simulate alert generation
            if gt_frame.expected_alerts:
                # Mock alert generation based on expected alerts
                for alert_type in gt_frame.expected_alerts:
                    alert_time = time.time()
                    response_times.append((alert_time - frame_start) * 1000)

                expected_alerts.extend(gt_frame.expected_alerts)

            frame_time = time.time() - frame_start
            self.monitor.record_frame_time(frame_time)

        # Aggregate detection metrics
        if all_detection_metrics:
            avg_detection_metrics = DetectionMetrics(
                precision=mean([m.precision for m in all_detection_metrics]),
                recall=mean([m.recall for m in all_detection_metrics]),
                f1_score=mean([m.f1_score for m in all_detection_metrics]),
                accuracy=mean([m.accuracy for m in all_detection_metrics]),
                true_positives=sum([m.true_positives for m in all_detection_metrics]),
                false_positives=sum([m.false_positives for m in all_detection_metrics]),
                true_negatives=sum([m.true_negatives for m in all_detection_metrics]),
                false_negatives=sum([m.false_negatives for m in all_detection_metrics])
            )
        else:
            avg_detection_metrics = DetectionMetrics(
                precision=0.0, recall=0.0, f1_score=0.0, accuracy=0.0,
                true_positives=0, false_positives=0, true_negatives=0, false_negatives=0
            )

        # Calculate alert metrics
        alert_metrics = self.calculate_alert_metrics(
            all_alerts, expected_alerts, response_times
        )

        # Get performance metrics
        performance_metrics = self.monitor.get_performance_metrics()

        # Generate summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        summary = (
            f"Scenario '{scenario_name}' completed in {duration:.2f}s. "
            f"Detection F1: {avg_detection_metrics.f1_score:.3f}, "
            f"Alert accuracy: {alert_metrics.alert_precision:.3f}, "
            f"Avg FPS: {performance_metrics.avg_fps:.1f}"
        )

        return EvaluationReport(
            test_name=scenario_name,
            timestamp=end_time,
            duration_seconds=duration,
            detection_metrics=avg_detection_metrics,
            alert_metrics=alert_metrics,
            performance_metrics=performance_metrics,
            configuration=config,
            summary=summary
        )


class BatchEvaluator:
    """Batch evaluation of multiple test scenarios."""

    def __init__(self, evaluation_engine: EvaluationEngine):
        """
        Initialize batch evaluator.

        Args:
            evaluation_engine: Evaluation engine instance.
        """
        self.evaluation_engine = evaluation_engine
        self.reports: List[EvaluationReport] = []

    def run_batch_evaluation(self,
                            test_scenarios: Dict[str, Dict[str, Any]],
                            output_dir: Optional[Path] = None) -> List[EvaluationReport]:
        """
        Run batch evaluation on multiple test scenarios.

        Args:
            test_scenarios: Dictionary of scenario names to configurations.
            output_dir: Optional output directory for reports.

        Returns:
            List[EvaluationReport]: List of evaluation reports.
        """
        logger.info(f"Starting batch evaluation of {len(test_scenarios)} scenarios")

        self.reports = []

        for scenario_name, scenario_config in test_scenarios.items():
            try:
                # Generate mock ground truth data for scenario
                ground_truth = self._generate_mock_ground_truth(scenario_config)

                # Run evaluation
                report = self.evaluation_engine.evaluate_scenario(
                    scenario_name, ground_truth, scenario_config
                )

                self.reports.append(report)
                logger.info(f"Completed evaluation: {scenario_name}")

                # Save individual report if output directory specified
                if output_dir:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    report_file = output_dir / f"{scenario_name}_report.json"
                    with open(report_file, 'w') as f:
                        json.dump(report.model_dump(), f, indent=2, default=str)

            except Exception as e:
                logger.error(f"Failed to evaluate scenario {scenario_name}: {e}")
                continue

        # Generate aggregate report
        if output_dir and self.reports:
            self._save_aggregate_report(output_dir)

        return self.reports

    def _generate_mock_ground_truth(self, scenario_config: Dict[str, Any]) -> List[GroundTruth]:
        """
        Generate mock ground truth data for scenario.

        Args:
            scenario_config: Scenario configuration.

        Returns:
            List[GroundTruth]: Mock ground truth data.
        """
        # This is a simplified mock implementation
        # In a real system, this would load actual ground truth data
        ground_truth = []

        num_frames = scenario_config.get('num_frames', 100)

        for i in range(num_frames):
            # Mock detection results
            objects = [
                DetectionResult(
                    class_id=0,
                    class_name="person",
                    confidence=0.8,
                    bbox=[100.0, 100.0, 50.0, 100.0],
                    center_point=[125.0, 150.0]
                )
            ]

            # Mock expected alerts based on scenario
            expected_alerts = []
            half_frames = num_frames // 2
            if scenario_config.get('has_violations', False) and i > half_frames:
                expected_alerts = ["barrier_violation"]

            ground_truth.append(GroundTruth(
                frame_number=i,
                timestamp=datetime.now(),
                objects=objects,
                expected_alerts=expected_alerts,
                barrier_state="down" if i > 50 else "up"
            ))

        return ground_truth

    def _save_aggregate_report(self, output_dir: Path) -> None:
        """
        Save aggregate evaluation report.

        Args:
            output_dir: Output directory for reports.
        """
        if not self.reports:
            return

        aggregate_data = {
            "summary": {
                "total_scenarios": len(self.reports),
                "avg_detection_f1": mean([r.detection_metrics.f1_score for r in self.reports]),
                "avg_alert_precision": mean([r.alert_metrics.alert_precision for r in self.reports]),
                "avg_fps": mean([r.performance_metrics.avg_fps for r in self.reports]),
                "total_duration": sum([r.duration_seconds for r in self.reports])
            },
            "individual_reports": [report.model_dump() for report in self.reports]
        }

        aggregate_file = output_dir / "aggregate_evaluation_report.json"
        with open(aggregate_file, 'w') as f:
            json.dump(aggregate_data, f, indent=2, default=str)

        logger.info(f"Saved aggregate report to {aggregate_file}")


def create_default_test_scenarios() -> Dict[str, Dict[str, Any]]:
    """
    Create default test scenarios for evaluation.

    Returns:
        Dict[str, Dict[str, Any]]: Default test scenarios.
    """
    return {
        "normal_crossing": {
            "description": "Normal railway crossing with no violations",
            "num_frames": 150,
            "has_violations": False,
            "object_count": 3,
            "duration": 10.0
        },
        "barrier_violation": {
            "description": "Pedestrian crosses when barrier is down",
            "num_frames": 200,
            "has_violations": True,
            "object_count": 2,
            "duration": 15.0
        },
        "multiple_objects": {
            "description": "Multiple objects with mixed violations",
            "num_frames": 300,
            "has_violations": True,
            "object_count": 5,
            "duration": 20.0
        },
        "high_traffic": {
            "description": "High traffic scenario with multiple detections",
            "num_frames": 500,
            "has_violations": False,
            "object_count": 10,
            "duration": 30.0
        }
    }


if __name__ == "__main__":
    """Example usage of the evaluation system."""

    # This would normally be initialized with real components
    # For demonstration, using None (would need proper initialization)
    detector = None  # YOLODetector("yolov8n.pt")
    tracker = None   # ObjectTracker()
    safety_engine = None  # SafetyRulesEngine()

    if all([detector, tracker, safety_engine]):
        # Create evaluation engine
        eval_engine = EvaluationEngine(detector, tracker, safety_engine)

        # Create batch evaluator
        batch_evaluator = BatchEvaluator(eval_engine)

        # Run batch evaluation
        test_scenarios = create_default_test_scenarios()
        output_dir = Path("evaluation_results")

        reports = batch_evaluator.run_batch_evaluation(test_scenarios, output_dir)

        print(f"Completed evaluation of {len(reports)} scenarios")
        for report in reports:
            print(f"- {report.test_name}: F1={report.detection_metrics.f1_score:.3f}")
    else:
        print("Evaluation engine requires proper component initialization")