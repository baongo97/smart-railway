#!/usr/bin/env python3
"""
Performance benchmarking script for railway surveillance system.

This script runs comprehensive benchmarks to evaluate system performance
across different scenarios and generates detailed performance reports.
"""
import sys
import os
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

import json
import logging
import time
from datetime import datetime
from typing import Dict, Any

from detection.yolo_detector import YOLODetector
from services.tracking import ObjectTracker
from services.safety_rules import SafetyRulesEngine
from config.settings import Settings
from simulator.monitor_simulation import (
    EvaluationEngine,
    BatchEvaluator,
    create_default_test_scenarios
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_benchmark_scenarios() -> Dict[str, Dict[str, Any]]:
    """
    Create comprehensive benchmark scenarios for performance testing.

    Returns:
        Dict[str, Dict[str, Any]]: Benchmark test scenarios.
    """
    return {
        "short_normal": {
            "description": "Short normal crossing (baseline performance)",
            "num_frames": 100,
            "has_violations": False,
            "object_count": 2,
            "duration": 5.0,
            "complexity": "low"
        },
        "medium_normal": {
            "description": "Medium duration normal crossing",
            "num_frames": 300,
            "has_violations": False,
            "object_count": 4,
            "duration": 15.0,
            "complexity": "medium"
        },
        "long_normal": {
            "description": "Long duration normal crossing",
            "num_frames": 600,
            "has_violations": False,
            "object_count": 3,
            "duration": 30.0,
            "complexity": "medium"
        },
        "short_violation": {
            "description": "Short crossing with violations",
            "num_frames": 150,
            "has_violations": True,
            "object_count": 3,
            "duration": 8.0,
            "complexity": "medium"
        },
        "medium_violation": {
            "description": "Medium crossing with multiple violations",
            "num_frames": 400,
            "has_violations": True,
            "object_count": 5,
            "duration": 20.0,
            "complexity": "high"
        },
        "high_traffic_normal": {
            "description": "High traffic normal crossing",
            "num_frames": 500,
            "has_violations": False,
            "object_count": 8,
            "duration": 25.0,
            "complexity": "high"
        },
        "high_traffic_violation": {
            "description": "High traffic with violations",
            "num_frames": 600,
            "has_violations": True,
            "object_count": 10,
            "duration": 30.0,
            "complexity": "very_high"
        },
        "stress_test": {
            "description": "Stress test with maximum load",
            "num_frames": 1000,
            "has_violations": True,
            "object_count": 15,
            "duration": 50.0,
            "complexity": "maximum"
        }
    }


def run_system_initialization_benchmark() -> Dict[str, float]:
    """
    Benchmark system initialization times.

    Returns:
        Dict[str, float]: Initialization timing results.
    """
    logger.info("Running system initialization benchmark...")

    results = {}

    # Benchmark YOLO detector initialization
    start_time = time.time()
    try:
        settings = Settings()
        detector = YOLODetector(settings.yolo_model_path, settings.detection_confidence)
        detector_init_time = time.time() - start_time
        results["detector_init_seconds"] = detector_init_time
        logger.info(f"YOLO detector initialized in {detector_init_time:.3f}s")
    except Exception as e:
        logger.error(f"Failed to initialize YOLO detector: {e}")
        results["detector_init_seconds"] = -1

    # Benchmark object tracker initialization
    start_time = time.time()
    try:
        tracker = ObjectTracker()
        tracker_init_time = time.time() - start_time
        results["tracker_init_seconds"] = tracker_init_time
        logger.info(f"Object tracker initialized in {tracker_init_time:.6f}s")
    except Exception as e:
        logger.error(f"Failed to initialize object tracker: {e}")
        results["tracker_init_seconds"] = -1

    # Benchmark safety rules engine initialization
    start_time = time.time()
    try:
        safety_engine = SafetyRulesEngine()
        safety_init_time = time.time() - start_time
        results["safety_engine_init_seconds"] = safety_init_time
        logger.info(f"Safety engine initialized in {safety_init_time:.6f}s")
    except Exception as e:
        logger.error(f"Failed to initialize safety engine: {e}")
        results["safety_engine_init_seconds"] = -1

    # Calculate total initialization time
    total_init_time = sum(t for t in results.values() if t > 0)
    results["total_init_seconds"] = total_init_time

    return results


def run_performance_benchmarks() -> Dict[str, Any]:
    """
    Run comprehensive performance benchmarks.

    Returns:
        Dict[str, Any]: Complete benchmark results.
    """
    logger.info("Starting comprehensive performance benchmarks...")

    benchmark_results = {
        "benchmark_info": {
            "timestamp": datetime.now().isoformat(),
            "version": "1.0.0",
            "description": "Railway surveillance system performance benchmarks"
        }
    }

    # Run initialization benchmarks
    benchmark_results["initialization"] = run_system_initialization_benchmark()

    # Initialize system components for evaluation benchmarks
    try:
        settings = Settings()

        # Check if YOLO model exists
        if not Path(settings.yolo_model_path).exists():
            logger.warning(f"YOLO model not found at {settings.yolo_model_path}")
            logger.info("Running benchmarks with mock components...")

            # Use mock components for benchmarking
            detector = None
            tracker = ObjectTracker()
            safety_engine = SafetyRulesEngine()
        else:
            detector = YOLODetector(settings.yolo_model_path, settings.detection_confidence)
            tracker = ObjectTracker()
            safety_engine = SafetyRulesEngine()

        # Create evaluation engine
        if detector is not None:
            eval_engine = EvaluationEngine(detector, tracker, safety_engine)
        else:
            # Create mock evaluation engine for testing
            from unittest.mock import Mock
            mock_detector = Mock()
            eval_engine = EvaluationEngine(mock_detector, tracker, safety_engine)

        # Create batch evaluator
        batch_evaluator = BatchEvaluator(eval_engine)

        # Run benchmark scenarios
        benchmark_scenarios = create_benchmark_scenarios()

        logger.info(f"Running {len(benchmark_scenarios)} benchmark scenarios...")

        # Create output directory for benchmark results
        output_dir = Path("benchmark_results")
        output_dir.mkdir(exist_ok=True)

        # Run batch evaluation
        start_time = time.time()
        reports = batch_evaluator.run_batch_evaluation(benchmark_scenarios, output_dir)
        total_benchmark_time = time.time() - start_time

        # Aggregate benchmark results
        scenario_results = {}
        for report in reports:
            scenario_results[report.test_name] = {
                "duration_seconds": report.duration_seconds,
                "detection_metrics": report.detection_metrics.model_dump(),
                "alert_metrics": report.alert_metrics.model_dump(),
                "performance_metrics": report.performance_metrics.model_dump(),
                "summary": report.summary
            }

        benchmark_results["scenarios"] = scenario_results
        benchmark_results["summary"] = {
            "total_scenarios": len(reports),
            "total_benchmark_time_seconds": total_benchmark_time,
            "avg_fps_across_scenarios": sum(r.performance_metrics.avg_fps for r in reports) / len(reports) if reports else 0,
            "avg_detection_f1_across_scenarios": sum(r.detection_metrics.f1_score for r in reports) / len(reports) if reports else 0,
            "avg_alert_precision_across_scenarios": sum(r.alert_metrics.alert_precision for r in reports) / len(reports) if reports else 0
        }

        logger.info(f"Completed benchmarks in {total_benchmark_time:.2f}s")

    except Exception as e:
        logger.error(f"Benchmark execution failed: {e}")
        benchmark_results["error"] = str(e)

    return benchmark_results


def generate_benchmark_report(results: Dict[str, Any], output_file: Path) -> None:
    """
    Generate a comprehensive benchmark report.

    Args:
        results: Benchmark results dictionary.
        output_file: Output file path for the report.
    """
    logger.info(f"Generating benchmark report: {output_file}")

    # Create detailed report
    report = {
        "railway_surveillance_benchmark_report": results,
        "system_requirements": {
            "recommended_fps": "15-30",
            "max_processing_latency_ms": 100,
            "max_memory_usage_gb": 4,
            "max_cpu_usage_percent": 80
        },
        "performance_analysis": {}
    }

    # Add performance analysis if we have scenario results
    if "scenarios" in results and results["scenarios"]:
        analysis = {}

        # Analyze FPS performance
        fps_values = []
        for scenario_name, scenario_data in results["scenarios"].items():
            fps = scenario_data["performance_metrics"]["avg_fps"]
            fps_values.append(fps)

        if fps_values:
            analysis["fps_analysis"] = {
                "min_fps": min(fps_values),
                "max_fps": max(fps_values),
                "avg_fps": sum(fps_values) / len(fps_values),
                "meets_requirements": all(fps >= 15 for fps in fps_values)
            }

        # Analyze memory usage
        memory_values = []
        for scenario_name, scenario_data in results["scenarios"].items():
            memory_mb = scenario_data["performance_metrics"]["avg_memory_usage_mb"]
            memory_values.append(memory_mb)

        if memory_values:
            max_memory_gb = max(memory_values) / 1024
            analysis["memory_analysis"] = {
                "min_memory_mb": min(memory_values),
                "max_memory_mb": max(memory_values),
                "max_memory_gb": max_memory_gb,
                "meets_requirements": max_memory_gb <= 4.0
            }

        # Analyze detection accuracy
        f1_values = []
        for scenario_name, scenario_data in results["scenarios"].items():
            f1 = scenario_data["detection_metrics"]["f1_score"]
            f1_values.append(f1)

        if f1_values:
            analysis["accuracy_analysis"] = {
                "min_f1_score": min(f1_values),
                "max_f1_score": max(f1_values),
                "avg_f1_score": sum(f1_values) / len(f1_values),
                "good_performance": sum(f1_values) / len(f1_values) >= 0.75
            }

        report["performance_analysis"] = analysis

    # Save report
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"Benchmark report saved to {output_file}")


def main():
    """Main benchmarking function."""
    logger.info("Starting Railway Surveillance System Performance Benchmarks")

    try:
        # Run benchmarks
        results = run_performance_benchmarks()

        # Create output directory
        output_dir = Path("benchmark_results")
        output_dir.mkdir(exist_ok=True)

        # Generate comprehensive report
        report_file = output_dir / f"benchmark_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        generate_benchmark_report(results, report_file)

        # Print summary
        print("\n" + "="*60)
        print("RAILWAY SURVEILLANCE BENCHMARK SUMMARY")
        print("="*60)

        if "initialization" in results:
            init_results = results["initialization"]
            total_init = init_results.get("total_init_seconds", 0)
            print(f"System Initialization Time: {total_init:.3f}s")

        if "summary" in results:
            summary = results["summary"]
            print(f"Total Scenarios Tested: {summary.get('total_scenarios', 0)}")
            print(f"Average FPS: {summary.get('avg_fps_across_scenarios', 0):.1f}")
            print(f"Average Detection F1-Score: {summary.get('avg_detection_f1_across_scenarios', 0):.3f}")
            print(f"Average Alert Precision: {summary.get('avg_alert_precision_across_scenarios', 0):.3f}")

        print(f"\nDetailed report saved to: {report_file}")
        print("="*60)

    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        print(f"ERROR: Benchmark execution failed - {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()