"""
Unit tests for railway crossing simulation module.
"""
import json
import pytest
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

from simulator.simulate_railway_data import (
    RailwaySimulator,
    SimulationConfig,
    SimulatedObject,
    BarrierState,
    SimulationFrame,
    create_simulator
)
from detection.yolo_detector import DetectionResult


class TestSimulationConfig:
    """Test simulation configuration loading and validation."""
    
    def test_config_from_dict(self):
        """Test creating config from dictionary."""
        config_data = {
            "simulation_settings": {
                "default_duration": 60,
                "frame_rate": 15,
                "image_width": 640,
                "image_height": 480
            },
            "scenarios": {
                "test_scenario": {
                    "barrier_down_duration": [20, 60],
                    "violation_probability": 0.1,
                    "object_spawn_rate": 0.2
                }
            },
            "object_types": {
                "person": {
                    "class_id": 0,
                    "class_name": "person",
                    "size_range": [20, 40],
                    "speed_range": [1.0, 3.0]
                }
            },
            "safety_zones": {
                "danger_zone": {"x": 200, "y": 180, "width": 240, "height": 120}
            },
            "barrier_positions": {
                "up_position": {"x": 300, "y": 100, "width": 80, "height": 10}
            }
        }
        
        config = SimulationConfig(**config_data)
        
        assert config.simulation_settings["default_duration"] == 60
        assert "test_scenario" in config.scenarios
        assert "person" in config.object_types


class TestSimulatedObject:
    """Test simulated object model."""
    
    def test_simulated_object_creation(self):
        """Test creating simulated object."""
        obj = SimulatedObject(
            object_id="person_001",
            object_type="person",
            class_id=0,
            class_name="person",
            position=[100.0, 200.0],
            velocity=[1.5, -0.5],
            size=[30.0, 50.0],
            created_at=datetime.now()
        )
        
        assert obj.object_id == "person_001"
        assert obj.class_name == "person"
        assert obj.position == [100.0, 200.0]
        assert obj.is_active is True


class TestBarrierState:
    """Test barrier state model."""
    
    def test_barrier_state_creation(self):
        """Test creating barrier state."""
        barrier = BarrierState(
            is_down=True,
            position=[300.0, 180.0],
            size=[80.0, 10.0]
        )
        
        assert barrier.is_down is True
        assert barrier.position == [300.0, 180.0]
        assert barrier.transition_duration == 3.0


@pytest.fixture
def temp_config_file():
    """Create temporary configuration file."""
    config_data = {
        "simulation_settings": {
            "default_duration": 30,
            "frame_rate": 2,
            "image_width": 640,
            "image_height": 480
        },
        "scenarios": {
            "test_scenario": {
                "description": "Test scenario",
                "barrier_down_duration": [10, 20],
                "violation_probability": 0.2,
                "object_spawn_rate": 0.5
            }
        },
        "object_types": {
            "person": {
                "class_id": 0,
                "class_name": "person",
                "size_range": [20, 40],
                "speed_range": [1.0, 3.0]
            }
        },
        "safety_zones": {
            "danger_zone": {
                "x": 200,
                "y": 180,
                "width": 240,
                "height": 120
            }
        },
        "barrier_positions": {
            "up_position": {"x": 300, "y": 100, "width": 80, "height": 10},
            "down_position": {"x": 300, "y": 180, "width": 80, "height": 10}
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(config_data, f)
        temp_path = f.name
    
    yield temp_path
    
    # Cleanup
    Path(temp_path).unlink()


class TestRailwaySimulator:
    """Test railway crossing simulator."""
    
    def test_simulator_initialization(self, temp_config_file):
        """Test simulator initialization with config file."""
        simulator = RailwaySimulator(temp_config_file)
        
        assert simulator.config is not None
        assert simulator.current_frame == 0
        assert len(simulator.active_objects) == 0
        assert simulator.barrier_state.is_down is False
    
    def test_simulator_invalid_config(self):
        """Test simulator with invalid config file."""
        with pytest.raises(FileNotFoundError):
            RailwaySimulator("nonexistent_config.json")
    
    def test_set_scenario(self, temp_config_file):
        """Test setting simulation scenario."""
        simulator = RailwaySimulator(temp_config_file)
        
        simulator.set_scenario("test_scenario")
        assert simulator.current_scenario == "test_scenario"
        assert simulator.scenario_start_time is not None
        assert simulator.current_frame == 0
    
    def test_set_invalid_scenario(self, temp_config_file):
        """Test setting invalid scenario."""
        simulator = RailwaySimulator(temp_config_file)
        
        with pytest.raises(ValueError, match="Scenario 'invalid' not found"):
            simulator.set_scenario("invalid")
    
    def test_list_scenarios(self, temp_config_file):
        """Test listing available scenarios."""
        simulator = RailwaySimulator(temp_config_file)
        
        scenarios = simulator.list_scenarios()
        assert "test_scenario" in scenarios
    
    def test_get_scenario_info(self, temp_config_file):
        """Test getting scenario information."""
        simulator = RailwaySimulator(temp_config_file)
        
        info = simulator.get_scenario_info("test_scenario")
        assert info["description"] == "Test scenario"
        assert info["violation_probability"] == 0.2
    
    def test_get_invalid_scenario_info(self, temp_config_file):
        """Test getting info for invalid scenario."""
        simulator = RailwaySimulator(temp_config_file)
        
        with pytest.raises(ValueError, match="Scenario 'invalid' not found"):
            simulator.get_scenario_info("invalid")
    
    @patch('random.random')
    def test_should_spawn_object(self, mock_random, temp_config_file):
        """Test object spawning logic."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        # Should spawn (random < spawn_rate)
        mock_random.return_value = 0.3  # spawn_rate is 0.5
        assert simulator._should_spawn_object() is True
        
        # Should not spawn (random >= spawn_rate)
        mock_random.return_value = 0.7
        assert simulator._should_spawn_object() is False
    
    def test_spawn_object(self, temp_config_file):
        """Test object spawning."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        obj = simulator._spawn_object()
        
        assert obj.object_id is not None
        assert obj.class_name == "person"
        assert obj.class_id == 0
        assert len(obj.position) == 2
        assert len(obj.velocity) == 2
        assert len(obj.size) == 2
        assert obj.is_active is True
    
    def test_update_objects(self, temp_config_file):
        """Test object position updates."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        # Add test object
        obj = SimulatedObject(
            object_id="test_person",
            object_type="person",
            class_id=0,
            class_name="person",
            position=[100.0, 100.0],
            velocity=[1.0, 1.0],
            size=[30.0, 50.0],
            created_at=datetime.now()
        )
        simulator.active_objects["test_person"] = obj
        
        # Update with dt = 1.0 second
        simulator._update_objects(1.0)
        
        # Position should have moved
        assert obj.position[0] == 101.0
        assert obj.position[1] == 101.0
    
    def test_create_detections(self, temp_config_file):
        """Test detection creation from simulation state."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        # Add test object
        obj = SimulatedObject(
            object_id="test_person",
            object_type="person",
            class_id=0,
            class_name="person",
            position=[100.0, 100.0],
            velocity=[1.0, 1.0],
            size=[30.0, 50.0],
            created_at=datetime.now()
        )
        simulator.active_objects["test_person"] = obj
        
        detections = simulator._create_detections()
        
        # Should have barrier + object detections
        assert len(detections) >= 1
        
        # Find person detection
        person_detection = next((d for d in detections if d.class_name == "person"), None)
        assert person_detection is not None
        assert person_detection.class_id == 0
        assert person_detection.center_point == [100.0, 100.0]
    
    def test_create_tracks(self, temp_config_file):
        """Test track creation from simulation state."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        # Add test object
        obj = SimulatedObject(
            object_id="test_person",
            object_type="person",
            class_id=0,
            class_name="person",
            position=[100.0, 100.0],
            velocity=[1.0, 1.0],
            size=[30.0, 50.0],
            created_at=datetime.now()
        )
        simulator.active_objects["test_person"] = obj
        
        tracks = simulator._create_tracks()
        
        assert len(tracks) == 1
        track = tracks[0]
        assert track.object_id == "test_person"
        assert track.class_name == "person"
        assert track.current_position == [100.0, 100.0]
    
    def test_check_violations(self, temp_config_file):
        """Test safety violation detection."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        # Set barrier down
        simulator.barrier_state.is_down = True
        
        # Add object in danger zone
        obj = SimulatedObject(
            object_id="violator",
            object_type="person",
            class_id=0,
            class_name="person",
            position=[320.0, 240.0],  # Center of danger zone
            velocity=[0.0, 0.0],
            size=[30.0, 50.0],
            created_at=datetime.now()
        )
        simulator.active_objects["violator"] = obj
        
        violations = simulator._check_violations()
        
        assert len(violations) == 1
        assert "VIOLATION" in violations[0]
        assert "person" in violations[0]
    
    def test_check_no_violations_barrier_up(self, temp_config_file):
        """Test no violations when barrier is up."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        # Barrier up (default state)
        assert simulator.barrier_state.is_down is False
        
        # Add object in danger zone
        obj = SimulatedObject(
            object_id="safe_person",
            object_type="person",
            class_id=0,
            class_name="person",
            position=[320.0, 240.0],
            velocity=[0.0, 0.0],
            size=[30.0, 50.0],
            created_at=datetime.now()
        )
        simulator.active_objects["safe_person"] = obj
        
        violations = simulator._check_violations()
        
        assert len(violations) == 0
    
    def test_generate_frame(self, temp_config_file):
        """Test simulation frame generation."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        frame = simulator.generate_frame()
        
        assert isinstance(frame, SimulationFrame)
        assert frame.frame_id == 0
        assert frame.timestamp is not None
        assert isinstance(frame.detections, list)
        assert isinstance(frame.tracks, list)
        assert frame.barrier_state is not None
        assert isinstance(frame.violations_detected, list)
    
    @patch('time.sleep')
    def test_run_simulation(self, mock_sleep, temp_config_file):
        """Test running complete simulation."""
        simulator = RailwaySimulator(temp_config_file)
        
        frames = list(simulator.run_simulation("test_scenario", duration_seconds=2))
        
        # Should generate 4 frames (2 seconds * 2 fps)
        assert len(frames) == 4
        
        # Check frame sequence
        for i, frame in enumerate(frames):
            assert frame.frame_id == i
            assert isinstance(frame.detections, list)
            assert isinstance(frame.tracks, list)
        
        # Should have called sleep for frame timing
        assert mock_sleep.call_count == 4


class TestFactoryFunction:
    """Test factory function."""
    
    def test_create_simulator_default(self):
        """Test creating simulator with default config."""
        # This will try to load default config, which may not exist in test environment
        # So we expect it might fail, but the function should exist
        try:
            simulator = create_simulator()
            assert isinstance(simulator, RailwaySimulator)
        except (FileNotFoundError, ValueError):
            # Expected if default config doesn't exist
            pass
    
    def test_create_simulator_with_config(self):
        """Test creating simulator with specific config."""
        config_data = {
            "simulation_settings": {"default_duration": 10, "frame_rate": 1, "image_width": 640, "image_height": 480},
            "scenarios": {"test": {"barrier_down_duration": [5, 10], "violation_probability": 0.1, "object_spawn_rate": 0.1}},
            "object_types": {"person": {"class_id": 0, "class_name": "person", "size_range": [20, 40], "speed_range": [1.0, 3.0]}},
            "safety_zones": {"danger_zone": {"x": 200, "y": 180, "width": 240, "height": 120}},
            "barrier_positions": {"up_position": {"x": 300, "y": 100, "width": 80, "height": 10}}
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            simulator = create_simulator(temp_path)
            assert isinstance(simulator, RailwaySimulator)
        finally:
            Path(temp_path).unlink()


class TestEdgeCases:
    """Test edge cases and error conditions."""
    
    def test_simulator_with_malformed_json(self):
        """Test simulator with malformed JSON config."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write("{invalid json")
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError, match="Invalid configuration file"):
                RailwaySimulator(temp_path)
        finally:
            Path(temp_path).unlink()
    
    def test_object_out_of_bounds_removal(self, temp_config_file):
        """Test that objects moving out of bounds are removed."""
        simulator = RailwaySimulator(temp_config_file)
        simulator.set_scenario("test_scenario")
        
        # Add object that will move out of bounds
        obj = SimulatedObject(
            object_id="escaping_person",
            object_type="person",
            class_id=0,
            class_name="person",
            position=[635.0, 240.0],  # Near right edge
            velocity=[100.0, 0.0],    # Fast rightward velocity
            size=[30.0, 50.0],
            created_at=datetime.now()
        )
        simulator.active_objects["escaping_person"] = obj
        
        # Update with large dt to move object out of bounds
        simulator._update_objects(1.0)
        
        # Object should be removed
        assert "escaping_person" not in simulator.active_objects