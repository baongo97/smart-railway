"""
Railway crossing dataset simulation module.

Generates synthetic railway crossing scenarios for testing and evaluation,
including barrier states, object movements, and safety violations.
"""
import json
import logging
import random
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Generator, Any

from pydantic import BaseModel, Field

from detection.yolo_detector import DetectionResult
from services.tracking import Track

logger = logging.getLogger(__name__)


class SimulationConfig(BaseModel):
    """Configuration for railway crossing simulation."""
    
    simulation_settings: Dict[str, Any]
    scenarios: Dict[str, Dict[str, Any]]
    object_types: Dict[str, Dict[str, Any]]
    safety_zones: Dict[str, Dict[str, Any]]
    barrier_positions: Dict[str, Dict[str, Any]]


class SimulatedObject(BaseModel):
    """Represents a simulated object in the railway crossing scenario."""
    
    object_id: str
    object_type: str
    class_id: int
    class_name: str
    position: List[float]  # [x, y]
    velocity: List[float]  # [vx, vy]
    size: List[float]  # [width, height]
    confidence: float = 0.9
    created_at: datetime
    is_active: bool = True


class BarrierState(BaseModel):
    """Represents the state of railway crossing barrier."""
    
    is_down: bool
    position: List[float]  # [x, y]
    size: List[float]  # [width, height]
    transition_start: Optional[datetime] = None
    transition_duration: float = 3.0  # seconds


class SimulationFrame(BaseModel):
    """Represents a single frame of simulation data."""
    
    frame_id: int
    timestamp: datetime
    detections: List[DetectionResult] = Field(default_factory=list)
    tracks: List[Track] = Field(default_factory=list)
    barrier_state: Optional[BarrierState] = None
    violations_detected: List[str] = Field(default_factory=list)


class RailwaySimulator:
    """
    Railway crossing scenario simulator.
    
    Generates realistic railway crossing scenarios with configurable parameters,
    including normal operations, safety violations, and various traffic patterns.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize railway crossing simulator.
        
        Args:
            config_path: Path to simulation configuration file
        """
        self.config_path = config_path or self._get_default_config_path()
        self.config = self._load_config()
        
        self.active_objects: Dict[str, SimulatedObject] = {}
        self.barrier_state = BarrierState(
            is_down=False,
            position=[
                self.config.barrier_positions["up_position"]["x"],
                self.config.barrier_positions["up_position"]["y"]
            ],
            size=[
                self.config.barrier_positions["up_position"]["width"],
                self.config.barrier_positions["up_position"]["height"]
            ]
        )
        
        self.simulation_start = datetime.now()
        self.current_frame = 0
        self.track_counter = 0
        
        # Scenario state
        self.current_scenario = None
        self.scenario_start_time = None
        self.next_barrier_change = None
        
    def _get_default_config_path(self) -> str:
        """Get default configuration file path."""
        return str(Path(__file__).parent / "config" / "simulation.json")
    
    def _load_config(self) -> SimulationConfig:
        """
        Load simulation configuration from JSON file.
        
        Returns:
            SimulationConfig: Loaded configuration
            
        Raises:
            FileNotFoundError: If config file not found
            ValueError: If config file is invalid
        """
        try:
            with open(self.config_path, 'r') as f:
                config_data = json.load(f)
            return SimulationConfig(**config_data)
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {self.config_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON configuration: {e}")
            raise ValueError(f"Invalid configuration file: {e}")
    
    def set_scenario(self, scenario_name: str) -> None:
        """
        Set the current simulation scenario.
        
        Args:
            scenario_name: Name of scenario from configuration
            
        Raises:
            ValueError: If scenario not found in configuration
        """
        if scenario_name not in self.config.scenarios:
            available = list(self.config.scenarios.keys())
            raise ValueError(f"Scenario '{scenario_name}' not found. Available: {available}")
        
        self.current_scenario = scenario_name
        self.scenario_start_time = datetime.now()
        
        # Reset simulation state
        self.active_objects.clear()
        self.current_frame = 0
        
        logger.info(f"Scenario set to: {scenario_name}")
    
    def _should_spawn_object(self) -> bool:
        """Determine if a new object should be spawned based on scenario settings."""
        if not self.current_scenario:
            return False
        
        scenario_config = self.config.scenarios[self.current_scenario]
        spawn_rate = scenario_config.get("object_spawn_rate", 0.1)
        
        return random.random() < spawn_rate
    
    def _get_random_spawn_position(self) -> List[float]:
        """Get random spawn position at edge of simulation area."""
        settings = self.config.simulation_settings
        width = settings["image_width"]
        height = settings["image_height"]
        
        # Spawn from edges
        edge = random.choice(["left", "right", "top", "bottom"])
        
        if edge == "left":
            return [0, random.uniform(0, height)]
        elif edge == "right":
            return [width, random.uniform(0, height)]
        elif edge == "top":
            return [random.uniform(0, width), 0]
        else:  # bottom
            return [random.uniform(0, width), height]
    
    def _get_velocity_towards_crossing(self, position: List[float], object_type: str) -> List[float]:
        """Calculate velocity vector towards railway crossing."""
        crossing_center = [320, 240]  # Center of image
        
        # Direction towards crossing
        dx = crossing_center[0] - position[0]
        dy = crossing_center[1] - position[1]
        
        # Normalize and apply speed
        distance = (dx**2 + dy**2)**0.5
        if distance > 0:
            dx /= distance
            dy /= distance
        
        # Get speed range for object type
        obj_config = self.config.object_types.get(object_type, self.config.object_types["person"])
        speed = random.uniform(*obj_config["speed_range"])
        
        return [dx * speed, dy * speed]
    
    def _spawn_object(self) -> SimulatedObject:
        """Spawn a new simulated object."""
        # Choose random object type
        object_type = random.choice(list(self.config.object_types.keys()))
        if object_type == "train":
            # Trains spawn less frequently
            if random.random() > 0.1:
                object_type = random.choice(["person", "car", "truck", "bicycle"])
        
        obj_config = self.config.object_types[object_type]
        
        # Generate object properties
        object_id = f"{object_type}_{self.track_counter:04d}"
        self.track_counter += 1
        
        position = self._get_random_spawn_position()
        velocity = self._get_velocity_towards_crossing(position, object_type)
        
        size = [
            random.uniform(*obj_config["size_range"]),
            random.uniform(obj_config["size_range"][0] * 0.7, obj_config["size_range"][1] * 0.7)
        ]
        
        return SimulatedObject(
            object_id=object_id,
            object_type=object_type,
            class_id=obj_config["class_id"],
            class_name=obj_config["class_name"],
            position=position,
            velocity=velocity,
            size=size,
            created_at=datetime.now()
        )
    
    def _update_barrier_state(self, current_time: datetime) -> None:
        """Update barrier state based on scenario timing."""
        if not self.current_scenario:
            return
        
        scenario_config = self.config.scenarios[self.current_scenario]
        
        # Initial barrier change timing
        if self.next_barrier_change is None:
            delay = random.uniform(10, 30)  # Initial delay
            self.next_barrier_change = current_time + timedelta(seconds=delay)
        
        # Check if barrier should change state
        if current_time >= self.next_barrier_change:
            if self.barrier_state.is_down:
                # Raise barrier
                self.barrier_state.is_down = False
                self.barrier_state.position = [
                    self.config.barrier_positions["up_position"]["x"],
                    self.config.barrier_positions["up_position"]["y"]
                ]
                # Next change in 30-120 seconds
                delay = random.uniform(30, 120)
                self.next_barrier_change = current_time + timedelta(seconds=delay)
                logger.debug("Barrier raised")
            else:
                # Lower barrier
                self.barrier_state.is_down = True
                self.barrier_state.position = [
                    self.config.barrier_positions["down_position"]["x"],
                    self.config.barrier_positions["down_position"]["y"]
                ]
                # Keep down for configured duration
                down_duration = random.uniform(*scenario_config["barrier_down_duration"])
                self.next_barrier_change = current_time + timedelta(seconds=down_duration)
                logger.debug(f"Barrier lowered for {down_duration} seconds")
    
    def _update_objects(self, dt: float) -> None:
        """Update positions of all active objects."""
        settings = self.config.simulation_settings
        width = settings["image_width"]
        height = settings["image_height"]
        
        objects_to_remove = []
        
        for obj_id, obj in self.active_objects.items():
            # Update position
            obj.position[0] += obj.velocity[0] * dt
            obj.position[1] += obj.velocity[1] * dt
            
            # Remove objects that moved out of bounds
            if (obj.position[0] < -50 or obj.position[0] > width + 50 or
                obj.position[1] < -50 or obj.position[1] > height + 50):
                objects_to_remove.append(obj_id)
                continue
            
            # Add some randomness to movement
            if random.random() < 0.1:  # 10% chance per frame
                obj.velocity[0] += random.uniform(-0.5, 0.5)
                obj.velocity[1] += random.uniform(-0.5, 0.5)
        
        # Remove inactive objects
        for obj_id in objects_to_remove:
            del self.active_objects[obj_id]
    
    def _create_detections(self) -> List[DetectionResult]:
        """Create DetectionResult objects from current simulation state."""
        detections = []
        
        # Add barrier detection if present
        if self.barrier_state:
            # Create barrier detection (using train class as barrier)
            barrier_detection = DetectionResult(
                class_id=6,  # Train class used for barrier
                class_name="train",
                confidence=0.95,
                bbox=[
                    self.barrier_state.position[0] - self.barrier_state.size[0]/2,
                    self.barrier_state.position[1] - self.barrier_state.size[1]/2,
                    self.barrier_state.size[0],
                    self.barrier_state.size[1]
                ],
                center_point=self.barrier_state.position.copy()
            )
            detections.append(barrier_detection)
        
        # Add object detections
        for obj in self.active_objects.values():
            detection = DetectionResult(
                class_id=obj.class_id,
                class_name=obj.class_name,
                confidence=obj.confidence,
                bbox=[
                    obj.position[0] - obj.size[0]/2,
                    obj.position[1] - obj.size[1]/2,
                    obj.size[0],
                    obj.size[1]
                ],
                center_point=obj.position.copy()
            )
            detections.append(detection)
        
        return detections
    
    def _create_tracks(self) -> List[Track]:
        """Create Track objects from current simulation state."""
        tracks = []
        
        for obj in self.active_objects.values():
            track = Track(
                track_id=f"track_{obj.object_id}",
                object_id=obj.object_id,
                class_name=obj.class_name,
                class_id=obj.class_id,
                current_position=obj.position.copy(),
                trajectory=[obj.position.copy()],  # Simplified trajectory
                first_seen=obj.created_at,
                last_seen=datetime.now(),
                confidence=obj.confidence
            )
            tracks.append(track)
        
        return tracks
    
    def _check_violations(self) -> List[str]:
        """Check for safety violations in current simulation state."""
        violations = []
        
        if not self.barrier_state.is_down:
            return violations
        
        # Check if any objects are in danger zone when barrier is down
        danger_zone = self.config.safety_zones["danger_zone"]
        
        for obj in self.active_objects.values():
            # Check if object is in danger zone
            if (danger_zone["x"] <= obj.position[0] <= danger_zone["x"] + danger_zone["width"] and
                danger_zone["y"] <= obj.position[1] <= danger_zone["y"] + danger_zone["height"]):
                violations.append(f"VIOLATION: {obj.class_name} in track zone while barrier down")
        
        return violations
    
    def generate_frame(self) -> SimulationFrame:
        """
        Generate next simulation frame.
        
        Returns:
            SimulationFrame: Generated frame with detections and metadata
        """
        current_time = datetime.now()
        dt = 1.0 / self.config.simulation_settings["frame_rate"]
        
        # Update barrier state
        self._update_barrier_state(current_time)
        
        # Spawn new objects
        if self._should_spawn_object():
            new_obj = self._spawn_object()
            self.active_objects[new_obj.object_id] = new_obj
        
        # Update existing objects
        self._update_objects(dt)
        
        # Create frame data
        frame = SimulationFrame(
            frame_id=self.current_frame,
            timestamp=current_time,
            detections=self._create_detections(),
            tracks=self._create_tracks(),
            barrier_state=self.barrier_state,
            violations_detected=self._check_violations()
        )
        
        self.current_frame += 1
        return frame
    
    def run_simulation(
        self, 
        scenario_name: str, 
        duration_seconds: Optional[int] = None
    ) -> Generator[SimulationFrame, None, None]:
        """
        Run simulation for specified scenario and duration.
        
        Args:
            scenario_name: Name of scenario to simulate
            duration_seconds: Duration in seconds (uses config default if None)
            
        Yields:
            SimulationFrame: Generated simulation frames
        """
        self.set_scenario(scenario_name)
        
        duration = duration_seconds or self.config.simulation_settings["default_duration"]
        frame_rate = self.config.simulation_settings["frame_rate"]
        total_frames = int(duration * frame_rate)
        
        logger.info(f"Starting simulation: {scenario_name} for {duration}s ({total_frames} frames)")
        
        for frame_num in range(total_frames):
            frame = self.generate_frame()
            yield frame
            
            # Simulate frame timing
            time.sleep(1.0 / frame_rate)
        
        logger.info(f"Simulation completed: {total_frames} frames generated")
    
    def get_scenario_info(self, scenario_name: str) -> Dict[str, Any]:
        """
        Get information about a specific scenario.
        
        Args:
            scenario_name: Name of scenario
            
        Returns:
            Dict containing scenario configuration and description
        """
        if scenario_name not in self.config.scenarios:
            raise ValueError(f"Scenario '{scenario_name}' not found")
        
        return self.config.scenarios[scenario_name]
    
    def list_scenarios(self) -> List[str]:
        """
        Get list of available scenarios.
        
        Returns:
            List of scenario names
        """
        return list(self.config.scenarios.keys())


def create_simulator(config_path: Optional[str] = None) -> RailwaySimulator:
    """
    Factory function to create railway simulator.
    
    Args:
        config_path: Optional path to configuration file
        
    Returns:
        RailwaySimulator: Configured simulator instance
    """
    return RailwaySimulator(config_path)