
from pathlib import Path

ROOT = Path(__file__).resolve().parent

structure = {
    "config": [
        "__init__.py", "settings.py", "cameras.yaml",
        "lanes.yaml", "signal_config.yaml"
    ],
    "datasets": ["data.yaml"],
    "datasets/images/train": [],
    "datasets/images/val": [],
    "datasets/images/test": [],
    "datasets/labels/train": [],
    "datasets/labels/val": [],
    "datasets/labels/test": [],
    "videos": [],
    "models/yolo": [],
    "models/dqn/checkpoints": [],
    "vision": [
        "__init__.py",
        "camera_manager.py",
        "video_processor.py",
        "vehicle_detector.py",
        "vehicle_tracker.py",
        "vehicle_counter.py",
        "emergency_detector.py",
        "hud_overlay.py"
    ],
    "traffic_analysis": [
        "__init__.py",
        "lane_manager.py",
        "traffic_density.py",
        "pcu_calculator.py",
        "waiting_time.py",
        "queue_estimator.py",
        "state_extractor.py"
    ],
    "simulation": [
        "__init__.py",
        "generate_routes.py",
        "sumo_manager.py",
        "fixed_time_controller.py"
    ],
    "reinforcement_learning": [
        "__init__.py",
        "traffic_env.py",
        "dqn_agent.py",
        "reward_function.py",
        "train.py",
        "evaluate.py",
        "inference.py"
    ],
    "signal_controller": [
        "__init__.py",
        "signal_manager.py",
        "phase_controller.py",
        "safety_controller.py",
        "timing_optimizer.py",
        "emergency_override.py"
    ],
    "backend": [
        "__init__.py", "main.py",
        "database.py", "models.py", "schemas.py"
    ],
    "backend/routes": [
        "__init__.py", "traffic.py", "signals.py",
        "cameras.py", "analytics.py", "emergency.py"
    ],
    "backend/services": [
        "__init__.py", "traffic_service.py",
        "signal_service.py", "video_service.py"
    ],
    "backend/websocket": [
        "__init__.py", "traffic_socket.py"
    ],
    "frontend": [],
    "database": [],
    "outputs/processed_videos": [],
    "outputs/screenshots": [],
    "outputs/reports": [],
    "outputs/charts": [],
    "outputs/training_results": [],
    "logs": [],
    "tests": [
        "test_setup.py",
        "test_detection.py",
        "test_tracking.py",
        "test_counting.py",
        "test_traffic_state.py",
        "test_dqn.py",
        "test_signals.py",
        "test_api.py"
    ],
    "docs": [
        "project_report.md",
        "api_documentation.md",
        "installation_guide.md"
    ],
    "": [
        "main.py", "requirements.txt",
        ".env", ".env.example",
        ".gitignore", "README.md"
    ]
}

for folder, files in structure.items():
    directory = ROOT / folder
    directory.mkdir(parents=True, exist_ok=True)

    for filename in files:
        filepath = directory / filename
        if not filepath.exists():
            filepath.touch()
            print(f"Created: {filepath.relative_to(ROOT)}")

print("\n" + "=" * 50)
print("PROJECT STRUCTURE CREATED SUCCESSFULLY")
print(f"Project location: {ROOT}")
print("=" * 50)
