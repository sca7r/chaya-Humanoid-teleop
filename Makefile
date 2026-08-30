.PHONY: dev test lint format run mock rviz calibrate calibrate-camera clean

dev:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests

# Chhaya in RViz, driven from your body. No hardware needed.
rviz:
	./scripts/rviz.sh

# Live teleop against the mock arm - no robot and no RViz, prints commands.
mock:
	.venv/bin/python -m vision_teleop --backend mock

# Measure the camera once, so torso_m stops carrying the focal length.
calibrate-camera:
	.venv/bin/python tools/calibrate_camera.py --config configs/openarm.toml

# Measure the operator for the limb-length depth mode.
calibrate:
	.venv/bin/python tools/measure_body.py --config configs/openarm.toml

# Live teleop against a LeRobot follower.
run:
	.venv/bin/python -m vision_teleop --backend lerobot --port $(PORT) --robot-id $(ID)

clean:
	rm -rf build dist .pytest_cache .ruff_cache
	find . -name '__pycache__' -type d -exec rm -rf {} +
