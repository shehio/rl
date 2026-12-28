#!/bin/bash
set -e

echo "Starting setup script..."
echo "Current directory: $(pwd)"
echo "Current user: $(whoami)"

# requirements.txt needs Python 3.11 or newer
if ! command -v python3.11 &> /dev/null; then
  echo "Python 3.11 not found. Installing..."
  sudo apt-get update
  sudo apt-get install -y software-properties-common
  sudo add-apt-repository -y ppa:deadsnakes/ppa
  sudo apt-get update
  sudo apt-get install -y python3.11 python3.11-venv python3.11-distutils
  # Ensure pip for python3.11
  curl -sS https://bootstrap.pypa.io/get-pip.py | sudo python3.11
else
  echo "Python 3.11 found, ensuring venv package is installed..."
  sudo apt-get update
  sudo apt-get install -y python3.11-venv
fi

# box2d-py builds from source
sudo apt-get install -y swig build-essential python3.11-dev

echo "Repository already cloned by user_data script, continuing with setup..."
echo "Repository directory: $(pwd)"

# Create necessary directories
mkdir -p models

# Create venv if not exists
if [ ! -d "venv" ]; then
  echo "Creating virtual environment..."
  python3.11 -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate
echo "Installing requirements..."
pip install -r requirements.txt

# Download ROMs for gym (if needed)
if grep -q AutoROM requirements.txt; then
  echo "Downloading ROMs for gym..."
  AutoROM --accept-license
fi

# Train in the background, then stop the instance ten minutes after training ends
echo "Setup complete! Starting training..."
LOG="$(pwd)/training.log"
cd atari/algorithms/dqn
nohup bash -c 'python scripts/dqn_trainer.py pong --no-load-network; sudo shutdown -h +10' > "$LOG" 2>&1 &
echo "Training started in background. Check $LOG for output."
