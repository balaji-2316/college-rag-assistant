#!/usr/bin/env bash
# setup.sh
# One-step setup: creates a virtual environment, installs dependencies,
# and prepares the .env file. Run this once after opening the project.
#
# Usage:
#   chmod +x setup.sh && ./setup.sh

set -e

echo "Creating virtual environment (venv)..."
python3 -m venv venv

echo "Activating virtual environment..."
source venv/bin/activate

echo "Installing dependencies from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

if [ ! -f .env ]; then
    echo "Creating .env from .env.example..."
    cp .env.example .env
    echo "IMPORTANT: Open .env and add your GEMINI_API_KEY before running the app."
fi

echo ""
echo "Setup complete!"
echo "Next steps:"
echo "  1. Add your Gemini API key to the .env file."
echo "  2. Run: source venv/bin/activate && streamlit run app.py"
echo "     (or just press F5 in VS Code)"
