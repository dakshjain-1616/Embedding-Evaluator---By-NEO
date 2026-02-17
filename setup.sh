#!/bin/bash
# EmbedAudit Setup Script
# Automates project initialization: environment setup, dependency installation, and configuration

set -e  # Exit on any error

# Color output for better readability
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  EmbedAudit Setup Script${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Step 1: Check Python version (must be 3.8+)
echo -e "${YELLOW}[1/5] Checking Python version...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ Python 3 is not installed. Please install Python 3.8 or higher.${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
REQUIRED_VERSION="3.8"

if python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)"; then
    echo -e "${GREEN}✓ Python ${PYTHON_VERSION} detected (meets requirement: ${REQUIRED_VERSION}+)${NC}"
else
    echo -e "${RED}✗ Python ${PYTHON_VERSION} detected, but Python ${REQUIRED_VERSION}+ is required.${NC}"
    exit 1
fi
echo ""

# Step 2: Create virtual environment if it doesn't exist
echo -e "${YELLOW}[2/5] Setting up virtual environment...${NC}"
if [ -d "venv" ]; then
    echo -e "${GREEN}✓ Virtual environment 'venv' already exists${NC}"
else
    echo -e "${BLUE}  Creating virtual environment 'venv'...${NC}"
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi
echo ""

# Step 3: Activate virtual environment and upgrade pip
echo -e "${YELLOW}[3/5] Activating virtual environment and upgrading pip...${NC}"
source venv/bin/activate

echo -e "${BLUE}  Upgrading pip to latest version...${NC}"
pip install --upgrade pip > /dev/null 2>&1
PIP_VERSION=$(pip --version | awk '{print $2}')
echo -e "${GREEN}✓ pip upgraded to version ${PIP_VERSION}${NC}"
echo ""

# Step 4: Install package in editable mode
echo -e "${YELLOW}[4/5] Installing EmbedAudit in editable mode...${NC}"
echo -e "${BLUE}  Running: pip install -e .${NC}"
echo -e "${BLUE}  This may take a few minutes as dependencies are downloaded...${NC}"
pip install -e . 

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ EmbedAudit successfully installed${NC}"
else
    echo -e "${RED}✗ Installation failed. Please check the error messages above.${NC}"
    exit 1
fi
echo ""

# Step 5: Setup .env file
echo -e "${YELLOW}[5/5] Setting up .env configuration file...${NC}"
if [ -f ".env" ]; then
    echo -e "${GREEN}✓ .env file already exists (keeping existing configuration)${NC}"
else
    if [ -f ".env.example" ]; then
        echo -e "${BLUE}  Copying .env.example to .env...${NC}"
        cp .env.example .env
        echo -e "${GREEN}✓ .env file created from .env.example${NC}"
        echo -e "${YELLOW}  ⚠ Please edit .env and add your API keys if needed${NC}"
    else
        echo -e "${BLUE}  Creating fresh .env template...${NC}"
        cat > .env << 'EOF'
# EmbedAudit Configuration
# Add your API keys and configuration here

# OpenAI API Key (optional, for advanced embeddings)
OPENAI_API_KEY=

# HuggingFace Token (optional, for gated models)
HUGGINGFACE_TOKEN=

# Default Model Configuration
DEFAULT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Output Configuration
DEFAULT_OUTPUT_DIR=./embedaudit_output
EOF
        echo -e "${GREEN}✓ Fresh .env template created${NC}"
        echo -e "${YELLOW}  ⚠ Please edit .env and configure as needed${NC}"
    fi
fi
echo ""

# Final summary
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Setup Complete! ✓${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${BLUE}Quick Start:${NC}"
echo -e "  1. Activate the environment:"
echo -e "     ${YELLOW}source venv/bin/activate${NC}"
echo ""
echo -e "  2. Verify installation:"
echo -e "     ${YELLOW}embedaudit --help${NC}"
echo ""
echo -e "  3. Run first audit:"
echo -e "     ${YELLOW}embedaudit audit --text-file examples/sample_corpus.txt${NC}"
echo ""
echo -e "  4. Run all examples:"
echo -e "     ${YELLOW}bash examples/run_examples.sh${NC}"
echo ""
echo -e "${BLUE}For more information, see README.md${NC}"
echo ""
