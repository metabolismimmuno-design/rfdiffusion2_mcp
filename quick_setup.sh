#!/bin/bash
#===============================================================================
# rfdiffusion2_mcp Quick Setup (Modal backend)
#===============================================================================
# Creates a local venv, installs fastmcp + modal, and prints the claude mcp
# add command. Requires conda/mamba and an already-authenticated modal CLI.
#
# IMPORTANT: Before first use you must deploy the RFdiffusion2 Modal app once:
#   modal deploy ~/biomodals/modal_rfdiffusion2.py
# This registers the `rfdiffusion2` app with functions:
#   - small_molecule_binder
#   - enzyme_scaffolding
# so that modal.Function.from_name("rfdiffusion2", ...) resolves inside the MCP.
#
# Usage:
#   cd rfdiffusion2_mcp
#   bash quick_setup.sh
#===============================================================================

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${SCRIPT_DIR}/env"
PYTHON_VERSION="3.12"

info()    { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
warn()    { echo -e "${YELLOW}[WARNING]${NC} $1"; }
error()   { echo -e "${RED}[ERROR]${NC} $1"; }

if command -v mamba &> /dev/null; then
    CREATE_MODE="mamba"
elif command -v conda &> /dev/null; then
    CREATE_MODE="conda"
elif command -v "python${PYTHON_VERSION}" &> /dev/null; then
    CREATE_MODE="venv"
elif command -v python3 &> /dev/null; then
    CREATE_MODE="venv-fallback"
    warn "Neither conda/mamba nor python${PYTHON_VERSION} found; will use 'python3 -m venv'."
else
    error "No conda/mamba and no python3 on PATH. Install Miniconda or Python ${PYTHON_VERSION}+ first."
    exit 1
fi
info "Using ${CREATE_MODE}"

echo
info "Step 1: create venv at ${ENV_DIR}"
if [ -d "${ENV_DIR}" ] && [ -x "${ENV_DIR}/bin/python" ]; then
    info "Env already exists, skipping create."
else
    case "${CREATE_MODE}" in
        mamba|conda)
            ${CREATE_MODE} create -p "${ENV_DIR}" python=${PYTHON_VERSION} -y
            ;;
        venv)
            "python${PYTHON_VERSION}" -m venv "${ENV_DIR}"
            ;;
        venv-fallback)
            python3 -m venv "${ENV_DIR}"
            ;;
    esac
fi

echo
info "Step 2: pip install fastmcp modal"
"${ENV_DIR}/bin/pip" install --upgrade pip
"${ENV_DIR}/bin/pip" install "fastmcp>=0.4" "modal>=1.0"

echo
info "Step 3: verify imports"
"${ENV_DIR}/bin/python" -c "import fastmcp, modal; print('fastmcp', fastmcp.__version__); print('modal', modal.__version__)"
success "Imports OK"

echo
warn "One more step (manual): deploy the RFdiffusion2 Modal app if not already done:"
echo "    modal deploy ~/biomodals/modal_rfdiffusion2.py"
echo "(Only needed once — Modal caches the image after first build.)"
echo

echo -e "${GREEN}===== Setup complete =====${NC}"
echo "Register with Claude Code:"
echo "  claude mcp add rfdiffusion2_mcp -- ${ENV_DIR}/bin/python ${SCRIPT_DIR}/src/server.py"
