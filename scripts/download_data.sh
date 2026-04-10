#!/bin/bash
# BASENJI dataset gatekeeper.
# This script intentionally refuses to download unless the gate is opened.
set -euo pipefail

SHARED="${DATASET_DIR:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"
GATE="${BASENJI_DOWNLOAD_GATE:-closed}"

echo "Checking shared volume at ${SHARED}..."
if [ ! -d "${SHARED}" ]; then
    echo "WARNING: Shared volume not mounted at ${SHARED}"
    echo "Mount the external drive first, or set DATASET_DIR env var"
    exit 1
fi

echo
echo "Shared dataset presence:"
for candidate in \
    "${SHARED}/ev-uav" \
    "${SHARED}/uavdt" \
    "${SHARED}/wave10_staging/visdrone" \
    "${SHARED}/dronevehicle" \
    "${SHARED}/seadronessee"; do
    if [ -e "${candidate}" ]; then
        echo "  FOUND  ${candidate}"
    else
        echo "  MISS   ${candidate}"
    fi
done

if [ "${GATE}" != "open" ]; then
    echo
    echo "Download gate is CLOSED."
    echo "To enable downloads intentionally:"
    echo "  BASENJI_DOWNLOAD_GATE=open bash scripts/download_data.sh"
    exit 0
fi

echo
echo "Download gate is OPEN. Manual downloads required for licensed/off-site datasets:"
echo "  EV-UAV Google Drive / Baidu links: upstream repo README"
echo "  UAVDT: official project site"
echo "  VisDrone: official project site"
echo
echo "This script does not auto-fetch remote assets yet because access policies differ per source."
echo "Stage the datasets under ${SHARED} and rerun validation."

echo "Dataset check complete."
