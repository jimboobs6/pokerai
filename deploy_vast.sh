#!/bin/bash
# ============================================================================
# deploy_vast.sh - Deploy to Vast.ai RTX 4090
# ============================================================================
# Automated deployment script for decentralized GPU marketplace
# ============================================================================

set -e

echo "=================================================="
echo "Deep MCCFR Poker AI - Vast.ai Deployment"
echo "=================================================="

# Configuration
DOCKER_IMAGE="your-dockerhub-username/poker-ai:latest"
GPU_NAME="RTX_4090"
MIN_DISK=100  # GB
MIN_BANDWIDTH=100  # Mbps
MAX_PRICE=0.50  # $/hour

# Check if vastai CLI is installed
if ! command -v vastai &> /dev/null; then
    echo "ERROR: vastai CLI not found"
    echo "Install with: pip install vastai"
    exit 1
fi

# Check if logged in
if ! vastai show instances &> /dev/null; then
    echo "ERROR: Not logged into Vast.ai"
    echo "Run: vastai set api-key YOUR_API_KEY"
    exit 1
fi

# Step 1: Build and push Docker image
echo -e "\n[1/4] Building Docker image..."
docker build -t $DOCKER_IMAGE .

echo -e "\n[2/4] Pushing to Docker Hub..."
docker push $DOCKER_IMAGE

# Step 2: Search for cheapest RTX 4090
echo -e "\n[3/4] Searching for RTX 4090 instances..."
echo "Filters:"
echo "  - GPU: $GPU_NAME"
echo "  - Disk: >= ${MIN_DISK}GB"
echo "  - Bandwidth: >= ${MIN_BANDWIDTH} Mbps"
echo "  - Max price: $${MAX_PRICE}/hour"

vastai search offers \
    "gpu_name=${GPU_NAME} disk_space>=${MIN_DISK} inet_down>=${MIN_BANDWIDTH} dph_total<${MAX_PRICE}" \
    --order='dph_total+' \
    --limit 5

echo -e "\nShowing top 5 cheapest options above."
read -p "Enter instance ID to rent (or 'q' to quit): " INSTANCE_ID

if [ "$INSTANCE_ID" = "q" ]; then
    echo "Deployment cancelled"
    exit 0
fi

# Step 3: Create instance
echo -e "\n[4/4] Creating instance..."

vastai create instance $INSTANCE_ID \
    --image $DOCKER_IMAGE \
    --disk ${MIN_DISK} \
    --env "WANDB_API_KEY=${WANDB_API_KEY}" \
    --args "--total-iterations 1000000 --checkpoint-freq 1000 --auto-resume"

echo -e "\n✓ Instance created successfully!"
echo ""
echo "Monitor training:"
echo "  vastai logs <instance_id>"
echo ""
echo "SSH into instance:"
echo "  vastai ssh-url <instance_id>"
echo ""
echo "Copy checkpoints:"
echo "  vastai copy <instance_id>:/app/checkpoints ./checkpoints"
echo ""
echo "Destroy when done:"
echo "  vastai destroy instance <instance_id>"
echo ""
