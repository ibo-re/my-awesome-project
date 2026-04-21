#!/bin/bash
# quick_start_training.sh
# Quick start script to test the training pipeline with synthetic data

set -e  # Exit on error

echo "============================================================"
echo "  Medical AI Training - Quick Start"
echo "============================================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Step 1: Generate synthetic data
echo -e "${BLUE}Step 1: Generating synthetic training data...${NC}"
echo ""
python3 training/generate_synthetic_data.py --all \
    --num_mri_train 50 \
    --num_mri_val 10 \
    --num_mri_test 10 \
    --num_clinical_train 500 \
    --num_clinical_val 100 \
    --num_clinical_test 100

echo ""
echo -e "${GREEN}✓ Synthetic data generated${NC}"
echo ""

# Step 2: Ask user which model to train
echo -e "${YELLOW}Step 2: Select model to train${NC}"
echo ""
echo "Which model would you like to train?"
echo "  1) UNet3D (MRI Segmentation) - Fast (~5-10 min)"
echo "  2) BioGPT (Diagnostic Text) - Medium (~15-30 min)"
echo "  3) Both models"
echo "  4) Skip training (just generate data)"
echo ""
read -p "Enter your choice [1-4]: " choice

case $choice in
    1)
        echo ""
        echo -e "${BLUE}Training UNet3D model...${NC}"
        echo ""
        python3 training/train_unet3d.py \
            --data_dir data/mri_segmentation \
            --checkpoint_dir models/checkpoints/imaging \
            --epochs 5 \
            --batch_size 2 \
            --learning_rate 0.001 \
            --experiment_name quickstart_unet3d
        echo ""
        echo -e "${GREEN}✓ UNet3D training complete!${NC}"
        ;;
    2)
        echo ""
        echo -e "${BLUE}Training BioGPT model...${NC}"
        echo ""
        python3 training/train_biogpt.py \
            --data_dir data/diagnostic_text \
            --checkpoint_dir models/checkpoints/diagnostic \
            --epochs 3 \
            --batch_size 4 \
            --learning_rate 0.0001 \
            --experiment_name quickstart_biogpt
        echo ""
        echo -e "${GREEN}✓ BioGPT training complete!${NC}"
        ;;
    3)
        echo ""
        echo -e "${BLUE}Training UNet3D model...${NC}"
        echo ""
        python3 training/train_unet3d.py \
            --data_dir data/mri_segmentation \
            --checkpoint_dir models/checkpoints/imaging \
            --epochs 5 \
            --batch_size 2 \
            --learning_rate 0.001 \
            --experiment_name quickstart_unet3d

        echo ""
        echo -e "${GREEN}✓ UNet3D training complete!${NC}"
        echo ""

        echo -e "${BLUE}Training BioGPT model...${NC}"
        echo ""
        python3 training/train_biogpt.py \
            --data_dir data/diagnostic_text \
            --checkpoint_dir models/checkpoints/diagnostic \
            --epochs 3 \
            --batch_size 4 \
            --learning_rate 0.0001 \
            --experiment_name quickstart_biogpt

        echo ""
        echo -e "${GREEN}✓ BioGPT training complete!${NC}"
        ;;
    4)
        echo ""
        echo -e "${YELLOW}Skipping training. Data is ready at:${NC}"
        echo "  - data/mri_segmentation/"
        echo "  - data/diagnostic_text/"
        ;;
    *)
        echo "Invalid choice. Exiting."
        exit 1
        ;;
esac

echo ""
echo "============================================================"
echo -e "${GREEN}  Quick Start Complete!${NC}"
echo "============================================================"
echo ""
echo "What's next?"
echo ""
echo "1. View training logs with TensorBoard:"
echo "   tensorboard --logdir logs/training/"
echo ""
echo "2. Check saved checkpoints:"
echo "   ls -lh models/checkpoints/imaging/"
echo "   ls -lh models/checkpoints/diagnostic/"
echo ""
echo "3. Train with real data (see data/DATA_COLLECTION_GUIDE.md):"
echo "   python3 training/train_unet3d.py --config configs/unet3d_config.yaml"
echo "   python3 training/train_biogpt.py --config configs/biogpt_config.yaml"
echo ""
echo "4. Evaluate trained models:"
echo "   python3 training/evaluate_models.py"
echo ""
echo "============================================================"
