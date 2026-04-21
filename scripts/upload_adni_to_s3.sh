#!/bin/bash
# Upload ADNI data to S3 and train from S3

# ============================================
# STEP 1: Configure AWS credentials
# ============================================
# Option A: Set environment variables
# export AWS_ACCESS_KEY_ID="your-access-key"
# export AWS_SECRET_ACCESS_KEY="your-secret-key"
# export AWS_DEFAULT_REGION="us-east-1"

# Option B: Use AWS CLI to configure
# aws configure

# ============================================
# STEP 2: Create S3 bucket (if needed)
# ============================================
BUCKET_NAME="your-adni-bucket"
REGION="us-east-1"

# Create bucket (uncomment to run)
# aws s3 mb s3://$BUCKET_NAME --region $REGION

# ============================================
# STEP 3: Upload your ADNI data to S3
# ============================================

# Upload MRI data
echo "Uploading MRI data to S3..."
python training/s3_data_loader.py upload \
    --local_dir data/mri_segmentation \
    --bucket $BUCKET_NAME \
    --prefix adni/mri

# Upload clinical text data
echo "Uploading clinical text data to S3..."
aws s3 sync data/diagnostic_text s3://$BUCKET_NAME/adni/clinical/

# Upload ADNIMERGE metadata
echo "Uploading metadata..."
aws s3 cp data/raw/ADNIMERGE.csv s3://$BUCKET_NAME/adni/metadata/

# ============================================
# STEP 4: Verify upload
# ============================================
echo "Verifying S3 contents..."
python training/s3_data_loader.py test \
    --bucket $BUCKET_NAME \
    --prefix adni/mri

# ============================================
# STEP 5: Train from S3
# ============================================
echo "Starting training from S3..."
python training/train_unet3d.py \
    --data_source s3 \
    --s3_bucket $BUCKET_NAME \
    --s3_prefix adni/mri \
    --epochs 50 \
    --batch_size 4

echo "Done!"
