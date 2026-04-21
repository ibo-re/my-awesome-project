# Multimodal Model Testing - Quick Start Guide

Quick guide to test your trained multimodal Alzheimer's model using the standalone Docker setup.

## Prerequisites

✅ Trained model checkpoint exists: `models/checkpoints/multimodal/best_model.pt`
✅ ADNI training data available: `~/adni-training/`
✅ Docker and Docker Compose installed
✅ PostgreSQL running on host (port 5432)

## Step 1: Build and Start the Docker Container

```bash
# Build the backend with the model
make standalone-build

# Start the services
make standalone-up

# Or do both in one command
make standalone-rebuild
```

The backend will:
1. Build the Docker image with your code
2. Start the FastAPI server
3. Auto-load the multimodal model from the checkpoint
4. Expose API on `http://localhost:8000`

## Step 2: Check the Logs

```bash
# View backend logs
make standalone-logs-backend

# You should see:
# ✓ Database connection established!
# Loading multimodal model from /app/models/checkpoints/multimodal/best_model.pt...
# ✓ Multimodal model loaded successfully on cpu
```

## Step 3: Test the API

### Quick Health Check

```bash
# Check if model is loaded
curl http://localhost:8000/api/v1/multimodal/health
```

Expected response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "service": "multimodal_inference"
}
```

### Run Integration Tests

```bash
# Install requests library if needed
pip install requests

# Run the test script
python testing/test_multimodal_api.py --base-url http://localhost:8000

# With authentication (if you have user credentials)
python testing/test_multimodal_api.py \
    --base-url http://localhost:8000 \
    --username admin \
    --password your_password
```

### Test a Prediction

```bash
# First, get authentication token
curl -X POST http://localhost:8000/api/v1/users/login \
    -H "Content-Type: application/x-www-form-urlencoded" \
    -d "username=admin&password=your_password"

# Copy the access_token from response
TOKEN="your_token_here"

# Make a prediction
curl -X POST http://localhost:8000/api/v1/multimodal/predict \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d '{
        "text": "Patient: 72 year old male. Symptoms: memory loss, confusion. Cognitive tests: MMSE: 22.",
        "image_path": "/mri-data/test/AD/123_S_4567"
    }'
```

## Step 4: Test with Real Data

If you have test data in your ADNI dataset:

```bash
# Find a test patient directory
ls ~/adni-training/test/

# Test with that patient
python testing/test_multimodal_api.py \
    --base-url http://localhost:8000 \
    --username admin \
    --password your_password \
    --text "Patient: 72 year old male. Symptoms: memory loss." \
    --image-path /mri-data/test/AD/123_S_4567
```

## Troubleshooting

### Model Not Loading

Check logs:
```bash
make standalone-logs-backend | grep -i multimodal
```

If you see "Model not loaded", check:
1. Checkpoint exists: `ls -lh models/checkpoints/multimodal/best_model.pt`
2. Environment variable: `MULTIMODAL_AUTOLOAD=true`

### Can't Access MRI Data

The MRI data is mounted at `/mri-data` inside the container.

```bash
# Check what's mounted
docker exec neuron-analysis-backend ls /mri-data

# If empty, verify the mount in docker-compose.standalone-prod.yml
# Should have: - ~/adni-training:/mri-data:ro
```

### Database Connection Issues

```bash
# Check if PostgreSQL is running on host
sudo systemctl status postgresql

# Test connection from host
psql -h localhost -U medicalai_user -d medicalai

# Check Docker can reach host
docker exec neuron-analysis-backend ping host.docker.internal
```

### Out of Memory

If the container crashes:
```bash
# Use CPU-only mode (default)
MULTIMODAL_DEVICE=cpu make standalone-rebuild

# Or increase Docker memory limit
# Docker Desktop > Settings > Resources > Memory > 4GB+
```

## Common Commands

```bash
# Rebuild and restart
make standalone-rebuild

# View logs
make standalone-logs-backend

# Stop services
make standalone-down

# Access container shell (for debugging)
make standalone-shell-backend

# Clean rebuild (slower but thorough)
make standalone-rebuild-no-cache
```

## API Endpoints Summary

All endpoints are under `http://localhost:8000/api/v1/multimodal/`

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/health` | GET | No | Check model status |
| `/model/info` | GET | Yes | Get model details |
| `/predict` | POST | Yes | Single prediction |
| `/predict/batch` | POST | Yes | Batch prediction |
| `/model/load` | POST | Admin | Load model |
| `/model/unload` | POST | Admin | Unload model |

## Next Steps

1. ✅ **Testing Direct Script**: Run `python testing/test_multimodal.py` for direct model testing (bypasses API)
2. 🔄 **Batch Processing**: Test on entire test dataset
3. 📊 **Generate Reports**: Compute confusion matrix, ROC curves
4. 🚀 **Production**: Add GPU support, monitoring, load balancing

## Need Help?

Check the full documentation:
- API details: `testing/README_MULTIMODAL_TESTING.md` (if needed)
- Training script: `training/train_multimodal.py`
- Model architecture: `models/diagnostic/clinical_bert.py` and `models/imaging/resnet3d.py`

View container logs for debugging:
```bash
make standalone-logs-backend
```
