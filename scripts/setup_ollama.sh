#!/bin/bash
# Setup script for Ollama - pulls the required model on first run

set -e

echo "🤖 Ollama Setup Script"
echo "====================="

# Configuration
OLLAMA_HOST="${OLLAMA_HOST:-localhost}"
OLLAMA_PORT="${OLLAMA_PORT:-11434}"
OLLAMA_MODEL="${OLLAMA_MODEL:-llama3.2:3b}"
OLLAMA_URL="http://${OLLAMA_HOST}:${OLLAMA_PORT}"

# Wait for Ollama service to be ready
echo "⏳ Waiting for Ollama service at ${OLLAMA_URL}..."
max_attempts=30
attempt=0

while [ $attempt -lt $max_attempts ]; do
    if curl -s "${OLLAMA_URL}/api/tags" > /dev/null 2>&1; then
        echo "✅ Ollama service is ready!"
        break
    fi
    attempt=$((attempt + 1))
    echo "   Attempt $attempt/$max_attempts..."
    sleep 2
done

if [ $attempt -eq $max_attempts ]; then
    echo "❌ Ollama service not available after ${max_attempts} attempts"
    echo "   Please check if Ollama container is running:"
    echo "   docker-compose -f docker-compose.standalone-prod.yml ps ollama"
    exit 1
fi

# Check if model is already pulled
echo ""
echo "📦 Checking if model ${OLLAMA_MODEL} is available..."

if curl -s "${OLLAMA_URL}/api/tags" | grep -q "\"${OLLAMA_MODEL}\""; then
    echo "✅ Model ${OLLAMA_MODEL} is already available!"
else
    echo "📥 Pulling model ${OLLAMA_MODEL}..."
    echo "   This may take a few minutes depending on your internet speed..."
    echo ""

    # Pull the model
    docker exec neuron-analysis-ollama ollama pull "${OLLAMA_MODEL}"

    if [ $? -eq 0 ]; then
        echo ""
        echo "✅ Model ${OLLAMA_MODEL} pulled successfully!"
    else
        echo ""
        echo "❌ Failed to pull model ${OLLAMA_MODEL}"
        exit 1
    fi
fi

# List available models
echo ""
echo "📋 Available Ollama models:"
curl -s "${OLLAMA_URL}/api/tags" | python3 -m json.tool | grep '"name"' || echo "   (Unable to list models)"

echo ""
echo "🎉 Ollama setup complete!"
echo ""
echo "You can now use Ollama for:"
echo "  • Natural language diagnosis explanations"
echo "  • Medical Q&A with context awareness"
echo "  • Follow-up questions about diagnoses"
echo ""
echo "To test Ollama, try:"
echo "  curl ${OLLAMA_URL}/api/generate -d '{\"model\":\"${OLLAMA_MODEL}\",\"prompt\":\"Hello\"}'"
