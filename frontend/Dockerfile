# Development stage
FROM node:20-alpine AS development

WORKDIR /app

# Copy package files
COPY package.json yarn.lock ./

# Install dependencies
RUN yarn install --frozen-lockfile

# Copy application code
COPY . .

# Expose the development port
EXPOSE 3000

# Start development server
CMD ["yarn", "dev"]

# Build stage
FROM node:20-alpine AS builder

WORKDIR /app

# Declare build arguments for Next.js public env vars (values come from docker-compose)
ARG NEXT_PUBLIC_API_URL
ARG NEXT_PUBLIC_WS_HOST

# Make them available as environment variables during build
ENV NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL}
ENV NEXT_PUBLIC_WS_HOST=${NEXT_PUBLIC_WS_HOST}

# Copy package files
COPY package.json yarn.lock ./

# Install dependencies
RUN yarn install --frozen-lockfile

# Copy application code
COPY . .

# Build the application (will bake in the NEXT_PUBLIC_ env vars)
RUN yarn build

# Production stage
FROM node:20-alpine AS production

WORKDIR /app

# Set NODE_ENV
ENV NODE_ENV=production

# Copy the standalone output from builder
# This includes minimal node_modules and server
COPY --from=builder /app/.next/standalone ./

# Copy static files (required for runtime)
COPY --from=builder /app/.next/static ./.next/static

# Copy public folder
COPY --from=builder /app/public ./public

# Set hostname and port
ENV HOSTNAME="0.0.0.0"
ENV PORT=3000

# Start the standalone server (no yarn/npm needed)
CMD ["node", "server.js"]
