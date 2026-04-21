-- Create database for MedicalAI project
CREATE DATABASE medicalai;

-- Create a dedicated user for the application
CREATE USER medicalai_user WITH PASSWORD 'medicalai_password';

-- Grant all privileges on the database to the user
GRANT ALL PRIVILEGES ON DATABASE medicalai TO medicalai_user;

-- Connect to the medicalai database
\c medicalai;

-- Grant schema privileges
GRANT ALL ON SCHEMA public TO medicalai_user;