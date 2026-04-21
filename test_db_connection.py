#!/usr/bin/env python3
"""Test database connection before running the main application."""

import sys
import os
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_connection():
    """Test the database connection."""
    # Get database configuration from environment
    db_config = {
        'server': os.getenv('POSTGRES_SERVER', 'localhost'),
        'user': os.getenv('POSTGRES_USER', 'medicalai_user'),
        'password': os.getenv('POSTGRES_PASSWORD', 'medicalai_password'),
        'db': os.getenv('POSTGRES_DB', 'medicalai'),
        'port': os.getenv('POSTGRES_PORT', '5432')
    }
    
    # Build connection string
    db_url = f"postgresql://{db_config['user']}:{db_config['password']}@{db_config['server']}:{db_config['port']}/{db_config['db']}"
    
    print(f"Testing connection to database...")
    print(f"Server: {db_config['server']}:{db_config['port']}")
    print(f"Database: {db_config['db']}")
    print(f"User: {db_config['user']}")
    
    try:
        # Create engine and test connection
        engine = create_engine(db_url)
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            print("✓ Database connection successful!")
            
            # Test if we can query version
            result = conn.execute(text("SELECT version()"))
            version = result.scalar()
            print(f"✓ PostgreSQL version: {version}")
            
            # Check if we can create tables
            result = conn.execute(text("SELECT current_database(), current_user"))
            db_info = result.fetchone()
            print(f"✓ Connected to database: {db_info[0]} as user: {db_info[1]}")
            
            return True
            
    except Exception as e:
        print(f"✗ Database connection failed!")
        print(f"Error: {str(e)}")
        print("\nPossible solutions:")
        print("1. Make sure PostgreSQL is running: sudo systemctl status postgresql")
        print("2. Create the database by running: sudo -u postgres psql -f setup_database.sql")
        print("3. Check your .env file has correct credentials")
        print("4. Verify PostgreSQL is accepting connections on localhost:5432")
        return False

if __name__ == "__main__":
    success = test_connection()
    sys.exit(0 if success else 1)