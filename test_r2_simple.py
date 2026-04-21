#!/usr/bin/env python3
"""
Simple test script to verify R2 bucket connection without full app dependencies
"""
import os
import sys
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_r2_connection():
    """Test connection to Cloudflare R2 bucket"""
    print("=" * 60)
    print("Testing Cloudflare R2 Connection")
    print("=" * 60)

    # Get R2 credentials from environment
    r2_access_key_id = os.getenv('R2_ACCESS_KEY_ID')
    r2_secret_access_key = os.getenv('R2_SECRET_ACCESS_KEY')
    r2_endpoint_raw = os.getenv('R2_ENDPOINT')
    r2_bucket = os.getenv('R2_BUCKET')

    # Parse endpoint to extract base URL and base path
    # Format: https://ACCOUNT_ID.r2.cloudflarestorage.com/base-path
    r2_endpoint = r2_endpoint_raw
    base_path = ""

    if r2_endpoint and '/' in r2_endpoint.split('://')[-1]:
        # Extract base path from endpoint (e.g., "test-tr")
        parts = r2_endpoint.split('/')
        r2_endpoint = '/'.join(parts[:3])  # https://ACCOUNT_ID.r2.cloudflarestorage.com
        base_path = '/'.join(parts[3:])  # test-tr
        print(f"\n📁 Using base path in bucket: /{base_path}")

    print("\n📋 Configuration:")
    print(f"  Bucket: {r2_bucket}")
    print(f"  Endpoint: {r2_endpoint}")
    print(f"  Access Key: {r2_access_key_id[:10]}..." if r2_access_key_id else "  Access Key: Not set")

    if not all([r2_access_key_id, r2_secret_access_key, r2_endpoint, r2_bucket]):
        print("\n❌ ERROR: R2 credentials not fully configured!")
        print("Please set the following in .env file:")
        if not r2_access_key_id:
            print("  - R2_ACCESS_KEY_ID")
        if not r2_secret_access_key:
            print("  - R2_SECRET_ACCESS_KEY")
        if not r2_endpoint:
            print("  - R2_ENDPOINT")
        if not r2_bucket:
            print("  - R2_BUCKET")
        return False

    try:
        # Create S3 client for R2
        s3_client = boto3.client(
            's3',
            aws_access_key_id=r2_access_key_id,
            aws_secret_access_key=r2_secret_access_key,
            endpoint_url=r2_endpoint,
            region_name='auto'
        )

        print("\n🔗 Testing bucket access...")

        # Test 1: List buckets
        try:
            response = s3_client.list_buckets()
            print(f"✅ Successfully connected to R2")
            buckets = [b['Name'] for b in response.get('Buckets', [])]
            print(f"  Available buckets: {buckets}")
        except ClientError as e:
            print(f"⚠️  Could not list buckets: {e}")

        # Test 2: Check if target bucket exists and is accessible
        try:
            s3_client.head_bucket(Bucket=r2_bucket)
            print(f"✅ Bucket '{r2_bucket}' exists and is accessible")
        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', '')
            if error_code == '404':
                print(f"❌ Bucket '{r2_bucket}' does not exist")
                return False
            elif error_code == '403':
                print(f"❌ Access denied to bucket '{r2_bucket}'")
                return False
            else:
                print(f"❌ Error accessing bucket: {e}")
                return False

        # Test 3: Try to list objects (even if empty)
        try:
            response = s3_client.list_objects_v2(Bucket=r2_bucket, MaxKeys=5)
            object_count = response.get('KeyCount', 0)
            print(f"✅ Can list objects in bucket (found {object_count} objects)")
            if object_count > 0:
                print(f"  Sample objects: {[obj['Key'] for obj in response.get('Contents', [])]}")
        except ClientError as e:
            print(f"❌ Cannot list objects: {e}")
            return False

        # Test 4: Upload a test file
        test_content = b"Test file from neuron-analysis system - R2 connection test"
        # Add base path if it exists
        if base_path:
            test_key = f"{base_path}/test/connection_test.txt"
        else:
            test_key = "test/connection_test.txt"

        try:
            s3_client.put_object(
                Bucket=r2_bucket,
                Key=test_key,
                Body=test_content,
                ContentType='text/plain'
            )
            print(f"✅ Successfully uploaded test file: {test_key}")
        except ClientError as e:
            print(f"❌ Failed to upload test file: {e}")
            return False

        # Test 5: Download the test file
        try:
            response = s3_client.get_object(Bucket=r2_bucket, Key=test_key)
            downloaded_content = response['Body'].read()
            if downloaded_content == test_content:
                print(f"✅ Successfully downloaded and verified test file")
            else:
                print(f"⚠️  Downloaded content doesn't match uploaded content")
        except ClientError as e:
            print(f"❌ Failed to download test file: {e}")
            return False

        # Test 6: Generate presigned URL
        try:
            url = s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': r2_bucket, 'Key': test_key},
                ExpiresIn=3600
            )
            print(f"✅ Successfully generated presigned URL")
            print(f"  URL (first 100 chars): {url[:100]}...")
        except ClientError as e:
            print(f"❌ Failed to generate presigned URL: {e}")
            return False

        # Test 7: Delete the test file
        try:
            s3_client.delete_object(Bucket=r2_bucket, Key=test_key)
            print(f"✅ Successfully deleted test file")
        except ClientError as e:
            print(f"⚠️  Failed to delete test file: {e}")

        print("\n" + "=" * 60)
        print("✅ All R2 connection tests passed!")
        print("=" * 60)
        print("\nYour application is ready to use R2 for file storage.")
        print(f"Files will be stored in bucket: {r2_bucket}")
        return True

    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_r2_connection()
    sys.exit(0 if success else 1)
