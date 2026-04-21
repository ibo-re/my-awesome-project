"""
Script to add ADMIN role to a user
Usage: python add_admin_role.py <email>
"""
import sys
import os

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from database.connection import get_db
from database.models.user import User, Role, RoleEnum
from sqlalchemy.orm import Session

def add_admin_role_to_user(email: str):
    """Add ADMIN role to a user by email"""
    db = next(get_db())

    try:
        # Find the user
        user = db.query(User).filter(User.email == email).first()
        if not user:
            print(f"User with email '{email}' not found!")
            return False

        # Check if ADMIN role exists, create if not
        admin_role = db.query(Role).filter(Role.name == RoleEnum.ADMIN).first()
        if not admin_role:
            print("ADMIN role doesn't exist. Creating it...")
            admin_role = Role(name=RoleEnum.ADMIN, description="Administrator with full access")
            db.add(admin_role)
            db.commit()
            db.refresh(admin_role)
            print("✓ ADMIN role created")

        # Check if user already has ADMIN role
        if admin_role in user.roles:
            print(f"User '{email}' already has ADMIN role!")
            return True

        # Add ADMIN role to user
        user.roles.append(admin_role)
        db.commit()
        print(f"✓ ADMIN role added to user '{email}'")

        # Display user's current roles
        print(f"\nUser's current roles:")
        for role in user.roles:
            print(f"  - {role.name.value}")

        return True

    except Exception as e:
        print(f"Error: {e}")
        db.rollback()
        return False
    finally:
        db.close()

def list_all_users():
    """List all users in the database"""
    db = next(get_db())

    try:
        users = db.query(User).all()
        if not users:
            print("No users found in database!")
            return

        print("\nAll users in database:")
        print("-" * 80)
        for user in users:
            roles_str = ", ".join([role.name.value for role in user.roles]) if user.roles else "No roles"
            print(f"Email: {user.email:30} | Active: {user.is_active} | Roles: {roles_str}")
        print("-" * 80)

    except Exception as e:
        print(f"Error: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    print("=" * 80)
    print("Add ADMIN Role to User")
    print("=" * 80)

    # First, list all users
    list_all_users()

    if len(sys.argv) < 2:
        print("\nUsage: python add_admin_role.py <email>")
        print("Example: python add_admin_role.py user@example.com")
    else:
        email = sys.argv[1]
        print(f"\nAdding ADMIN role to: {email}")
        print("-" * 80)
        add_admin_role_to_user(email)
