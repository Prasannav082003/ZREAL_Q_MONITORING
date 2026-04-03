"""
Database initialization script.

Behavior:
- Connects to MySQL server
- Creates database if it does NOT exist (defaults to `4k_render`)
- Connects to the database
- Creates all tables defined in SQLAlchemy models
- Safe to run multiple times
"""

import os
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine.url import make_url
from app.database import models  # ✅ SAFE (no engine created here)

DEFAULT_DB_NAME = "4k_render"


def init_database():
    print("=" * 60)
    print("DATABASE INITIALIZATION")
    print("=" * 60)

    DATABASE_URL = os.getenv("DATABASE_URL")
    if not DATABASE_URL:
        raise RuntimeError("❌ DATABASE_URL environment variable not set")

    print(f"Database URL: {DATABASE_URL}")

    try:
        # --------------------------------------------------
        # Parse DB URL
        # --------------------------------------------------
        db_url = make_url(DATABASE_URL)
        database_name = db_url.database or DEFAULT_DB_NAME

        print(f"\nTarget database: `{database_name}`")

        # --------------------------------------------------
        # STEP 1: Connect to MySQL server (NO DATABASE)
        # --------------------------------------------------
        server_url = db_url.set(database=None)
        server_engine = create_engine(server_url, pool_pre_ping=True)

        print("\nChecking MySQL server connection...")

        with server_engine.connect() as conn:
            print("✅ Connected to MySQL server")

            print(f"\nEnsuring database exists: `{database_name}`")
            conn.execute(
                text(
                    f"""
                    CREATE DATABASE IF NOT EXISTS `{database_name}`
                    CHARACTER SET utf8mb4
                    COLLATE utf8mb4_unicode_ci
                    """
                )
            )
            print(f"✅ Database `{database_name}` is ready")

        # --------------------------------------------------
        # STEP 2: Connect WITH database
        # --------------------------------------------------
        print("\nConnecting to target database...")
        final_db_url = db_url.set(database=database_name)
        engine = create_engine(final_db_url, pool_pre_ping=True)

        with engine.connect() as conn:
            active_db = conn.execute(text("SELECT DATABASE()")).scalar()
            print(f"✅ Connected to database: {active_db}")

        # --------------------------------------------------
        # STEP 3: Create tables
        # --------------------------------------------------
        inspector = inspect(engine)
        existing_tables = inspector.get_table_names()

        print(f"\nExisting tables: {len(existing_tables)}")
        for t in existing_tables:
            print(f"  - {t}")

        print("\nCreating/updating tables...")
        models.Base.metadata.create_all(bind=engine)

        inspector = inspect(engine)
        all_tables = inspector.get_table_names()

        print("\n✅ Database initialization completed!")
        print(f"Total tables: {len(all_tables)}")

        new_tables = set(all_tables) - set(existing_tables)
        if new_tables:
            print("\n📝 Newly created tables:")
            for t in sorted(new_tables):
                print(f"  + {t}")
        else:
            print("\n📝 All tables already existed")

    except Exception as e:
        print(f"\n❌ Database initialization failed: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    init_database()
