
from api.database.connection import engine, Base
from api.database.models import MarketPrice, Asset


def initialize_database():
    Base.metadata.create_all(bind=engine)
    print("Database tables initialized successfully.")


if __name__ == "__main__":
    initialize_database()
