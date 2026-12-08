
from sqlalchemy import text
from api.database.connection import engine

try:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT version();"))
        version = result.fetchone()

        print("DATABASE CONNECTION SUCCESSFUL")
        print("PostgreSQL version:")
        print(version[0])

except Exception as error:
    print("DATABASE CONNECTION FAILED")
    print(error)
