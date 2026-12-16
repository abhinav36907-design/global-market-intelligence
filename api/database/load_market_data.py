
import pandas as pd

from pathlib import Path
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from api.database.connection import engine, Base
from api.database.models import MarketPrice


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_market_data():

    file_path = PROJECT_ROOT / "data" / "processed" / "global_market_prices.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    print("Reading market price dataset...")

    df = pd.read_csv(file_path)

    # Convert Date column into proper dates
    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    ).dt.date

    # Convert wide format into normalized format
    long_df = df.melt(
        id_vars=["Date"],
        var_name="ticker",
        value_name="close_price"
    )

    # Validate data
    if long_df.isnull().any().any():
        raise ValueError("Missing values detected. Import cancelled.")

    if (long_df["close_price"] <= 0).any():
        raise ValueError("Invalid non-positive prices detected.")

    # Prepare database records
    records = [
        {
            "date": row.Date,
            "ticker": row.ticker,
            "close_price": float(row.close_price)
        }
        for row in long_df.itertuples(index=False)
    ]

    print(f"Records prepared: {len(records)}")

    # Ensure the table exists
    Base.metadata.create_all(bind=engine)

    inserted_count = 0

    # Insert in batches, safely ignoring existing date/ticker pairs
    with engine.begin() as connection:

        for start in range(0, len(records), 5000):

            batch = records[start:start + 5000]

            statement = (
                pg_insert(MarketPrice)
                .values(batch)
                .on_conflict_do_nothing(
                    constraint="uq_market_price_date_ticker"
                )
            )

            result = connection.execute(statement)

            inserted_count += result.rowcount

    # Verify total database records
    with engine.connect() as connection:

        total_count = connection.execute(
            select(func.count()).select_from(MarketPrice)
        ).scalar_one()

    print("\nMARKET DATA IMPORT COMPLETE")
    print(f"New records inserted: {inserted_count}")
    print(f"Total records in database: {total_count}")
    print(f"Expected records: {len(records)}")


if __name__ == "__main__":
    load_market_data()
