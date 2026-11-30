"""Data ingestion: load the raw CSV into SQLite and read it back as a DataFrame."""
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict

import pandas as pd

logger = logging.getLogger(__name__)


class DataIngestor:
    """Moves the raw sensor data into a SQLite database and loads it for the pipeline.

    The project requires data to be imported through SQLite, so the CSV is first
    written to a SQLite table (once, unless `rebuild_db` is true) and every run
    reads the data back with a SQL query.
    """

    def __init__(self, config: Dict[str, Any]):
        paths, ingestion = config["paths"], config["ingestion"]
        self.csv_path = Path(paths["raw_csv"])
        self.db_path = Path(paths["sqlite_db"])
        self.table = ingestion["table_name"]
        self.rebuild_db = ingestion["rebuild_db"]
        self.timestamp_col = ingestion["timestamp_col"]
        self.timestamp_format = ingestion["timestamp_format"]
        self.dayfirst = ingestion["dayfirst"]

        if not self.table.isidentifier():
            raise ValueError(f"Invalid SQLite table name in config: {self.table!r}")

    def _table_exists(self, conn: sqlite3.Connection) -> bool:
        """Return True if the raw-data table already exists in the database."""
        query = "SELECT name FROM sqlite_master WHERE type='table' AND name=?"
        return conn.execute(query, (self.table,)).fetchone() is not None

    def build_database(self) -> None:
        """Create (or refresh) the SQLite table from the raw CSV file."""
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Raw data not found: {self.csv_path.resolve()}")

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn:
            if self._table_exists(conn) and not self.rebuild_db:
                logger.info("Using existing SQLite table '%s' in %s", self.table, self.db_path)
                return
            df = pd.read_csv(self.csv_path)
            df.to_sql(self.table, conn, if_exists="replace", index=False)
            logger.info("Loaded %d rows from %s into SQLite table '%s'",
                        len(df), self.csv_path, self.table)

    def load(self) -> pd.DataFrame:
        """Build the database if needed, query all readings and parse timestamps."""
        self.build_database()
        with closing(sqlite3.connect(self.db_path)) as conn:
            df = pd.read_sql_query(f"SELECT * FROM {self.table}", conn)

        # format="mixed" + dayfirst handles both ISO and Excel-saved timestamps (EDA §3.2)
        df[self.timestamp_col] = pd.to_datetime(
            df[self.timestamp_col], format=self.timestamp_format, dayfirst=self.dayfirst
        )
        logger.info("Ingested %d rows x %d columns", *df.shape)
        return df
