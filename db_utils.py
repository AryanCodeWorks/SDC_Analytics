import mysql.connector
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re
import os
from dotenv import load_dotenv
from functools import lru_cache
from io import StringIO
import json
import time
from datetime import datetime
from sqlalchemy import create_engine
from openai import AzureOpenAI
import logging
import pyarrow as pa
import pyarrow.ipc as ipc
from typing import Iterator, Dict, Any, Optional, List, Tuple
import numpy as np
import uuid
import sqlite3

# Load environment variables from .env file
load_dotenv()

def get_current_datetime_info() -> str:
    """Return formatted current date/time info for LLM prompts."""
    now = datetime.now()
    day_name = now.strftime("%A")
    month_name = now.strftime("%B")
    return (
        f"Current Date & Time: {now.strftime('%Y-%m-%d %H:%M:%S')} ({day_name})\n"
        f"Year: {now.year}, Month: {now.month} ({month_name}), Day: {now.day}"
    )

# --- Configuration ---

# --- Database Configuration ---
DATABASES_DIR = "database"
# CRITICAL: ACTIVE_DATABASE is NULL to force explicit db_name parameters
# Using ACTIVE_DATABASE without explicit db_name will cause AttributeError
# This is INTENTIONAL to prevent cross-user database mixing
ACTIVE_DATABASE = None  # PERMANENTLY DISABLED - Forces explicit db_name
SQLITE_DB_FILE = None  # PERMANENTLY DISABLED - Paths computed per-database

# --- GPT Configuration ---
GPT_KEY = os.getenv('AZURE_GPT_API_KEY')
GPT_ENDPOINT = os.getenv('AZURE_GPT_ENDPOINT')
DEPLOYMENT_NAME = os.getenv('AZURE_GPT_DEPLOYMENT_NAME')

client = AzureOpenAI(
    api_key=GPT_KEY,
    api_version=os.getenv('AZURE_GPT_API_VERSION', '2024-05-01-preview'),
    azure_endpoint=GPT_ENDPOINT
)


# --- Logging ---
LOGS_DIR = 'logs'
os.makedirs(LOGS_DIR, exist_ok=True)

# --- Database Connection Caching ---
# Per-database engine cache: key = db_name, value = (db_type, engine)
_db_engine_cache = {}

# --- Categorical Contexts Cache ---
# key: db_name, value: (contexts, content)
_categorical_contexts_cache = {}

def log_llm_interaction(log_file, prompt, response_text):
    """Appends a structured log of an LLM interaction to a JSON file."""
    log_path = os.path.join(LOGS_DIR, log_file)
    new_log_entry = {
        'timestamp': datetime.now().isoformat(),
        'prompt': prompt,
        'response': response_text
    }

    try:
        # Read existing logs if the file exists, otherwise start with an empty list
        if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
            with open(log_path, 'r') as f:
                logs = json.load(f)
        else:
            logs = []
        
        logs.append(new_log_entry)

        with open(log_path, 'w') as f:
            json.dump(logs, f, indent=2)
    except Exception as e:
        print(f"Error writing to log file {log_path}: {e}")

# --- NEW MULTI-USER SAFE DATABASE FUNCTIONS ---

def get_db_type_and_engine_for_db(db_name: str):
    """
    Detects the database environment and returns the type and SQLAlchemy engine for a specific db_name.
    This replaces the global ACTIVE_DATABASE approach with per-database detection.
    
    Args:
        db_name: Database folder name (e.g., 'gerdau_mock_data', 'analytics')
        
    Returns:
        tuple: (db_type, engine) where db_type is 'sqlite' or 'mysql'
    """
    # Check cache first
    if db_name in _db_engine_cache:
        return _db_engine_cache[db_name]
    
    sqlite_db_file = os.path.join(DATABASES_DIR, db_name, f"{db_name}.db")
    
    # Prioritize local SQLite if it exists
    if os.path.exists(sqlite_db_file):
        logging.info(f"DB_UTILS: Local '{sqlite_db_file}' found for '{db_name}'. Using SQLite.")
        engine = create_engine(f"sqlite:///{sqlite_db_file}")
        _db_engine_cache[db_name] = ('sqlite', engine)
        return 'sqlite', engine

    # Otherwise, attempt to connect to Railway MySQL
    # NOTE: MySQL env vars are global, not per-database
    db_host = os.getenv("DB_HOST")
    db_user = os.getenv("DB_USER")
    db_pass = os.getenv("DB_PASSWORD")
    db_mysql_name = os.getenv("DB_NAME")

    if all([db_host, db_user, db_pass, db_mysql_name]):
        logging.info(f"DB_UTILS: Railway MySQL env vars found for '{db_name}'. Attempting connection.")
        try:
            connection_string = f"mysql+pymysql://{db_user}:{db_pass}@{db_host}/{db_mysql_name}"
            engine = create_engine(connection_string)
            # Test connection
            with engine.connect() as conn:
                logging.info(f"DB_UTILS: Successfully connected to Railway MySQL for '{db_name}'.")
            _db_engine_cache[db_name] = ('mysql', engine)
            return 'mysql', engine
        except Exception as e:
            logging.error(f"DB_UTILS: MySQL connection failed for '{db_name}': {e}. Falling back to SQLite.")
            # Fallback to SQLite
            engine = create_engine(f"sqlite:///{sqlite_db_file}")
            _db_engine_cache[db_name] = ('sqlite', engine)
            return 'sqlite', engine
    else:
        # Default to SQLite if no env vars are found
        logging.info(f"DB_UTILS: No Railway env vars found for '{db_name}'. Defaulting to SQLite.")
        engine = create_engine(f"sqlite:///{sqlite_db_file}")
        _db_engine_cache[db_name] = ('sqlite', engine)
        return 'sqlite', engine

# --- Database Functions ---

def stream_query(sql: str, db_name: str = None, params: Optional[Dict[str, Any]] = None) -> Iterator[Dict[str, Any]]:
    """
    Execute SQL using a server-side/streaming cursor.
    Yield rows one at a time as dictionaries.
    
    Args:
        sql: SQL query to execute
        db_name: Database name (e.g., 'gerdau_mock_data'). REQUIRED - no fallback to ACTIVE_DATABASE.
        params: Optional query parameters
        
    Yields:
        Row as dictionary
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent cross-user contamination
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in stream_query. Do not use ACTIVE_DATABASE.")
    
    db_type, db_engine = get_db_type_and_engine_for_db(db_name)
    
    start_time = time.time()
    row_count = 0
    request_id = str(uuid.uuid4())
    conn = None
    cur = None
    
    try:
        conn = db_engine.raw_connection()  # db_engine is from get_db_type_and_engine_for_db(db_name)
        cur = conn.cursor()
        
        # Preprocess query for compatibility
        processed_sql = _preprocess_query(sql, db_type)
        
        cur.execute(processed_sql, params or {})
        colnames = [c[0] for c in cur.description]
        
        logging.info("Stream query started", extra={
            "request_id": request_id,
            "db_name": db_name,
            "sql": processed_sql,
            "start_time": start_time
        })
        
        for row in cur:
            row_count += 1
            yield dict(zip(colnames, row))
            
            if row_count % 10000 == 0:
                logging.info("Stream progress", extra={
                    "request_id": request_id,
                    "db_name": db_name,
                    "rows_processed": row_count,
                    "elapsed_seconds": time.time() - start_time
                })
                
    except Exception as e:
        logging.error("Stream query error", extra={
            "request_id": request_id,
            "db_name": db_name,
            "error": str(e),
            "sql": sql,
            "params": params
        })
        raise
        
    finally:
        if cur:
            cur.close()
        if conn:
            conn.close()
            
        duration = time.time() - start_time
        logging.info("Stream query completed", extra={
            "request_id": request_id,
            "db_name": db_name,
            "total_rows": row_count,
            "duration_seconds": duration,
            "rows_per_second": row_count / duration if duration > 0 else 0
        })

def stream_to_arrow(sql: str, db_name: str = None, params: Optional[Dict[str, Any]] = None, batch_size: int = 10000) -> Iterator[bytes]:
    """
    Stream query results as Arrow record batches.
    
    Args:
        sql: SQL query to execute
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        params: Optional query parameters
        batch_size: Number of rows per batch
        
    Yields:
        Arrow record batch as bytes
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent cross-user contamination
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in stream_to_arrow. Do not use ACTIVE_DATABASE.")
    
    colnames = None
    schema = None
    rows = []
    row_count = 0
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    try:
        for row in stream_query(sql, db_name=db_name, params=params):
            row_count += 1
            if colnames is None:
                colnames = list(row.keys())
            rows.append(row)
            
            if len(rows) == batch_size:
                table = pa.Table.from_pylist(rows)
                if schema is None:
                    schema = table.schema
                    logging.info("Arrow stream started", extra={
                        "request_id": request_id,
                        "db_name": db_name,
                        "schema": str(schema),
                        "batch_size": batch_size
                    })
                    
                writer = ipc.RecordBatchStreamWriter(
                    sink := pa.BufferOutputStream(),
                    schema
                )
                writer.write_table(table)
                writer.close()
                yield sink.getvalue().to_pybytes()
                rows.clear()
                
                logging.info("Arrow batch completed", extra={
                    "request_id": request_id,
                    "db_name": db_name,
                    "rows_processed": row_count,
                    "elapsed_seconds": time.time() - start_time
                })
        
        # Send remaining rows
        if rows:
            table = pa.Table.from_pylist(rows)
            writer = ipc.RecordBatchStreamWriter(
                sink := pa.BufferOutputStream(),
                schema or table.schema
            )
            writer.write_table(table)
            writer.close()
            yield sink.getvalue().to_pybytes()
            
    except Exception as e:
        logging.error("Arrow stream error", extra={
            "request_id": request_id,
            "db_name": db_name,
            "error": str(e),
            "sql": sql,
            "rows_processed": row_count
        })
        raise
        
    finally:
        duration = time.time() - start_time
        logging.info("Arrow stream completed", extra={
            "request_id": request_id,
            "db_name": db_name,
            "total_rows": row_count,
            "total_batches": (row_count + batch_size - 1) // batch_size,
            "duration_seconds": duration,
            "rows_per_second": row_count / duration if duration > 0 else 0
        })

def get_db_type_and_engine():
    """
    DEPRECATED: This function is DISABLED to prevent cross-user contamination.
    ALWAYS use get_db_type_and_engine_for_db(db_name) instead.
    
    Raises:
        RuntimeError: Always, to force use of get_db_type_and_engine_for_db(db_name)
    """
    raise RuntimeError(
        "FATAL: get_db_type_and_engine() is disabled. "
        "You MUST use get_db_type_and_engine_for_db(db_name) instead. "
        "This prevents global state contamination in multi-user scenarios."
    )

# CRITICAL: DO NOT create global engine at module load time
# This was causing cross-user database mixing
DB_TYPE = None  # Will raise error if used
db_engine = None  # Will raise error if used

def list_databases() -> list:
    """Return a list of available database folder names under DATABASES_DIR."""
    try:
        entries = [name for name in os.listdir(DATABASES_DIR)
                   if os.path.isdir(os.path.join(DATABASES_DIR, name))]
        return sorted(entries)
    except Exception as e:
        print(f"DB_UTILS: Error listing databases: {e}")
        return []


def filter_selected_tables(all_tables: List[str], selected_tables: Optional[List[str]] = None) -> Tuple[List[str], bool]:
    """Filter a list of available tables to those the user has selected.

    Args:
        all_tables: List of table names available in the DB.
        selected_tables: Optional list of user-selected table names (from session).

    Returns:
        A tuple of (tables_to_return, has_selection_flag).
    """
    try:
        if not selected_tables:
            # No selection, return all tables
            print(f"📌 filter_selected_tables: No selection, returning all {len(all_tables)} tables")
            return all_tables, False

        # Only return tables present both in DB and in selected list
        tables = [t for t in all_tables if t in selected_tables]
        print(f"📌 filter_selected_tables: Filtering {len(all_tables)} tables down to {len(tables)} selected: {tables}")
        return tables, True
    except Exception as e:
        logging.error(f"filter_selected_tables error: {e}")
        # On error, fall back to returning all tables and indicate no selection
        return all_tables, False


def persist_selected_tables(tables: List[str], db_name: str = None):
    """Persist the user's selected tables to a JSON file under the specified database folder.

    This provides a fallback when session cookies are not preserved by the client.
    
    Args:
        tables: List of selected table names
        db_name: Database name (required - no fallback to ACTIVE_DATABASE)
    """
    if db_name is None:
        raise ValueError("CRITICAL: db_name is required in persist_selected_tables. Do not use ACTIVE_DATABASE.")
    try:
        path = os.path.join(DATABASES_DIR, db_name, 'selected_tables.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(tables or [], f)
        logging.info(f"✅ DEBUG: select_tables persisted to disk for DB {db_name}")
    except Exception as e:
        logging.error(f"Failed to persist selected tables for {db_name}: {e}")


def load_persisted_selected_tables(db_name: str = None) -> List[str]:
    """Load persisted selected tables for the specified database, or empty list if none.
    
    Args:
        db_name: Database name (required - no fallback to ACTIVE_DATABASE)
        
    Returns:
        List of persisted table names or empty list
    """
    if db_name is None:
        raise ValueError("CRITICAL: db_name is required in load_persisted_selected_tables. Do not use ACTIVE_DATABASE.")
    try:
        path = os.path.join(DATABASES_DIR, db_name, 'selected_tables.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
    except Exception as e:
        logging.error(f"Failed to load persisted selected tables for {db_name}: {e}")
    return []


def set_active_database(name: str) -> str:
    """DEPRECATED: This function is disabled.
    
    Database selection MUST be done via Flask session at app.py level:
        session['current_database'] = db_name
        session.modified = True
    
    Then pass db_name explicitly to all db_utils functions.
    
    Raises:
        RuntimeError: Always, to force use of session-based database management
    """
    raise RuntimeError(
        "FATAL: set_active_database() is disabled. "
        "Use Flask session instead: session['current_database'] = db_name"
    )

def check_db_connection(db_name: str = None) -> bool:
    """Check if a connection can be established with the specified database.
    
    Args:
        db_name: Database name (required)
        
    Returns:
        True if connection successful, False otherwise
    """
    if db_name is None:
        raise ValueError("CRITICAL: db_name is required in check_db_connection")
    try:
        _, engine = get_db_type_and_engine_for_db(db_name)
        if not engine:
            return False
        with engine.connect() as conn:
            return True
    except Exception:
        return False

def _fix_malformed_cte(query):
    """
    Detects and fixes a common LLM mistake where a CTE is not properly formatted.
    Pattern: (SELECT ... FROM ...) ) SELECT ... FROM SomeAlias
    Fix:     WITH SomeAlias AS (SELECT ... FROM ...) SELECT ...
    """
    # This regex is designed to find a common LLM mistake where it generates a subquery
    # but then tries to reference it like a CTE.
    # Pattern: SELECT ... FROM ... ) SELECT ... FROM SomeAlias
    # It captures:
    # 1. The inner query (the part before the misplaced parenthesis).
    # 2. The outer query body (the part after the second SELECT).
    # 3. The alias name used in the outer query's FROM clause.
    pattern = re.compile(
        r"^\s*(SELECT.*?)\s*\)\s*SELECT(.*?FROM\s+`?(\w+)`?.*)$",
        re.DOTALL | re.IGNORECASE
    )
    match = pattern.search(query)

    if match:
        inner_query, outer_query_body, cte_alias = match.groups() # Unpack all three groups
        # Reconstruct the query with the correct WITH clause
        fixed_query = f"WITH {cte_alias} AS ({inner_query.strip()}) SELECT {outer_query_body.strip()}"
        print(f"DB_UTILS: Malformed CTE detected and fixed.")
        return fixed_query
    return query

def _preprocess_query(query, db_type):
    """Translates MySQL functions to SQLite-compatible versions if needed."""
    if db_type == 'sqlite':
        # Replace MySQL date functions with SQLite equivalents
        replacements = [
            (r'julianCAST\s*\((.*?)\)', r'julianday(\1)'),
            (r'DATE_FORMAT\s*\((.*?),\s*[\'"]%Y-%m[\'"]\)', r"strftime('%Y-%m', \1)"),
            (r'DATE_FORMAT\s*\((.*?),\s*[\'"]%Y[\'"]\)', r"strftime('%Y', \1)"),
            (r'DATEDIFF\s*\((.*?),(.*?)\)', r'julianday(\2) - julianday(\1)'),
            (r'DATE_ADD\s*\((.*?),\s*INTERVAL\s*(\d+)\s*DAY\)', r"datetime(\1, '+\2 days')"),
            (r'DATE_SUB\s*\((.*?),\s*INTERVAL\s*(\d+)\s*DAY\)', r"datetime(\1, '-\2 days')"),
            (r'CAST\s*\((.*?)\s+AS\s+DATE\)', r'date(\1)'),
            # Add more function translations as needed
        ]
        
        modified_query = query
        for pattern, replacement in replacements:
            modified_query = re.sub(pattern, replacement, modified_query, flags=re.IGNORECASE)
            
        # Ensure date literals are properly quoted
        date_literals = ['now', 'today', 'yesterday', 'tomorrow']
        for literal in date_literals:
            modified_query = re.sub(
                fr'\b{literal}\b(?![\'"])',  # Match unquoted literals
                f"'{literal}'",
                modified_query,
                flags=re.IGNORECASE
            )
            
        return modified_query
            
    
    query = _fix_malformed_cte(query)
    if db_type == 'sqlite':
        # Rewrite STDDEV/AVG combinations to SQLite-compatible expressions
        def rewrite_stddev_for_sqlite(q: str) -> str:
            """Replace occurrences of AVG(col) + k * STDDEV(col) with a safe
            subquery that computes avg and stddev using SUM/COUNT (no nested aggregates).
            Example replacement target:
              AVG(aged_days) + 2 * STDDEV(aged_days)
            Replacement (assuming table `gln_open_orders_aging_audit`):
              (SELECT sub.avg_col + 2 * sub.std_col FROM (
                   SELECT AVG(aged_days) AS avg_col,
                          CASE WHEN COUNT(aged_days) > 1 THEN
                              sqrt((SUM(aged_days*aged_days) - SUM(aged_days)*SUM(aged_days)/COUNT(aged_days)) / (COUNT(aged_days)-1))
                          ELSE 0 END AS std_col
                   FROM gln_open_orders_aging_audit
               ) AS sub)
            This function attempts to infer the main table from the outer FROM clause.
            """
            pattern = re.compile(
                r"AVG\(\s*(?P<col>[^)]+?)\s*\)\s*\+\s*(?P<k>[0-9]*\.?[0-9]+)\s*\*\s*STDDEV\(\s*(?P=col)\s*\)",
                flags=re.IGNORECASE
            )

            def find_main_table(qtext: str) -> str:
                # Find the first FROM <table> occurrence in the main query
                m = re.search(r"FROM\s+([`\"]?)(?P<table>\w+)\1(?:\s+AS\s+\w+|\s+\w+)?", qtext, flags=re.IGNORECASE)
                return m.group('table') if m else None

            main_table = find_main_table(q)

            def _replace(m: re.Match) -> str:
                col = m.group('col').strip()
                k = m.group('k')
                tbl = main_table or ''
                # Build safe stddev formula using sum/count to avoid nested aggregates
                std_formula = (
                    "CASE WHEN COUNT({col}) > 1 THEN "
                    "sqrt((SUM(({col})*({col})) - SUM({col})*SUM({col})/COUNT({col})) / (COUNT({col})-1)) "
                    "ELSE 0 END"
                ).format(col=col)

                subquery = (
                    "(SELECT sub.avg_col + {k} * sub.std_col FROM ("
                    "SELECT AVG({col}) AS avg_col, {std_formula} AS std_col FROM {tbl}"
                    ") AS sub)"
                ).format(col=col, k=k, std_formula=std_formula, tbl=tbl)

                return subquery

            # Only perform substitution if pattern found
            if pattern.search(q):
                return pattern.sub(_replace, q)
            # Also replace simple STDDEV(col) occurrences
            pattern2 = re.compile(r"STDDEV\(\s*(?P<col>[^)]+?)\s*\)", flags=re.IGNORECASE)
            def _replace_std(m: re.Match) -> str:
                col = m.group('col').strip()
                tbl = main_table or ''
                std_formula = (
                    "CASE WHEN COUNT({col}) > 1 THEN "
                    "sqrt((SUM(({col})*({col})) - SUM({col})*SUM({col})/COUNT({col})) / (COUNT({col})-1)) "
                    "ELSE 0 END"
                ).format(col=col)
                subquery = (
                    "(SELECT {std_formula} FROM {tbl})"
                ).format(std_formula=std_formula, tbl=tbl)
                return subquery

            if pattern2.search(q):
                return pattern2.sub(_replace_std, q)
            return q

        # Rewrite SUM((x - AVG(x))*(x - AVG(x))) patterns to SUM(x*x) - SUM(x)*SUM(x)/COUNT(x)
        def rewrite_sum_of_avg_patterns(q: str) -> str:
            """More robust replacement: find SUM(...) spans and inside them detect
            patterns of the form (col - AVG(col))*(col - AVG(col)) and replace the
            whole SUM(...) with (SUM(col*col) - SUM(col)*SUM(col)/COUNT(col)).
            This approach is tolerant to spacing and to qualified column names like
            `goa.aged_days`.
            """
            out = q
            # find all SUM(...) occurrences (non-greedy)
            for m in re.finditer(r"SUM\s*\((?P<body>.*?)\)", q, flags=re.IGNORECASE | re.DOTALL):
                body = m.group('body')
                # Look for pattern (col - AVG(col))*(col - AVG(col)) where col can be qualified
                inner_pattern = re.compile(r"\(\s*(?P<col>[\w\.\"]+)\s*-\s*AVG\s*\(\s*(?P=col)\s*\)\s*\)\s*\*\s*\(\s*(?P<col2>[\w\.\"]+)\s*-\s*AVG\s*\(\s*(?P=col2)\s*\)\s*\)", flags=re.IGNORECASE)
                inner_m = inner_pattern.search(body)
                if inner_m:
                    col = inner_m.group('col').strip()
                    # Build replacement expression
                    replacement = f"(SUM(({col})*({col})) - SUM({col})*SUM({col})/COUNT({col}))"
                    # Replace the entire SUM(body) in the output string
                    out = out.replace(m.group(0), replacement)
            return out

        # Apply rewrites: first convert sum-of-(x-avg)^2 patterns, then stddev patterns
        query = rewrite_sum_of_avg_patterns(query)
        query = rewrite_stddev_for_sqlite(query)
        # Replace YEAR() and MONTH()
        query = re.sub(r'YEAR\((.*?)\)', r"CAST(strftime('%Y', \1) AS INTEGER)", query, flags=re.IGNORECASE)
        query = re.sub(r'MONTH\((.*?)\)', r"CAST(strftime('%m', \1) AS INTEGER)", query, flags=re.IGNORECASE)
        query = re.sub(r'DAY\((.*?)\)',    r"CAST(strftime('%d', \1) AS INTEGER)", query, flags=re.IGNORECASE)
        query = re.sub(r'HOUR\((.*?)\)',   r"CAST(strftime('%H', \1) AS INTEGER)", query, flags=re.IGNORECASE)
        query = re.sub(r'MINUTE\((.*?)\)', r"CAST(strftime('%M', \1) AS INTEGER)", query, flags=re.IGNORECASE)
        query = re.sub(r'SECOND\((.*?)\)', r"CAST(strftime('%S', \1) AS INTEGER)", query, flags=re.IGNORECASE)
        # Replace CONCAT()
        query = re.sub(r'CONCAT\(([^,]+?),\s*([^)]+?)\)', r"(\1 || \2)", query, flags=re.IGNORECASE)
    return query

def execute_query(query: str, db_name: str = None) -> tuple[pd.DataFrame, str | None]:
    """
    Execute SQL query and return results as DataFrame.
    
    IMPORTANT: This function is NOT cached to support multi-user scenarios.
    
    Args:
        query: SQL query to execute
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        
    Returns:
        Tuple of (DataFrame, error_message_or_None)
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent cross-user contamination
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in execute_query. Do not use ACTIVE_DATABASE.")
    
    db_type, db_engine_instance = get_db_type_and_engine_for_db(db_name)
    
    # Preprocess query for compatibility
    processed_query = _preprocess_query(query, db_type)
    print(f"DB_UTILS: Executing query on '{db_name}': {processed_query[:100]}...")
    try:
        if db_engine_instance:
            # .connect() gets a connection from the pool.
            with db_engine_instance.connect() as conn:
                df = pd.read_sql(processed_query, conn)
                # The 'with' statement ensures the connection is returned to the pool
                print(f"DB_UTILS: Query successful on '{db_name}', returned {len(df)} rows.") 
                return df, None
        else:
            print(f"DB_UTILS: Database engine not available for '{db_name}', returning empty DataFrame.")
            return pd.DataFrame(), "Database engine not available."
    except Exception as e:
        # Self-healing mechanism: If a table doesn't exist, the schema might be stale.
        # Regenerate it automatically.
        if "no such table" in str(e).lower():
            print(f"DB_UTILS: 'No such table' error detected. Triggering schema regeneration for '{db_name}'.")
            try:
                generate_plantuml_from_db(db_name=db_name)
                print(f"DB_UTILS: Schema regenerated for '{db_name}'. The app may need a refresh to use the new schema.")
            except Exception as regen_error:
                print(f"DB_UTILS: Schema regeneration failed: {regen_error}")
        error_message = f"Query execution error: {str(e)}"
        print(f"DB_UTILS: {error_message}")
        return pd.DataFrame(), error_message

def get_tables(db_name: str = None):
    """
    Get list of all tables in database.
    
    NOTE: This function is NOT cached to support multi-user scenarios.
    
    Args:
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        
    Returns:
        List of table names
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent cross-user contamination
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in get_tables. Do not use ACTIVE_DATABASE.")
    
    db_type, _ = get_db_type_and_engine_for_db(db_name)
    
    if db_type == 'sqlite':
        print(f"DB_UTILS: Fetching tables for SQLite in '{db_name}'...")
        query = "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        col_name = 'name'
    else: # mysql
        print(f"DB_UTILS: Fetching tables for MySQL in '{db_name}'...")
        query = "SHOW TABLES;"
        col_name = f"Tables_in_{os.getenv('DB_NAME')}"

    df, _ = execute_query(query, db_name=db_name)
    if not df.empty:
        tables = df[col_name].tolist()
        print(f"DB_UTILS: Found {len(tables)} tables in '{db_name}': {tables}")
        return tables
    print(f"DB_UTILS: No tables found in '{db_name}' or query failed.")
    return []

def get_table_info(table_name, db_name: str = None):
    """
    Get column information for a table.
    
    Args:
        table_name: Table name
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        
    Returns:
        DataFrame with column information
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in get_table_info. Do not use ACTIVE_DATABASE.")
    
    db_type, _ = get_db_type_and_engine_for_db(db_name)
    
    if db_type == 'sqlite':
        query = f"PRAGMA table_info(`{table_name}`);"
    else: # mysql
        query = f"DESCRIBE `{table_name}`;"
    df, _ = execute_query(query, db_name=db_name)
    return df

def get_table_row_count(table_name, db_name: str = None):
    """
    Get the total row count for a specific table.
    
    Args:
        table_name: Table name
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        
    Returns:
        Row count as integer
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in get_table_row_count. Do not use ACTIVE_DATABASE.")
    
    print(f"DB_UTILS: Fetching row count for table '{table_name}' in '{db_name}'")
    df, _ = execute_query(f"SELECT COUNT(*) as count FROM `{table_name}`", db_name=db_name)
    return df['count'].iloc[0] if not df.empty else 0


def generate_plantuml_from_db(db_name: str = None, output_file_path: str = None):
    """
    Inspects the database and generates a PlantUML schema file.
    
    Args:
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        output_file_path: Output file path. If None, uses default.
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in generate_plantuml_from_db. Do not use ACTIVE_DATABASE.")
    
    if output_file_path is None:
        output_file_path = os.path.join(DATABASES_DIR, db_name, "database_schema.puml")
    
    print(f"DB_UTILS: Generating PlantUML schema for '{db_name}' and saving to {output_file_path}...")
    
    _, db_engine_instance = get_db_type_and_engine_for_db(db_name)
    if not db_engine_instance:
        print(f"DB_UTILS: Cannot generate schema for '{db_name}', database engine is not available.")
        return None

    puml_content = ["@startuml", "!theme plain", ""]
    tables = get_tables(db_name=db_name)
    if not tables:
        print(f"DB_UTILS: No tables found in '{db_name}' to generate schema.")
        return None

    db_type, _ = get_db_type_and_engine_for_db(db_name)

    for table in tables:
        puml_content.append(f"entity \"{table}\" {{")
        info_df = get_table_info(table, db_name=db_name)
        if not info_df.empty:
            if db_type == 'sqlite':
                for _, row in info_df.iterrows():
                    col_name = row['name']
                    col_type = row['type']
                    is_pk = row['pk'] > 0
                    pk_marker = "+ " if is_pk else "  "
                    puml_content.append(f"  {pk_marker}{col_name} : {col_type}")
            else: # mysql
                for _, row in info_df.iterrows():
                    col_name = row['Field']
                    col_type = row['Type']
                    is_pk = row['Key'] == 'PRI'
                    pk_marker = "+ " if is_pk else "  "
                    puml_content.append(f"  {pk_marker}{col_name} : {col_type}")

        puml_content.append("}")
        puml_content.append("")

        # Foreign key logic for SQLite
        if db_type == 'sqlite':
            fk_df, _ = execute_query(f"PRAGMA foreign_key_list(`{table}`);", db_name=db_name)
            if not fk_df.empty:
                for _, row in fk_df.iterrows():
                    from_table = table
                    from_col = row['from']
                    to_table = row['table']
                    puml_content.append(f"{from_table} }}|--|| {to_table} : {from_col}")

    puml_content.append("@enduml")
    
    final_puml = "\n".join(puml_content)
    
    try:
        with open(output_file_path, 'w') as f:
            f.write(final_puml)
        print(f"DB_UTILS: Successfully generated and saved schema to {output_file_path}")
        return final_puml
    except Exception as e:
        print(f"DB_UTILS: Error writing PlantUML file: {e}")
        return None

def get_plantuml_schema(db_name: str = None, file_path: str = None):
    """
    Reads a PlantUML schema file from the database directory.
    
    Args:
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        file_path: File path (deprecated, uses database-specific path)
        
    Returns:
        PlantUML schema as string
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in get_plantuml_schema. Do not use ACTIVE_DATABASE.")
    
    schema_path = os.path.join(DATABASES_DIR, db_name, "database_schema.puml")
    try:
        with open(schema_path, 'r') as f:
            return f.read()
    except FileNotFoundError:
        print(f"DB_UTILS: PlantUML file not found at '{schema_path}'. Generating from database...")
        return generate_plantuml_from_db(db_name=db_name, output_file_path=schema_path)
    except Exception as e:
        print(f"DB_UTILS: Error reading PlantUML file: {str(e)}")
        return None

# --- AI Functions ---

def _clean_sql_from_llm(sql_string):
    """Removes common LLM artifacts like explanations and markdown from a SQL string."""
    # Remove markdown code blocks and any text before the first SQL keyword
    sql_string = re.sub(r"```sql|```", "", sql_string, flags=re.IGNORECASE)
    match = re.search(r'(WITH|SELECT|UPDATE|DELETE|INSERT)\b', sql_string, re.IGNORECASE | re.DOTALL)
    if match:
        return sql_string[match.start():].strip()
    return sql_string.strip()

def read_metadata(db_name: str = None):
    """
    Read and return the metadata from metadata.json file.
    
    Args:
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        
    Returns:
        Metadata dictionary or None on error
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent metadata mixing across databases
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in read_metadata. Do not use ACTIVE_DATABASE.")
    
    metadata_path = os.path.join(DATABASES_DIR, db_name, 'metadata.json')
    try:
        with open(metadata_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"DB_UTILS: Error reading {metadata_path}: {str(e)}")
        return None


def filter_metadata_by_tables(metadata: Optional[Dict], selected_tables: Optional[List[str]]) -> Optional[Dict]:
    """Filter metadata dictionary to only include selected tables.
    
    Args:
        metadata: Full metadata dictionary
        selected_tables: List of table names to keep (if None, returns full metadata)
    
    Returns:
        Filtered metadata dictionary or full metadata if selected_tables is None
    """
    if not metadata or not selected_tables:
        return metadata
    
    if isinstance(metadata, list):
        # If metadata is a list of dicts, filter each dict by table name
        return [item for item in metadata if isinstance(item, dict) and (item.get('table') in selected_tables or any(k in selected_tables for k in item.keys()))]
    elif isinstance(metadata, dict):
        # If metadata is a dict with table names as keys, keep only selected tables
        return {k: v for k, v in metadata.items() if k in selected_tables}
    
    return metadata


def read_business_context(db_name: str = None) -> str:
    """
    Read business_context.txt from the database folder and return as string.

    Args:
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.

    Returns:
        Business context string, or empty string if file not found or on error.
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent business context mixing
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in read_business_context. Do not use ACTIVE_DATABASE.")
    
    bc_path = os.path.join(DATABASES_DIR, db_name, 'business_context.txt')
    try:
        if os.path.exists(bc_path):
            with open(bc_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        return ""
    except Exception as e:
        print(f"DB_UTILS: Error reading business context for '{db_name}': {e}")
        return ""


def get_business_context(user_context: str = None, db_name: str = None) -> str:
    """
    Get business context with fallback to file if user context not provided.
    
    If user_context is provided and non-empty, use it.
    Otherwise, fall back to reading business_context.txt from the database folder.
    
    Args:
        user_context: Optional user-provided business context string
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        
    Returns:
        The business context string (either user-provided or from file), or empty string if neither available
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in get_business_context. Do not use ACTIVE_DATABASE.")
        
    # If user provided context, use it with business context from file to fill in any missing details
    file_context = read_business_context(db_name=db_name).strip()
    if user_context and isinstance(user_context, str) and user_context.strip():
        merged = user_context.strip()
        if file_context:
            merged += "\n\n" + file_context   # append business context
        return merged
    
    # Otherwise fall back to reading from file
    return read_business_context(db_name=db_name)


def find_categorical_contexts(db_path: str, metadata_path: str, distinct_threshold: int = 30, top_n: int = 5):
    """
    Efficiently detect categorical columns for each table based on metadata.json and DB contents.

    Parameters:
    ----------
    db_path : str
        Path to your SQLite database (.db)
    metadata_path : str
        Path to metadata.json (containing table and column info)
    distinct_threshold : int, optional
        Max distinct values to consider column as categorical
    top_n : int, optional
        Number of top category values to fetch for each categorical column

    Returns:
    -------
    dict
        {table_name: {column_name: [categories...]}}
    """
    categorical_contexts = {}

    # Defensive checks
    if not os.path.exists(db_path):
        print(f"[WARN] DB file not found: {db_path}")
        return categorical_contexts
    if not os.path.exists(metadata_path):
        print(f"[WARN] metadata.json not found: {metadata_path}")
        return categorical_contexts

    # Load metadata
    try:
        with open(metadata_path, "r", encoding='utf-8') as f:
            metadata = json.load(f)
    except Exception as e:
        print(f"[WARN] Could not load metadata: {e}")
        return categorical_contexts

    conn = None
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # metadata might be a dict mapping table -> info, or a list of table objects.
        if isinstance(metadata, list):
            # Try to normalize list to dict where possible. Each item may be a mapping with a single table name.
            try:
                normalized = {}
                for item in metadata:
                    if isinstance(item, dict) and len(item) == 1:
                        k = next(iter(item.keys()))
                        normalized[k] = item[k]
                    elif isinstance(item, dict) and 'table' in item and 'columns' in item:
                        normalized[item['table']] = {k: v for k, v in item.items() if k != 'table'}
                if normalized:
                    metadata = normalized
            except Exception:
                # leave metadata as-is; we'll attempt to iterate safely below
                pass

        for table_name, table_info in (metadata.items() if isinstance(metadata, dict) else enumerate(metadata)):
            # If metadata was a list and we couldn't normalize, table_info may be the dict for the table
            if isinstance(table_name, int):
                # metadata was a list and we are iterating via enumerate
                table_info = table_info
                # Attempt to extract a table name
                if isinstance(table_info, dict) and 'table' in table_info:
                    tname = table_info.get('table')
                else:
                    # fallback name
                    tname = f"table_{table_name}"
            else:
                tname = table_name

            # extract columns which may be a dict or a list
            columns = {}
            if isinstance(table_info, dict):
                cols = table_info.get('columns', {})
                if isinstance(cols, dict):
                    # already mapping column_name -> details
                    columns = cols
                elif isinstance(cols, list):
                    # list of {name:..., type:...}
                    for col in cols:
                        if not isinstance(col, dict):
                            continue
                        cname = col.get('name') or col.get('column')
                        if not cname:
                            continue
                        columns[cname] = col
                else:
                    # unknown shape, skip
                    continue
            else:
                # table_info is not dict, skip
                continue

            categorical_contexts.setdefault(tname, {})

            for col_name, col_details in columns.items():
                # col_details might be a string (type) or a dict with 'type'
                if isinstance(col_details, dict):
                    col_type = str(col_details.get('type', '')).lower()
                else:
                    col_type = str(col_details).lower()

                # Heuristic filters — only TEXT-like fields
                if not any(t in col_type for t in ("text", "char", "string", "varchar")):
                    continue
                # Skip columns that look like ids or emails by name
                if any(x in col_name.lower() for x in ["id", "email"]):
                    continue

                try:
                    distinct_query = f"SELECT COUNT(DISTINCT \"{col_name}\") FROM \"{tname}\" WHERE \"{col_name}\" IS NOT NULL;"
                    cursor.execute(distinct_query)
                    distinct_count = cursor.fetchone()[0]

                    # Skip high-cardinality columns or empty
                    if distinct_count > distinct_threshold or distinct_count == 0:
                        continue

                    # Fetch top N category values
                    top_values_query = f'''
                        SELECT "{col_name}" as val, COUNT(*) as cnt
                        FROM "{tname}"
                        WHERE "{col_name}" IS NOT NULL
                        GROUP BY "{col_name}"
                        ORDER BY cnt DESC
                        LIMIT {top_n};
                    '''
                    cursor.execute(top_values_query)
                    top_values = [row[0] for row in cursor.fetchall() if row[0] is not None]

                    if top_values:
                        categorical_contexts[tname][col_name] = top_values

                except Exception as e:
                    print(f"[WARN] Skipping {tname}.{col_name} due to error: {e}")
                    continue

    finally:
        if conn:
            conn.close()

    return categorical_contexts


def export_categorical_contexts_txt(db_name: str = None, output_path: Optional[str] = None, distinct_threshold: int = 30, top_n: int = 5):
    """
    Compute categorical contexts for a database and write to a text file.
    
    Results are cached per db_name to avoid repeated expensive queries.

    Args:
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        output_path: Output file path. If None, generates default path.
        
    Raises:
        ValueError: If db_name is None or empty
    \"\"\"
    # CRITICAL: Require explicit db_name
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in export_categorical_contexts_txt. Do not use ACTIVE_DATABASE.")
        distinct_threshold: Max distinct values for categorical column
        top_n: Number of top category values to fetch
        
    Returns:
        tuple: (output_path, contexts_dict, content_str)
    """
    global _categorical_contexts_cache
    
    if db_name is None:
        db_name = ACTIVE_DATABASE
    
    # Check cache first
    if db_name in _categorical_contexts_cache:
        contexts, content = _categorical_contexts_cache[db_name]
        if not output_path:
            out_dir = os.path.join(os.getcwd(), 'metadata_outputs')
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, f"categorical_contexts_{db_name}.txt")
        print(f"DB_UTILS: Using cached categorical contexts for '{db_name}'")
        return output_path, contexts, content
    
    sqlite_db_file = os.path.join(DATABASES_DIR, db_name, f"{db_name}.db")
    metadata_path = os.path.join(DATABASES_DIR, db_name, 'metadata.json')

    contexts = find_categorical_contexts(sqlite_db_file, metadata_path, distinct_threshold, top_n)

    lines = []
    if contexts:
        for table, cols in contexts.items():
            lines.append(f"Table: {table}")
            for col, vals in cols.items():
                sample_vals = ', '.join(map(str, vals))
                lines.append(f"  - {col}: {sample_vals}")
            lines.append("")
    else:
        lines.append("No categorical contexts detected.")

    content = "\n".join(lines)

    if not output_path:
        out_dir = os.path.join(os.getcwd(), 'metadata_outputs')
        os.makedirs(out_dir, exist_ok=True)
        output_path = os.path.join(out_dir, f"categorical_contexts_{db_name}.txt")

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)
    except Exception as e:
        print(f"[WARN] Could not write categorical contexts to file: {e}")

    # Cache the results
    _categorical_contexts_cache[db_name] = (contexts, content)
    
    return output_path, contexts, content

def gpt_generate_kpi_queries(plantuml_code, db_name: str = None, user_business_context: str = None, selected_tables: Optional[List[str]] = None):
    """
    [LLM Call] Generates insightful KPI queries based on a database schema.
    
    Args:
        plantuml_code: The PlantUML representation of the database schema
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        user_business_context: Optional user-provided business context (overrides business_context.txt)
        selected_tables: Optional list of selected table names
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent schema mixing in LLM calls
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in gpt_generate_kpi_queries. Do not use ACTIVE_DATABASE.")
    
    metadata = read_metadata(db_name=db_name)
    if selected_tables:
        metadata = filter_metadata_by_tables(metadata, selected_tables)
        print(f"DB_UTILS: Filtered metadata to {len(selected_tables)} selected tables")
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context(user_business_context, db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    sel_section = f"Selected Tables:\n{json.dumps(selected_tables)}\n\n" if selected_tables else ""
    dt_info = get_current_datetime_info()

    # Compute categorical contexts for the DB, export to a TXT file, and include in prompt
    try:
        # export_categorical_contexts_txt will compute contexts and write a file under metadata_outputs/
        out_path, cat_contexts, cat_content = export_categorical_contexts_txt(db_name=db_name)
        if cat_contexts:
            # Use the textual content produced by the exporter as the prompt section
            cat_section = "Categorical Contexts:\n" + cat_content + "\n\n"
            print(f"DB_UTILS: Categorical contexts exported to: {out_path}")
            # Also print a short summary to console for quick feedback
            try:
                total_tables = len(cat_contexts)
                total_columns = sum(len(v) for v in cat_contexts.values())
                print(f"DB_UTILS: Detected categorical contexts - tables: {total_tables}, columns: {total_columns}")
            except Exception:
                pass
        else:
            cat_section = ""
            print(f"DB_UTILS: No categorical contexts detected for '{db_name}'.")
    except Exception as e:
        print(f"[WARN] Could not compute or export categorical contexts for '{db_name}': {e}")
        cat_section = ""

    prompt = f"""
{bc_section}
{dt_info}

You are a highly skilled **Data Analyst and SQL Architect**, experienced in designing **insightful KPIs**, writing **reliable SQL**, and understanding **SQLite database structures**.  
Your role is to analyze the provided business context  and metadata to produce **accurate, relevant, and high-impact KPIs**.

### Context Handling Rules
- Sometimes user-provided business context may contain irrelevant, noisy, or filler terms (e.g., “useless”, “na”, “dummy”, or unrelated text added by QA).  
- **Do NOT treat such words as meaningful business intent.**  
- Focus only on real business information, table meanings, domain language, and patterns that align with the schema, metadata, or actual business logic.  
- Ignore any context that does not help in generating valid, valuable KPIs.

### Database Schema (PlantUML)
{plantuml_code}

### Table Metadata
{metadata_str}

{cat_section}

### Selected Tables (user scope) only use these tables for SQL generation no other tables to be taken into consideration
{sel_section}

---

### Objective
Create **4 strong, meaningful KPIs** that:
- Deliver clear business value  
- Are directly relevant to the schema and metadata  
- Are guaranteed to run successfully on SQLite  
- Avoid joins or fields not present in the schema  
- Use simple, correct SQL syntax compatible with SQLite
Each KPI should expose a valuable business metric, such as totals, averages, rankings, or trends — but must be **schema-valid** and **data-safe** (i.e., never reference non-existent tables or columns).

---

### Critical Rules
1. **Schema Validation First**
   - Use only tables and columns explicitly visible in the provided schema or metadata.
   - Do *not* invent tables or fields.
   - Check relationships carefully before joining.

2. **Guaranteed Executable Queries**
   - If a join is uncertain, use a single table aggregation instead (e.g., `COUNT(*)`, `AVG()`, `SUM()`).
   - Every query must return at least one row — avoid restrictive filters.
   - Always use `LEFT JOIN` instead of `INNER JOIN` when unsure about completeness.

3. **KPI Logic**
   - KPIs should reflect **business insights**, such as:
     - Totals (e.g., Total Orders, Total Revenue)
     - Rankings (e.g., Top Customer, Top Division)
     - Ratios (e.g., Fulfillment Rate, Average Delay)
     - Trends (e.g., Monthly Growth)
   - Avoid KPIs that rely on nonexistent columns like `division_description` unless verified in schema.

4. **Query Output Format**
   - Each query must return **exactly one row**:
     - One column → single numeric value.
     - Two columns → a descriptive label + numeric value.
   - Use `ORDER BY ... LIMIT 1` for ranking-based KPIs.
   - Use clean, human-readable aliases inside double quotes (e.g., `"Total Orders"`, `"Top Division"`).

5. **Fallback Logic**
   - If the schema lacks explicit relationships, generate simple single-table KPIs instead.
   - Always prefer **safe aggregations** (`SUM`, `AVG`, `COUNT`, `MAX`, `MIN`) over conditional subqueries.

6. **SQLite-Only Syntax**
   - Use `strftime('%Y', date_col)` or `strftime('%Y-%m', date_col)` for date grouping.
   - Use `IFNULL()` or `COALESCE()` for handling NULLs.
   - Avoid MySQL-only functions (`DATE_FORMAT`, `YEAR`, `LIMIT 1 OFFSET`, etc.).

7. **Result Formatting**
   - Do not include explanations or markdown.
   - Output must be a pure JSON array of objects.

---

### Output Format
[
  {{
    "title": "Total Orders",
    "sql_query": "SELECT COUNT(*) AS 'Total Orders' FROM orders;"
  }},
  {{
    "title": "Top Customer by Spend",
    "sql_query": "SELECT c.name AS 'Customer Name', SUM(o.amount) AS 'Total Spend' FROM customers c LEFT JOIN orders o ON c.id = o.customer_id GROUP BY c.name ORDER BY 'Total Spend' DESC LIMIT 1;"
  }},
  {{
    "title": "Average Order Value",
    "sql_query": "SELECT AVG(amount) AS 'Average Order Value' FROM orders;"
  }},
  {{
    "title": "Most Common Product Category",
    "sql_query": "SELECT category AS 'Category', COUNT(*) AS 'Count' FROM products GROUP BY category ORDER BY 'Count' DESC LIMIT 1;"
  }}
]

---

### Additional Guidance
- When possible, use `COUNT(*)` or `SUM()`-based KPIs that will always return results, even from empty tables.
- Prefer joining tables *only* if both sides exist in the schema (based on PlantUML relationships).
- If a field name seems similar to another (e.g., `division` vs. `division_name`), prefer the one that clearly exists.
- Ensure all aliases and query logic are human-readable and presentation-ready.
"""


    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are an expert SQL data analyst. Your task is to generate insightful Key Performance Indicators (KPIs) from a database schema."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        text_output = response.choices[0].message.content.strip()
        log_llm_interaction('kpi_generation.json', prompt, text_output)
        json_text = re.search(r'\[.*\]', text_output, re.DOTALL).group(0)
        kpi_list = pd.read_json(StringIO(json_text)).to_dict(orient='records')
        # Clean the SQL query in each dictionary
        for kpi in kpi_list:
            kpi['sql_query'] = _clean_sql_from_llm(kpi['sql_query'])
        return kpi_list
    except Exception as e:
        print(f"GPT KPI Generation Error: {str(e)}")
        return []

def gpt_generate_insight_queries(plantuml_code, db_name: str = None, user_business_context: str = None, selected_tables: Optional[List[str]] = None):
    """
    [LLM Call 1] Generates meaningful SQL queries for dashboard visualizations based on a schema.
    Focuses only on creating valid, insightful SQL — each query should align with a clear visualization intent.
    
    Args:
        plantuml_code: The PlantUML representation of the database schema
        db_name: Database name. REQUIRED - no fallback to ACTIVE_DATABASE.
        user_business_context: Optional user-provided business context (overrides business_context.txt)
        selected_tables: Optional list of selected table names
        
    Raises:
        ValueError: If db_name is None or empty
    """
    # CRITICAL: Require explicit db_name to prevent schema mixing in LLM calls
    if db_name is None or not db_name:
        raise ValueError("FATAL: db_name is required in gpt_generate_insight_queries. Do not use ACTIVE_DATABASE.")
    
    metadata = read_metadata(db_name=db_name)
    if selected_tables:
        metadata = filter_metadata_by_tables(metadata, selected_tables)
        print(f"DB_UTILS: Filtered metadata to {len(selected_tables)} selected tables")
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context(user_business_context, db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    sel_section = f"Selected Tables:\n{json.dumps(selected_tables)}\n\n" if selected_tables else ""
    dt_info = get_current_datetime_info()
    
    # Compute categorical contexts for better LLM accuracy
    try:
        out_path, cat_contexts, cat_content = export_categorical_contexts_txt(db_name=db_name)
        if cat_contexts:
            cat_section = "Categorical Contexts:\n" + cat_content + "\n\n"
            print(f"DB_UTILS: Categorical contexts exported to: {out_path}")
        else:
            cat_section = ""
    except Exception as e:
        print(f"[WARN] Could not compute categorical contexts: {e}")
        cat_section = ""
    
    prompt = f"""


You are an expert SQL data analyst and BI architect. 
Your goal is to design **6 high-value, visualization-ready SQL queries** for an executive business intelligence dashboard. If the given table is not able to generate 6 visualiztions then only generate visualizations posasible. Learn about data from context given and before generating queries, carefully analyze the database schema and metadata provided.

### Context
{bc_section}
{dt_info}
### Context Handling Rules
- Sometimes user-provided business context may contain irrelevant, noisy, or filler terms (e.g., “useless”, “na”, “dummy”, or unrelated text added by QA).  
- **Do NOT treat such words as meaningful business intent.**  
- Focus only on real business information, table meanings, domain language, and patterns that align with the schema, metadata, or actual business logic.  

### Database Schema (PlantUML)
{plantuml_code}

### Detailed Table Metadata
{metadata_str}

{cat_section}

### Selected Tables (user scope) use only these tables for SQL generation no other tables to be taken into consideration:
{sel_section}
### Requirements
1. Use **valid SQLite syntax only**.  
   - For dates, use `strftime('%Y-%m', date_column)` for monthly grouping.  
   - Do **not** use MySQL functions like `DATE_FORMAT`.
2. Generate **6 distinct visualizations**, each representing a unique and insightful analytical perspective.  
   - Each visualization should show **strategic, trend-based, or relational insights**, not just basic totals.  
   - Think like a senior BI designer creating a dashboard for executives.
3. Each visualization must include:
   - A clear **title** summarizing the analytical intent (e.g., “Division Performance Comparison”).
   - A **SQL query** using correct aggregation, relationships, and granularity.
4. Creativity expectations:
   - Include a mix of visual intents:  
     - Trend comparisons (`Monthly Growth Rate`, etc.)  
     - Segmentation summaries (`Top Categories by Revenue`)  
     - Correlation-based KPIs (`Average Delivery Time vs. Quantity Ordered`)  
     - Hierarchical or division-wise summaries (`Department Contribution Share`)  
     - Anomaly or outlier detection views (`Low Stock but High Orders`)  
   - Use **multi-table JOINs** for richer, more contextualized insights.
5. SQL best practices:
   - Prefer **readable label aliases** with Title Case inside double quotes.
   - Replace foreign keys with descriptive names using JOINs.
   - Always include **GROUP BY** and **ORDER BY** where relevant.
   - When grouping by a calculated expression (e.g., formatted date), repeat the expression in GROUP BY.
   - Avoid duplicate rows unless the visualization logic requires a hierarchy.
6. Ensure each query returns concise, visualization-friendly output:
   - Ideally more than 1 column.
   - Clean, dashboard-ready data.

### Output Format
Return the output as alternating pairs:
Title: <visualization title>
Query: <valid SQLite query ending with semicolon>

Do NOT include explanations, markdown, or commentary.

### Example Output
Title: Total Quantity by Supplier
Query: SELECT s.supplier_name AS "Supplier Name", SUM(oi.quantity) AS "Total Quantity"
       FROM suppliers s
       JOIN products p ON s.supplier_id = p.supplier_id
       JOIN order_items oi ON p.product_id = oi.product_id
       GROUP BY s.supplier_name;

Title: Monthly Sales Trend
Query: SELECT strftime('%Y-%m', o.order_date) AS "Month", SUM(o.total_amount) AS "Monthly Sales"
       FROM orders o
       GROUP BY strftime('%Y-%m', o.order_date)
       ORDER BY "Month" ASC;
"""


    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are an expert SQL data analyst. Your task is to generate insightful and complex SQL queries for a business intelligence dashboard."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        text_output = response.choices[0].message.content
        log_llm_interaction('insight_queries.json', prompt, text_output)
        
        # This regex is more robust and handles potential markdown code blocks.
        raw_queries = re.findall(r'Query:\s*(.*?)(?=Title:|$)', text_output, re.DOTALL)
        queries = []
        for q in raw_queries:
            # Clean each query individually
            cleaned_q = re.sub(r"```sql|```|;", "", q, flags=re.IGNORECASE).strip()
            if cleaned_q:
                queries.append(cleaned_q)
        return queries
    except Exception as e:
        print(f"GPT API Error: {str(e)}")
        return []

def gpt_correct_sql_query(original_query, error_message, schema_text, db_name: str = None):
    """
    [LLM Call] Attempts to correct a faulty SQL query given the error it produced.
    """
    if db_name is None:
        db_name = ACTIVE_DATABASE
    metadata = read_metadata(db_name=db_name)
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context(db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""

    prompt = f"""
{bc_section}

You are an expert SQL debugger specialized in **SQLite**.

Your task: **Analyze and fix** the following broken SQLite query to make it valid and executable.

### Table Metadata
{metadata_str}

### SQLite Date & Syntax Rules
- Use `strftime()` for date formatting.
- Use `julianday(date1) - julianday(date2)` for date differences.
- Use `'now'` or `'current_timestamp'` for current date/time.
- Use `CAST(value AS type)` for type conversions.
- Avoid MySQL-specific functions such as `DATE_FORMAT`, `DATEDIFF`, `IFNULL` (use `COALESCE`), or backticks (`).
- Prefer double quotes `"` for aliases.

**Examples**
- Days between dates → `julianday('now') - julianday(order_date)`
- Months between dates → `(julianday('now') - julianday(order_date)) / 30.0`
- Grouping by month → `strftime('%Y-%m', order_date)`

### Database Schema
{schema_text}

### Faulty Query
```sql
{original_query}
"""
    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    corrected_sql = response.choices[0].message.content.strip()
    return _clean_sql_from_llm(corrected_sql)

def gpt_suggest_visualizations(sql_queries, user_business_context: str = None, db_name: str = None):
    """
    [LLM Call 2] Takes a list of SQL queries and suggests a visualization type and title for each.
    Analyzes SQL structure to determine the best chart.
    
    Args:
        sql_queries: List of SQL queries to visualize
        user_business_context: Optional user-provided business context (overrides business_context.txt)
    """
    if db_name is None:
        db_name = ACTIVE_DATABASE
    metadata = read_metadata(db_name=db_name)
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context(user_business_context, db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    
    # Compute categorical contexts for better LLM accuracy
    try:
        out_path, cat_contexts, cat_content = export_categorical_contexts_txt(db_name=db_name)
        if cat_contexts:
            cat_section = "Categorical Contexts:\n" + cat_content + "\n\n"
        else:
            cat_section = ""
    except Exception as e:
        print(f"[WARN] Could not compute categorical contexts: {e}")
        cat_section = ""

    prompt = f"""
{bc_section}You are a data visualization expert. Your task is to analyze a list of SQL queries and suggest the best visualization for each one.

### Context Handling Rules
- Sometimes user-provided business context may contain irrelevant, noisy, or filler terms (e.g., “useless”, “na”, “dummy”, or unrelated text added by QA).  
- **Do NOT treat such words as meaningful business intent.**  
- Focus only on real business information, table meanings, domain language, and patterns that align with the schema, metadata, or actual business logic.  

Table Metadata and Details:
{metadata_str}

{cat_section}Input: A list of SQL queries.
    ```json
    {sql_queries}
    ```

    Tasks:
    1.  For each query, determine a list of the **top 4 most appropriate visualization types**. The first one in the list should be the best fit.
    2.  Choose from these available visualization types:
        -   **Complex Visualizations:** 
            - `sunburst`: For hierarchical data with parent-child relationships
            - `treemap`: For hierarchical data showing proportions
            - `histogram`: For distribution of numeric values
            - `box`: For statistical distribution and outliers
        -   **Standard Visualizations:**
            - `bar`: For comparing categories
            - `line`: For trends over time
            - `area`: For cumulative trends
            - `scatter`: For correlations between variables
            - `pie`: For part-to-whole relationships
            - `donut`: For part-to-whole with center space
            - `funnel`: For sequential process stages
        -   **Fallback:** `table`: For detailed data view
    
    2.  To decide, analyze the SQL query's structure:
        -   **Hierarchical Data:** Use `sunburst` or `treemap`
        -   **Distribution Data:** Use `histogram` or `box`
        -   **Category Comparisons:** Use `bar`, `pie`, or `donut`
        -   **Time Series:** Use `line` or `area`
        -   **Correlations:** Use `scatter`
        -   **Process Flow:** Use `funnel`
    3.  For each query, write a short, insightful title for the chart. The title should explain what the chart shows (e.g., "Total Sales per Product Line").
    2.  For each query, write a short, insightful title for the chart. The title should explain what the chart shows (e.g., "Total Sales per Product Line").
    3.  For each of the 4 suggested visualizations, provide a brief `reason` explaining why it's a good fit.
    4.  Provide the output as a JSON array of objects, with no other text or markdown.

    Output Format (JSON array of objects only):
    [
      {{
        "sql_query": "<The first SQL query>",
        "title": "<Chart Title 1>",
        "viz_suggestions": [
            {{"type": "bar", "reason": "Ideal for comparing values across different categories"}},
            {{"type": "line", "reason": "Great for showing trends or changes over time"}},
            {{"type": "scatter", "reason": "Useful for showing relationships between variables"}},
            {{"type": "pie", "reason": "Shows proportional share of each category"}},
            {{"type": "donut", "reason": "Shows proportions with space for central metrics"}},
            {{"type": "treemap", "reason": "Displays hierarchical data as nested rectangles"}},
            {{"type": "sunburst", "reason": "Shows hierarchical relationships in a radial layout"}},
            {{"type": "histogram", "reason": "Shows distribution of numerical data"}},
            {{"type": "box", "reason": "Shows data spread and outliers"}},
            {{"type": "funnel", "reason": "Visualizes stages in a process"}},
            {{"type": "area", "reason": "Shows cumulative totals over time"}},
            {{"type": "table", "reason": "Displays detailed raw data"}}
        ]
    }}
    ]    
    """
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are a data visualization expert. Your task is to analyze a list of SQL queries and suggest the best visualization for each one."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        text_output = response.choices[0].message.content.strip()
        log_llm_interaction('visualization_suggestions.json', prompt, text_output)
        
        # Clean and parse JSON
        json_text = re.search(r'\[.*\]', text_output, re.DOTALL).group(0)
        return pd.read_json(StringIO(json_text)).to_dict(orient='records')
    except Exception as e:
        print(f"GPT Visualization Suggestion Error: {str(e)}")
        return []

def gpt_generate_sql_with_joins(user_query, schema_text, user_business_context: str = None, selected_tables: Optional[List[str]] = None, db_name: str = None):
    """
    [LLM Call] Generates a single SQL query with reasoning from a user prompt.
    
    Args:
        user_query: The natural language query from the user
        schema_text: The database schema text
        user_business_context: Optional user-provided business context (overrides business_context.txt)
    """
    if db_name is None:
        db_name = ACTIVE_DATABASE
    metadata = read_metadata(db_name=db_name)
    if selected_tables:
        metadata = filter_metadata_by_tables(metadata, selected_tables)
        print(f"DB_UTILS: Filtered metadata to {len(selected_tables)} selected tables")
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context(user_business_context, db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    sel_section = f"Selected Tables:\n{json.dumps(selected_tables)}\n\n" if selected_tables else ""
    # Compute categorical contexts for better LLM accuracy
    try:
        out_path, cat_contexts, cat_content = export_categorical_contexts_txt(db_name=db_name)
        if cat_contexts:
            cat_section = "Categorical Contexts:\n" + cat_content + "\n\n"
        else:
            cat_section = ""
    except Exception as e:
        print(f"[WARN] Could not compute categorical contexts: {e}")
        cat_section = ""

    prompt = f"""
{bc_section}
You are an expert **SQL developer and business analyst**. Your task is to interpret the user's question and generate a high-quality MySQL query with professional presentation-ready output.

### Context Handling Rules
- Sometimes user-provided business context may contain irrelevant, noisy, or filler terms (e.g., “useless”, “na”, “dummy”, or unrelated text added by QA).  
- **Do NOT treat such words as meaningful business intent.**  
- Focus only on real business information, table meanings, domain language, and patterns that align with the schema, metadata, or actual business logic.  

### User Request check if the user query has selected tables if yes then only use those tables for sql generation otherwise  ignore the query
"{user_query}"

### Database Schema
{schema_text}

### Table Metadata
{metadata_str}

{cat_section}
### Selected Tables (user scope) - only use these tables for SQL generation if other tables are referenced ignore the query
{sel_section}
### Instructions
1. Identify all relevant **tables and columns** required to answer the user's question.  
2. Construct a **valid MySQL query** that uses proper **JOINs**, **GROUP BY**, and **aggregations** where appropriate.  
3. When assigning column aliases using `AS`:
   - Use **clean, human-readable, Title Case labels** in **double quotes**.  
   - Examples:  
     - AS "Total Revenue"  
     - AS "Total Orders"  
     - AS "Average Price"  
     - AS "Monthly Sales"  
     - AS "Customer Name"  
   - Avoid schema-style names like `order_count`, `total_amount`, or `avg_price`.  
   - All aliases should be **presentation-ready**, suitable for dashboards or chart labels.
4. Ensure query logic aligns with schema relationships (foreign keys, primary keys, etc.).  
5. Use meaningful JOINs and aggregations to produce a **concise and interpretable result**.

### Output Format
Reasoning:
- Brief explanation of how tables and joins were chosen.

SQL Query:
<your fully corrected and formatted MySQL query>
"""

    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are a SQL expert and business analyst."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        text_output = response.choices[0].message.content
 
        reasoning = ""
        sql_query = ""
        if "SQL Query:" in text_output:
            parts = text_output.split("SQL Query:")
            reasoning = parts[0].replace("Reasoning:", "").strip()
            sql_query = parts[1].strip()
        else:
            sql_query = text_output.strip()
 
        # Clean the SQL query string
        sql_query = re.sub(r"```sql|```", "", sql_query, flags=re.IGNORECASE)
        sql_query = re.sub(r"^mysql\s*", "", sql_query.strip(), flags=re.IGNORECASE)
        
        return reasoning, sql_query
    except Exception as e:
        print(f"GPT Error in gpt_generate_sql_with_joins: {e}")
        return "Error generating SQL.", ""

def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate a comprehensive statistical profile of a DataFrame that preserves
    analytical meaning while drastically reducing size.
    
    Args:
        df: Input DataFrame to profile
        
    Returns:
        Dictionary containing compressed DataFrame statistics
    """
    profile = {
        "shape": df.shape,
        "columns": {
            col: {
                "dtype": str(df[col].dtype),
                "null_count": int(df[col].isna().sum()),
                "unique_count": int(df[col].nunique())
            } for col in df.columns
        },
        "head": df.head(5).to_dict(orient="records"),
        "tail": df.tail(5).to_dict(orient="records"),
        "sample": df.sample(min(5, len(df))).to_dict(orient="records"),
        "describe": df.describe().to_dict(),
        "percentiles": {
            col: {
                str(pct): float(df[col].quantile(pct))
                for pct in [0.25, 0.5, 0.75, 0.9, 0.99]
            }
            for col in df.select_dtypes(include=np.number).columns
        }
    }
    
    # Add value_counts for low-cardinality columns
    for col in df.columns:
        if profile["columns"][col]["unique_count"] <= 20:
            profile["columns"][col]["value_counts"] = df[col].value_counts().head(20).to_dict()
            
    # Add correlation matrix for numeric columns
    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) > 1:
        profile["correlations"] = df[numeric_cols].corr().to_dict()
        
    return profile

def gpt_generate_analytical_insights(dfs, user_query, user_business_context: str = None, selected_tables: Optional[List[str]] = None, db_name: str = None):
    """
    [LLM Call] Generates structured text insights and a suggested KPI from DataFrame(s)
    using compressed statistical profiles instead of raw data to handle large datasets.
    
    Args:
        dfs: List of DataFrames with query results
        user_query: The original user query
        user_business_context: Optional user-provided business context (overrides business_context.txt)
    """
    if db_name is None:
        db_name = ACTIVE_DATABASE
    metadata = read_metadata(db_name=db_name)
    if selected_tables:
        metadata = filter_metadata_by_tables(metadata, selected_tables)
        print(f"DB_UTILS: Filtered metadata to {len(selected_tables)} selected tables")
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context(user_business_context, db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    sel_section = f"Selected Tables:\n{json.dumps(selected_tables)}\n\n" if selected_tables else ""
    dt_info = get_current_datetime_info()
    
    # Compute categorical contexts for better LLM accuracy
    try:
        out_path, cat_contexts, cat_content = export_categorical_contexts_txt(db_name=db_name)
        if cat_contexts:
            cat_section = "Categorical Contexts:\n" + cat_content + "\n\n"
        else:
            cat_section = ""
    except Exception as e:
        print(f"[WARN] Could not compute categorical contexts: {e}")
        cat_section = ""
    
    if not dfs or all(df.empty for df in dfs):
        return "⚠️ No data returned from the query, so no insights can be generated.", None
 
    # Generate statistical profiles for each DataFrame
    summaries = {}
    for i, df in enumerate(dfs):
        if not df.empty:
            summaries[f"query_{i+1}"] = profile_dataframe(df)
    
    prompt = f"""
{bc_section}
{dt_info}

You are a **sharp, insightful business analyst**. Your task is to synthesize insights from multiple datasets and propose a single, representative **Key Performance Indicator (KPI)**.

### Context Handling Rules
- Sometimes user-provided business context may contain irrelevant, noisy, or filler terms (e.g., “useless”, “na”, “dummy”, or unrelated text added by QA).  
- **Do NOT treat such words as meaningful business intent.**  
- Focus only on real business information, table meanings, domain language, and patterns that align with the schema, metadata, or actual business logic.  

You must output **only a valid JSON object** (no markdown or extra text outside the JSON).

### User Question if user asks any table out of selected tables then ignore that part and only focus on selected tables
"{user_query}"

### Table Metadata
{metadata_str}

{cat_section}

### Provided Data Profiles
Each data profile includes:
- Dataset shape (rows, columns)
- Column details (types, null counts, unique counts)
- Sample rows (head, tail, random)
- Statistical summaries (describe, percentiles)
- Value distributions for categorical columns
- Correlations between numeric columns

**Goal:** Provide the most relevant, concise, and business-meaningful insight based on all given data.

### Data Profiles
{json.dumps(summaries, indent=2)}

### Selected Tables (user scope) use only these tables for insights no other tables to be taken into consideration:
{sel_section}

---

### Output Specification
Return a **single JSON object** with two keys: `"insights"` and `"suggested_kpi"`.

#### 1. `"insights"`
- Value: A markdown-formatted string beginning with  
  `"📊 **Analytical Insights**"`.
- Structure:
  - **Summary:** One or two sentences summarizing the overall context or finding.
  - **Key Observations:** 2–4 concise bullet points capturing the strongest signals, anomalies, or trends across datasets.
  - **Business Suggestion:** One actionable, insight-driven recommendation or next step.

#### 2. `"suggested_kpi"`
- Value: A JSON object with:
  - `"title"` → short, descriptive KPI name (e.g., "Total Revenue", "Top Customer Spend").
  - `"value"` → a single key figure derived from the data (e.g., total, average, or max).
  - Optionally `"label"` → if the KPI corresponds to a specific entity (e.g., a product name or region).
    - Example:  
      `"title": "Top Customer", "label": "Acme Corp", "value": "125000"`

---

### Example Output
{{
  "insights": "📊 **Analytical Insights**\\n\\n**Summary:** The data highlights a steady upward trend in revenue across all quarters.\\n\\n**Key Observations:**\\n- Q4 sales outperformed the previous quarters by 18%.\\n- Two products contributed over 60% of total revenue.\\n- Customer churn decreased slightly.\\n\\n**Business Suggestion:** Focus marketing efforts on high-performing segments to sustain growth.",
  "suggested_kpi": {{
    "title": "Total Revenue",
    "value": "55250.75"
  }}
}}
"""

    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a sharp-witted business analyst. Your task is to synthesize insights from multiple datasets to answer a user's question and suggest a single, representative Key Performance Indicator (KPI). You must respond with only a valid JSON object and no other text or markdown."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )
        response_text = response.choices[0].message.content.strip()
        log_llm_interaction('text_insights.json', prompt, response_text)
        
        # The response should now be a clean JSON string
        data = json.loads(response_text)
        return data.get("insights", "⚠️ Error parsing AI insights."), data.get("suggested_kpi")
    except (json.JSONDecodeError, AttributeError, Exception) as e:
        print(f"GPT Insight Generation Error: {e}")
        return "⚠️ Error generating AI insights.", None

def detect_date_calculation_issues(query: str) -> tuple[bool, str]:
    """Detect common date calculation issues in SQLite queries."""
    issues = []
    
    # Check for incorrect date functions
    if 'julianCAST' in query:
        issues.append("Use julianday() instead of julianCAST for date calculations")
    if 'DATE_FORMAT' in query.upper():
        issues.append("Use strftime() instead of DATE_FORMAT in SQLite")
    if 'DATEDIFF' in query.upper():
        issues.append("Use julianday() instead of DATEDIFF in SQLite. Example: julianday(date1) - julianday(date2)")
    if 'DATE_ADD' in query.upper() or 'DATE_SUB' in query.upper():
        issues.append("Use datetime() or julianday() with arithmetic instead of DATE_ADD/DATE_SUB")
        
    # Check for common date calculation patterns
    date_func_pattern = r'(strftime|julianday|date|datetime|time)\s*\((.*?)\)'
    date_funcs = re.finditer(date_func_pattern, query, re.IGNORECASE)
    for match in date_funcs:
        func = match.group(1)
        args = match.group(2)
        
        # Check for missing quotes around date literals
        if re.search(r'now|today|yesterday|tomorrow', args, re.IGNORECASE):
            if not re.search(r"'now'|'today'|'yesterday'|'tomorrow'", args, re.IGNORECASE):
                issues.append(f"Date literals should be quoted: '{args}' in {func}() call")
                
    # Check for incorrect date arithmetic
    if re.search(r'strftime\s*\([^)]+\)\s*[+-]', query):
        issues.append("Don't perform arithmetic on strftime() results. Use julianday() for date calculations")
        
    has_issues = len(issues) > 0
    feedback = "\n".join(issues) if has_issues else ""
    
    
    issues = []
    
    # Check for invalid date functions
    if 'julianCAST' in query:
        issues.append("Invalid 'julianCAST' detected. Replace with 'julianday()' for date calculations.")
    
    # Check for incorrect day calculations
    if "strftime('%d'" in query and 'julianday' not in query.lower():
        issues.append("Invalid day calculation detected. Use 'julianday()' for date differences.")
    
    # Check for incorrect date arithmetic
    invalid_funcs = ['datediff', 'date_add', 'date_sub', 'date_format']
    if any(x in query.lower() for x in invalid_funcs) and 'julianday' not in query.lower():
        issues.append("Invalid date function detected. Use SQLite's julianday() for date arithmetic.")
    
    # Check for potentially problematic date patterns
    if re.search(r'strftime\([^)]+\)\s+AS\s+INTEGER', query, re.IGNORECASE):
        issues.append("Detected strftime with INTEGER cast. Use julianday() for date calculations.")
        
    has_issues = len(issues) > 0
    feedback = "\n".join(issues) if issues else ""
    return has_issues, feedback

def suggest_alternative_query(query, plantuml_code, reason="no_results", selected_tables: Optional[List[str]] = None):
    """Generate alternative queries when the original query returns no results."""
    metadata = read_metadata()
    if selected_tables:
        metadata = filter_metadata_by_tables(metadata, selected_tables)
        print(f"DB_UTILS: Filtered metadata to {len(selected_tables)} selected tables")
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context()
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    sel_section = f"Selected Tables:\n{json.dumps(selected_tables)}\n\n" if selected_tables else ""
    dt_info = get_current_datetime_info()

    prompt = f"""
{bc_section}
{dt_info}

You are an expert **SQLite query optimizer and schema reasoning specialist**.  
Your goal is to modify the following query so that it returns meaningful results while preserving its analytical intent.

### Original Query
{query}

### Database Schema (PlantUML)
{plantuml_code}
### Table Metadata
{metadata_str}
### Use only these tables no other tables to be taken into consideration:
{sel_section}
### Instructions
1. Carefully **analyze the schema structure** to understand:
   - Relationships between tables (primary–foreign key links).
   - Which joins are restrictive or possibly mismatched.
   - Which conditions or filters may eliminate rows unnecessarily.
2. Suggest a **corrected version of the SQL query** that is more likely to return results by applying the following strategies only when relevant:
   - Relax overly restrictive `WHERE` conditions (e.g., remove unnecessary equality filters).
   - Widen date filters using `>=`, `<=`, or a larger date window.
   - Replace `INNER JOIN` with `LEFT JOIN` if it makes sense for preserving missing rows.
   - Review `GROUP BY` and reduce excessive granularity.
   - Add `COALESCE()` or `IFNULL()` to handle possible NULL mismatches in joins or filters.
   - Ensure all columns referenced exist in the schema and are joined correctly.
3. The corrected query must:
   - Use valid **SQLite** syntax only.
   - Retain the same analytical goal as the original.
   - Reflect schema-defined relationships accurately.
   - Be executable (no unknown aliases or fields).

### Output
Return **only** the modified SQL query — no markdown, no explanation, and no extra text.
"""


    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are an expert SQLite query optimizer focused on modifying queries to return results."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        alternative_query = response.choices[0].message.content.strip()
        log_llm_interaction('query_alternatives.json', prompt, alternative_query)
        return _clean_sql_from_llm(alternative_query)
    except Exception as e:
        print(f"Alternative query generation error: {str(e)}")
        return query

def gpt_correct_sql_query(query, error, plantuml_code, rows_returned=None, selected_tables: Optional[List[str]] = None, db_name: str = None):
    """Fix an SQL query based on the error message and schema."""
    if db_name is None:
        db_name = ACTIVE_DATABASE
    
    # If query executed successfully but returned no results, suggest alternative
    if error is None and rows_returned == 0:
        print("⚠️ Query returned no results. Suggesting alternative query...")
        return suggest_alternative_query(query, plantuml_code, selected_tables=selected_tables, db_name=db_name)
    
    # Check for date calculation issues first
    has_issues, feedback = detect_date_calculation_issues(query)
    if has_issues:
        print("⚠️ Date Calculation Issues Detected:")
        print(feedback)
    
    # Enhanced instructions for SQLite query correction
    correction_rules = """CRITICAL SQLite Query Rules:

1. Table Relationships:
   - Follow foreign key relationships defined in schema
   - Join through intermediary tables when needed
   - Check for correct join conditions
   - Verify table aliases are consistent

2. SQLite Aggregate Functions:
   - Use GROUP_CONCAT() for string aggregation (not GROUP_ or GROUP)
   - GROUP_CONCAT(DISTINCT column) for unique values
   - Optional separator: GROUP_CONCAT(column, ', ')
   - Common pattern: GROUP_CONCAT(DISTINCT column) FILTER (WHERE condition)

3. Common Column Issues:
   - Verify all columns exist in their tables
   - Check for typos in column names
   - Ensure proper table qualification with aliases
   - Match foreign key column names exactly

4. Date Handling:
   - Use julianday() for calculations: julianday(date2) - julianday(date1)
   - Use strftime() only for formatting: strftime('%Y-%m-%d', date)
   - No MySQL functions (DATEDIFF, DATE_FORMAT)
   - For age: julianday('now') - julianday(date_column)

5. Aggregation Rules:
   - Include all non-aggregated columns in GROUP BY
   - Quote column aliases in ORDER BY: "Column Name"
   - Aggregates (COUNT/SUM/AVG) need GROUP BY
   - No GROUP BY for single aggregates

6. Schema Verification:
   - Check column existence before use
   - Follow proper join paths
   - Use correct primary/foreign key relationships
   - Verify table structure in schema

7. General Fixes:
   - Use correct SQLite aggregate functions
   - Replace GROUP_ with GROUP_CONCAT
   - Handle DISTINCT properly in aggregates
   - Use proper string concatenation (||)
"""
    
    # Include business context and build the complete prompt with clear instructions
    business_context = get_business_context(db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    sel_section = f"Selected Tables:\n{json.dumps(selected_tables)}\n\n" if selected_tables else ""
    dt_info = get_current_datetime_info()

    # Build the complete prompt with clear instructions
    prompt = (f"""
{bc_section}
{dt_info}

You are an expert **SQLite query optimizer and debugger**.  
Your task is to analyze and correct the SQL query below so it becomes valid and executable in SQLite.

### Error Context
Original Query:
{query}

Error Message:
{error}
### USe only these tables no other tables to be taken into consideration:
{sel_section}
### Database Schema (PlantUML)
{plantuml_code}
### use these correction rules:
{correction_rules}
### Guidelines
1. First, **understand the schema relationships**:
   - Identify valid table connections using primary–foreign key relationships.
   - Confirm that all referenced columns exist and belong to the correct tables.
2. Then, **fix the query** by addressing:
   - Syntax errors (missing commas, incorrect aliases, invalid SQLite functions).
   - Structural issues (invalid joins, grouping, or non-existent columns).
   - Logical errors such as overly strict join filters or mismatched column names.
3. When adjusting the query:
   - Use **valid SQLite syntax only** (`strftime`, `COALESCE`, `julianday`, etc.).
   - Replace `INNER JOIN` with `LEFT JOIN` **only if** it helps preserve valid data.
   - Keep the analytical meaning of the query intact — do not rewrite it arbitrarily.
   - Ensure all joins and conditions reflect schema-defined relationships.
4. Double-check that the query:
   - Can run successfully in SQLite.
   - References valid table and column names.
   - Has consistent aliasing and balanced parentheses.

### Output
Return **only** the corrected SQL query — no markdown, no explanations, no commentary.
   """)


    try:
        error_lower = str(error).lower()
        
        # For aggregate function errors
        if "no such function" in error_lower and ("group_" in error_lower or "string_agg" in error_lower):
            print("⚠️ Detected invalid aggregate function. Converting to SQLite GROUP_CONCAT...")
            # Simple fix for common GROUP_ to GROUP_CONCAT conversion
            if "group_(" in query.lower():
                query = re.sub(r'GROUP_\(', 'GROUP_CONCAT(', query, flags=re.IGNORECASE)
                return query
        
        # For column/table errors, analyze schema first
        if "no such column" in error_lower or "no such table" in error_lower:
            schema_analysis = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert database schema analyzer. Identify the correct join paths and column relationships."},
                    {"role": "user", "content": f"Analyze this schema and find the correct join path for the tables in this query:\n\nBusiness Context:\n{business_context}\n\nSchema:\n{plantuml_code}\n\nSelected Tables:\n{json.dumps(selected_tables)}\n\nQuery:\n{query}\n\nError:\n{error}"}
                ],
                temperature=0.1
            )
            schema_insights = schema_analysis.choices[0].message.content

            # Now use the schema insights to fix the query
            response = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert SQLite query optimizer specializing in fixing table relationships and join conditions."},
                    {"role": "user", "content": f"{prompt}\n\nSchema Analysis:\n{schema_insights}\n\nSelected Tables:\n{json.dumps(selected_tables)}"}
                ],
                temperature=0.1
            )
        else:
            # For other types of errors, use standard correction
            # Prepare user message including selected tables when provided
            if selected_tables:
                user_msg = prompt + "\n\nSelected Tables:\n" + json.dumps(selected_tables)
            else:
                user_msg = prompt

            response = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[
                    {"role": "system", "content": "You are an expert SQLite query optimizer. Your task is to fix SQL queries that have syntax errors."},
                    {"role": "user", "content": user_msg}
                ],
                temperature=0.1
            )

        fixed_query = response.choices[0].message.content.strip()
        log_llm_interaction('query_corrections.json', prompt, fixed_query)
        
        # Validate the fixed query for common issues
        if '"' in fixed_query and not fixed_query.count('"') % 2 == 0:
            print("⚠️ Warning: Unmatched double quotes detected, fixing...")
            fixed_query = fixed_query.replace('"', "'")
        
        return _clean_sql_from_llm(fixed_query)
        
    except Exception as e:
        print(f"Query correction error: {str(e)}")
        return query

def gpt_reasoning_sql_multi(user_query, plantuml_code, user_business_context: str = None, selected_tables: Optional[List[str]] = None, db_name: str = None):
    """Generate SQL queries from natural language using AI
    
    Args:
        user_query: The natural language query from the user
        plantuml_code: The PlantUML representation of the database schema
        user_business_context: Optional user-provided business context (overrides business_context.txt)
    """
    if db_name is None:
        db_name = ACTIVE_DATABASE
    metadata = read_metadata(db_name=db_name)
    if selected_tables:
        metadata = filter_metadata_by_tables(metadata, selected_tables)
        print(f"DB_UTILS: Filtered metadata to {len(selected_tables)} selected tables")
    metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata available"
    business_context = get_business_context(user_business_context, db_name=db_name)
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""
    sel_section = f"Selected Tables:\n{json.dumps(selected_tables)}\n\n" if selected_tables else ""
    dt_info = get_current_datetime_info()
    try:
        out_path, cat_contexts, cat_content = export_categorical_contexts_txt(db_name=db_name)
        if cat_contexts:
            cat_section = "Categorical Contexts:\n" + cat_content + "\n\n"
        else:
            cat_section = ""
    except Exception as e:
        print(f"[WARN] Could not compute categorical contexts: {e}")
        cat_section = ""
    prompt = f"""
{bc_section}{dt_info}

You are an expert SQL generator for analytics and dashboards, specialized for **SQLite**.

### Context Handling Rules
- Sometimes user-provided business context may contain irrelevant, noisy, or filler terms (e.g., “useless”, “na”, “dummy”, or unrelated text added by QA).  
- **Do NOT treat such words as meaningful business intent.**  
- Focus only on real business information, table meanings, domain language, and patterns that align with the schema, metadata, or actual business logic.  

Table Metadata:
{metadata_str}

Database Schema (PlantUML):
{plantuml_code}
{cat_section}

### Selected Tables (user scope) use only these tables anything outside this scope is forbidden:
{sel_section}
IMPORTANT CONTEXT:
- This prompt targets **SQLite only**. Do NOT use MySQL-only functions (no DATE_FORMAT, no YEAR(), no DATEDIFF).
- Use SQLite date functions and patterns:
  - Formatting: strftime('%Y-%m', date), strftime('%Y', date), strftime('%m', date)
  - Date math: julianday(date1) - julianday(date2); date(julianday(date) +/- N)
  - Aggregation helper: GROUP_CONCAT() is allowed in SQLite.
- CURRENT YEAR for interpreting relative terms ("last", "previous", "next") is **2025**. Replace relative terms with concrete years (e.g., "last year" -> 2024) rather than calling runtime date functions.

PRIMARY RULES (must follow exactly):
1. ✅ ALWAYS return **one single combined SQL query** (no UNIONs, no multiple SELECTs) that consolidates multi-period or multi-condition comparisons using **pivot-style CASE WHEN** columns.
2. ✅ Use `SUM(CASE WHEN <period/condition> THEN <metric> ELSE 0 END)` pattern for each period/condition column.
3. ✅ Group by business keys so each entity yields a single row (e.g., customer, campaign, product).
4. ✅ Use readable aliases (snake or lower_case is allowed for column names, but aliases in examples below should be used):
   - revenue_2024, revenue_2025, total_sales, average_price, total_quantity, top_customer
5. ✅ Prefer JOINs that follow schema foreign-key relationships. Avoid generating joins to columns not present in schema.
6. ✅ Avoid row duplication: when multiple child rows could duplicate parent rows, aggregate on join (SUM, COUNT, GROUP_CONCAT) and group by the parent key(s).
7. ✅ Use COALESCE(...) to handle NULLs where required.
8. ✅ If the user query references "last", "previous", "next", or similar relative terms, convert them to literal year numbers based on the current year 2025 (e.g., previous year → 2024).
9. ✅ Limit output columns to those needed for visualization (prefer ≤ 8 columns).
10. ❌ NEVER emit MySQL-specific functions (YEAR(), DATE_FORMAT(), DATEDIFF, etc.). Replace with strftime('%Y', ...) and julianday patterns.

OUTPUT STRUCTURE (STRICT):
Return two sections exactly in this order and formatting — nothing else:

Title: **AI Reasoning (Structured Format)**

1. **Understanding the User Query**
   - One-line summary of the user request.

2. **Identifying Relevant Tables**
   - Bullet list of the exact tables and columns you will use (table.column). Keep concise.

3. **Query Design Strategy**
   - 2–4 short bullets:
     - How you prevent row-duplication.
     - How you pivot multi-period comparisons into CASE columns.
     - Any NULL handling or join relaxations used.

SQL Query:
<Single optimized SQLite query that follows the rules above and answers the user query; must be one SELECT only, using SUM(CASE WHEN ...) pivot columns where comparisons are requested, end with a semicolon>

ADDITIONAL GUIDANCE:
- When creating period columns, use concrete years (e.g., revenue_2024, revenue_2025). Use strftime('%Y', date_col) in CASE WHEN conditions or compare to string literals like '2024' where appropriate.
- Use LEFT JOIN only when preserving parent rows is required; otherwise use INNER JOIN when the relationship implies mandatory child rows.
- Ensure all referenced columns exist in {plantuml_code} and {metadata_str}.

USER INPUT:
Natural language query if it contains any table name which is not selected in the selected tables, ignore that table and do not use it in the query.:
"{user_query}"
"""

    
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": "You are an intelligent SQL assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        text_output = response.choices[0].message.content

        # --- Split reasoning and queries ---
        reasoning, sql_text = "", ""
        if "SQL Queries:" in text_output:
            parts = text_output.split("SQL Queries:", 1)
            reasoning = parts[0].replace("Reasoning:", "").strip()
            sql_text = parts[1].strip()
        elif "SQL Query:" in text_output:
            # Fallback for singular query
            parts = text_output.split("SQL Query:", 1)
            reasoning = parts[0].replace("Reasoning:", "").strip()
            sql_text = parts[1].strip()
        else:
            sql_text = text_output.strip()

        # Clean the SQL text to remove markdown and other artifacts
        cleaned_sql = _clean_sql_from_llm(sql_text)

        # --- Split into separate queries and validate each one strictly ---
        queries = []
        for q in cleaned_sql.split(';'):
            candidate = q.strip()
            if not candidate:
                continue

            # Only accept queries that contain a SELECT statement.
            # This avoids executing explanatory text beginning with words like 'with' that are not SQL.
            if re.search(r"\bSELECT\b", candidate, flags=re.IGNORECASE):
                queries.append(candidate)
            else:
                # Log skipped candidate for debugging
                print(f"DB_UTILS: Skipping non-SQL candidate from LLM output: {candidate[:200]}")

        return reasoning, queries
    except Exception as e:
        print(f"GPT API Error: {str(e)}")
        return "", []

# --- Visualization Functions ---

def create_auto_visualization(df, title, viz_type):
    """
    Creates a visualization based on the data and a specific visualization type.
    """
    if df.empty or len(df.columns) < 2:
        return None

    # Identify numeric and categorical columns
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    categorical_cols = df.select_dtypes(exclude='number').columns.tolist()

    fig = None

    try:
        if viz_type == 'bar':
            # Heuristic: Use the first categorical column for X and the first numeric for Y.
            x_col = categorical_cols[0] if categorical_cols else df.columns[0]
            y_col = numeric_cols[0] if numeric_cols else df.columns[1]
            fig = px.bar(df, x=x_col, y=y_col, title=title, color_discrete_sequence=['#667eea'])
        elif viz_type == 'line':
            # Heuristic: Use the first categorical/date-like column for X and the first numeric for Y.
            x_col = categorical_cols[0] if categorical_cols else df.columns[0]
            y_col = numeric_cols[0] if numeric_cols else df.columns[1]
            fig = px.line(df, x=x_col, y=y_col, title=title, line_shape='spline', markers=True)
            fig.update_traces(line_color='#764ba2')
        elif viz_type == 'scatter' and len(df.columns) >= 2:
            # Heuristic for scatter: Use the first two numeric columns.
            if len(numeric_cols) >= 2:
                x_col, y_col = numeric_cols[0], numeric_cols[1]
            else: # Fallback if not enough numeric columns
                x_col, y_col = df.columns[0], df.columns[1]
            
            size_col = numeric_cols[1] if len(numeric_cols) > 1 else None
            fig = px.scatter(df, x=x_col, y=y_col, title=title, color=size_col, size=size_col)
        elif viz_type == 'table':
            fig = go.Figure(data=[go.Table(
                header=dict(values=list(df.columns), fill_color='paleturquoise', align='left'),
                cells=dict(values=[df[col] for col in df.columns], fill_color='lavender', align='left'))
            ])
            fig.update_layout(title_text=title)
        elif viz_type == 'pie' and categorical_cols and numeric_cols:
            # Heuristic: Use the first categorical for labels, first numeric for values.
            names_col = categorical_cols[0]
            values_col = numeric_cols[0]
            fig = px.pie(df, names=names_col, values=values_col, title=title)
        elif viz_type == 'donut' and categorical_cols and numeric_cols:
            names_col = categorical_cols[0]
            values_col = numeric_cols[0]
            fig = px.pie(df, names=names_col, values=values_col, title=title, hole=0.4)
        elif viz_type == 'area' and categorical_cols and numeric_cols:
            x_col = categorical_cols[0]
            y_col = numeric_cols[0]
            fig = px.area(df, x=x_col, y=y_col, title=title)
        elif viz_type == 'funnel' and categorical_cols and numeric_cols:
            # Assumes data is ordered for the funnel stages
            x_col = numeric_cols[0]
            y_col = categorical_cols[0]
            fig = px.funnel(df, x=x_col, y=y_col, title=title)
        elif viz_type == 'treemap' and categorical_cols and numeric_cols:
            # Uses all categorical columns for path and first numeric for values
            path_cols = categorical_cols
            values_col = numeric_cols[0]
            fig = px.treemap(df, path=[px.Constant("all")] + path_cols, values=values_col, title=title)
        elif viz_type == 'sunburst' and categorical_cols and numeric_cols:
            # Pre-aggregate data for sunburst to handle large datasets
            path_cols = categorical_cols[:3]  # Limit to 3 levels
            values_col = numeric_cols[0]
            
            # Handle missing or invalid values
            df[values_col] = pd.to_numeric(df[values_col], errors='coerce')
            df = df.dropna(subset=path_cols + [values_col])
            
            # Group by all path columns and sum the values
            agg_df = df.groupby(path_cols)[values_col].sum().reset_index()
            
            # Calculate percentages for filtering
            total = agg_df[values_col].sum()
            agg_df['percentage'] = (agg_df[values_col] / total) * 100
            
            # Enhanced filtering for better visibility
            agg_df = agg_df[agg_df['percentage'] >= 2]  # Increase minimum threshold to 2%
            
            # Sort by value and limit to top 30 entries
            agg_df = agg_df.nlargest(30, values_col)
            
            # Create the sunburst with improved configuration
            fig = px.sunburst(
                agg_df,
                path=path_cols,
                values=values_col,
                title=title,
                branchvalues='total'  # Show cumulative values
            )
            
            # Update layout for better visibility
            fig.update_traces(
                textinfo='label+percent entry',
                hovertemplate='<b>%{label}</b><br>Value: %{value:,.0f}<br>Percentage: %{percentEntry:.1f}%',
                insidetextorientation='radial'
            )
            
            # Update layout
            fig.update_layout(
                margin=dict(t=30, l=0, r=0, b=0),
                uniformtext=dict(minsize=10, mode='hide'),
                showlegend=False
            )
        elif viz_type == 'histogram' and numeric_cols:
            # Uses the first numeric column for distribution
            x_col = numeric_cols[0]
            fig = px.histogram(df, x=x_col, title=title, marginal="rug")
        elif viz_type == 'box' and numeric_cols:
            # Can use a categorical for x-axis and numeric for y-axis, or just numeric
            x_col = categorical_cols[0] if categorical_cols else None
            y_col = numeric_cols[0]
            fig = px.box(df, x=x_col, y=y_col, title=title)
    except Exception as e:
        print(f"Error creating visualization of type '{viz_type}': {e}")
        return None # Return None if the specific viz fails

    if fig:
        fig.update_layout(
            template='plotly_white', # Default to light, JS will override
            font=dict(family="Arial, sans-serif", size=12),
            title_font_size=16,
            showlegend=True
        )
    
    return fig



