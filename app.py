from flask import Flask, render_template, jsonify, request, send_from_directory, session, Response, stream_with_context, send_file
import tempfile
import subprocess
import sys
import db_utils as db, db_utils
import pandas as pd
import json
import plotly.graph_objects as go
import os
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import regex as re
import matplotlib
import pyarrow as pa
import pyarrow.ipc as ipc
import sqlite3
from typing import Iterator, Dict, Any, Optional
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import seaborn as sns
import numpy as np
import time
import logging
import uuid
import requests
from datetime import datetime
from typing import Optional, List, Dict, Tuple, TypedDict
import pickle
import traceback
import json as _json
from langgraph.graph import StateGraph, END
from openai import AzureOpenAI
from pdf_renderer import render_html, html_to_pdf_bytes
from schema_filter import process_tables, extract_puml_entities, extract_metadata

# Load environment variables from .env file
load_dotenv()

# Initialize Flask app
app = Flask(__name__, static_folder='metadata_outputs/static')
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'sql-chatbot-secret-key-change-in-production')

# === Start of Chatbot Integration (Independent) ===
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def extract_params(request):
    """Extract and validate query parameters."""
    params = {}
    if request.is_json:
        params = request.get_json()
    elif request.args:
        params = request.args.to_dict()
    return params

def get_current_database_name() -> str:
    """
    Get the current database name from session or use default.
    MULTI-USER FIX: Each session has its own selected database.
    
    Returns:
        Database name string (e.g., 'gerdau_mock_data')
    """
    # Try to get from session first
    db_name = session.get('current_database')
    if db_name:
        return db_name
    
    # Fallback to default
    return db_utils.ACTIVE_DATABASE

def get_user_business_context():
    """Get user-provided business context from request or session.
    
    Returns:
        User-provided business context string, or None if not available
    """
    # Try to get from request JSON first (for API calls)
    if request.is_json:
        try:
            data = request.get_json()
            if isinstance(data, dict) and 'userBusinessContext' in data:
                ctx = data.get('userBusinessContext', '').strip()
                return ctx if ctx else None
        except Exception:
            pass
    
    # Try to get from request form data
    user_context = request.form.get('userBusinessContext', '').strip()
    if user_context:
        return user_context
    
    # Try to get from session
    user_context = session.get('userBusinessContext', '').strip()
    if user_context:
        return user_context
    
    return None


def get_schema_text(table_names: List[str] = None) -> str:
    """
    Get PUML schema text - filtered by selected tables if provided, otherwise full schema.
    
    Args:
        table_names: Optional list of table names to filter by. If None, returns full schema.
    
    Returns:
        PUML schema as string
    """
    try:
        db_name = get_current_database_name()  # MULTI-USER FIX: Get from session
        logging.info(f"get_schema_text called for db='{db_name}' with table_names={table_names}")
        db_dir = os.path.join(db_utils.DATABASES_DIR, db_name)
        puml_path = os.path.join(db_dir, 'database_schema.puml')
        
        # Use full schema path if in current directory (fallback)
        if not os.path.exists(puml_path):
            puml_path = "database_schema.puml"
        
        if table_names and len(table_names) > 0:
            # Filter schema to only include selected tables
            try:
                # Prefer to pass metadata file when available so process_tables
                # can also return filtered metadata. If metadata.json is missing
                # fall back to extracting PUML entities only.
                metadata_path = os.path.join(db_dir, 'metadata.json')
                if os.path.exists(metadata_path):
                    filtered_schema, _ = process_tables(
                        table_names,
                        puml_file_path=puml_path,
                        metadata_file_path=metadata_path
                    )
                else:
                    logging.warning(f"Metadata file not found: {metadata_path}. Extracting PUML entities only.")
                    filtered_schema = extract_puml_entities(puml_path, table_names)
                logging.info(f"Filtered PUML length={len(filtered_schema)} for tables={table_names}")
                return filtered_schema
            except Exception as e:
                logging.warning(f"Failed to filter schema: {e}. Using full schema.")
        
        # Fallback to full schema
        with open(puml_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logging.error(f"Error getting schema text: {e}")
        raise


def get_metadata_dict(table_names: List[str] = None) -> Dict:
    """
    Get metadata dictionary - filtered by selected tables if provided, otherwise full metadata.
    
    Args:
        table_names: Optional list of table names to filter by. If None, returns full metadata.
    
    Returns:
        Metadata as dictionary
    """
    try:
        db_name = get_current_database_name()  # MULTI-USER FIX: Get from session
        db_dir = os.path.join(db_utils.DATABASES_DIR, db_name)
        metadata_path = os.path.join(db_dir, 'metadata.json')
        
        if not os.path.exists(metadata_path):
            return {}
        
        if table_names and len(table_names) > 0:
            # Filter metadata to only include selected tables
            try:
                _, filtered_metadata = process_tables(
                    table_names,
                    puml_file_path=None,  # We don't need PUML here
                    metadata_file_path=metadata_path
                )
                return filtered_metadata
            except Exception as e:
                logging.warning(f"Failed to filter metadata: {e}. Using full metadata.")
        
        # Fallback to full metadata
        with open(metadata_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Error getting metadata: {e}")
        return {}


@app.route('/api/select_tables', methods=['POST'])
def select_tables():
    """
    API endpoint to select specific tables for focused schema/metadata extraction.
    Stores selection in session for persistence across page reloads.
    
    Expected JSON payload:
    {
        "tables": ["table1", "table2", "table3"]
    }
    
    Returns JSON with confirmation and filtered schema info.
    """
    try:
        data = request.get_json() or {}
        table_list = data.get('tables', [])
        
        if not isinstance(table_list, list):
            return jsonify({'error': 'tables must be a list'}), 400
        
        # Store in Flask session to persist across page reloads
        session['selected_tables'] = table_list
        # Mark session modified so Flask will send updated cookie
        session.modified = True
        # Also persist to disk inside the active database folder as a fallback
        try:
            db_name = get_current_database_name()  # MULTI-USER FIX: Get from session
            db_utils.persist_selected_tables(selected_tables, db_name=db_name)
            print(f"✅ DEBUG: select_tables persisted to disk for DB {db_name}")
        except Exception as e:
            logging.warning(f"Could not persist selected_tables to disk: {e}")

        print(f"✅ DEBUG: select_tables endpoint - set selected_tables = {selected_tables}")
        logging.info(f"✅ Selected tables UPDATED: {selected_tables} (count: {len(selected_tables)})")
        
        return jsonify({
            'status': 'ok',
            'selected_tables': selected_tables,
            'count': len(selected_tables),
            'message': f'Selected {len(selected_tables)} table(s) for analysis'
        })
    except Exception as e:
        logging.error(f"Error selecting tables: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/get_selected_tables', methods=['GET'])
def get_selected_tables():
    """Get the currently selected tables from session."""
    try:
        # Get from session first, then global, then persisted file as fallback
        tables = session.get('selected_tables', None)
        if tables is None:
            tables = selected_tables if isinstance(selected_tables, list) else []
            if not tables:
                try:
                    db_name = get_current_database_name()  # MULTI-USER FIX: Get from session
                    tables = db_utils.load_persisted_selected_tables(db_name=db_name)
                    if tables:
                        print(f"🔍 DEBUG: get_selected_tables() - loaded from persisted file: {tables}")
                except Exception:
                    tables = []
        print(f"🔍 DEBUG: get_selected_tables() - returning selected_tables: {tables}")
        return jsonify({
            'selected_tables': tables,
            'count': len(tables)
        })
    except Exception as e:
        logging.error(f"Error getting selected tables: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/stream-arrow')
def stream_arrow():
    """Stream query results as Apache Arrow record batches."""
    start_time = time.time()
    row_count = 0
    request_id = str(uuid.uuid4())
    batch_size = 10000
    db_name = get_current_database_name()
    
    try:
        sql = request.args.get('query')
        if not sql:
            return jsonify({"error": "No query provided"}), 400
            
        params = extract_params(request)
        
        response = Response(
            stream_with_context(db.stream_to_arrow(sql, db_name=db_name, params=params, batch_size=batch_size)),
            mimetype="application/vnd.apache.arrow.stream"
        )
        
        @response.call_on_close
        def on_close():
            duration = time.time() - start_time
            logging.info("Arrow stream completed", extra={
                "request_id": request_id,
                "duration_seconds": duration,
                "total_rows": row_count,
                "rows_per_second": row_count / duration if duration > 0 else 0
            })
            
        return response
        
    except Exception as e:
        logging.error("Arrow stream initialization error", extra={
            "request_id": request_id,
            "error": str(e),
            "sql": sql if 'sql' in locals() else None
        })
        return jsonify({"error": str(e)}), 500

# Azure OpenAI Configuration (from aarp_sql)
GPT_KEY = os.getenv('AZURE_GPT_API_KEY')
GPT_ENDPOINT = os.getenv('AZURE_GPT_ENDPOINT')
DEPLOYMENT_NAME = os.getenv('AZURE_GPT_DEPLOYMENT_NAME')
API_VERSION = os.getenv('AZURE_GPT_API_VERSION')

# Azure Whisper Configuration (from aarp_sql)
AZURE_OPENAI_ENDPOINT = os.getenv('AZURE_WHISPER_ENDPOINT')
AZURE_WHISPER_API_KEY = os.getenv('AZURE_WHISPER_API_KEY')
WHISPER_DEPLOYMENT_NAME = os.getenv('AZURE_WHISPER_DEPLOYMENT_NAME')
WHISPER_API_VERSION = os.getenv('AZURE_WHISPER_API_VERSION')

# Initialize Azure OpenAI client (from aarp_sql)
client = AzureOpenAI(
    api_key=GPT_KEY,
    api_version=API_VERSION,
    azure_endpoint=GPT_ENDPOINT
)

app.config.update(
    SESSION_COOKIE_SECURE=False,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    PERMANENT_SESSION_LIFETIME=3600
)

# Paths for cached data (from aarp_sql)
# NOTE: CACHE_DIR is now computed per-database in session handlers
# These paths will be computed dynamically based on get_current_database_name()
CACHE_DIR = None  # Will be computed per-request
VECTOR_CACHE_PATH = None
FAISS_INDEX_PATH = None
CONVERSATION_CACHE_PATH = None
CONVERSATION_INDEX_PATH = None

# Global RAG cache directory (not per-database to support multi-user)
RAG_CACHE_DIR = os.path.join(os.getcwd(), 'rag_cache')
os.makedirs(RAG_CACHE_DIR, exist_ok=True)

def get_cache_paths():
    """Get cache paths for RAG system.
    
    Returns:
        Tuple of (CACHE_DIR, VECTOR_CACHE_PATH, FAISS_INDEX_PATH, CONVERSATION_CACHE_PATH, CONVERSATION_INDEX_PATH)
    
    Note: RAG cache is GLOBAL (shared across all users), NOT per-database.
    This allows all users to share the same RAG vector index.
    """
    return (
        RAG_CACHE_DIR,
        os.path.join(RAG_CACHE_DIR, "metadata_vectors.pkl"),
        os.path.join(RAG_CACHE_DIR, "faiss_index.pkl"),
        os.path.join(RAG_CACHE_DIR, "conversation_vectors.pkl"),
        os.path.join(RAG_CACHE_DIR, "conversation_index.pkl")
    )

# Global cache (from aarp_sql)
metadata_cache = None
rag_system = None

# Track selected tables for filtered schema/metadata
selected_tables = []  # List of table names selected by user
conversation_rag = None
plot_buffer = []
logging.basicConfig(filename='SQL_Bot.log', level=logging.INFO, format='%(asctime)s:%(levelname)s:%(message)s')
# === End of Chatbot Integration ===

# --- HTML Routes ---

@app.route('/')
def index():
    """
    Renders the main dashboard page instantly with placeholder values.
    The actual data will be loaded via an AJAX call.
    """
    db_name = os.getenv("DB_NAME") if db.DB_TYPE == 'mysql' else db_utils.SQLITE_DB_FILE
    db_info = {'name': db_name, 'connection_status': 'Checking...'}
    return render_template('index.html',
                           tables=[],
                           db_info=db_info)

@app.route('/static/pdf_template.html')
def pdf_template():
    """Serves the PDF template file from the templates directory."""
    return send_from_directory('templates', 'pdf_template.html')

@app.route('/viz_config.json')
def viz_config_json():
    """Serves the viz_config.json file from the root directory."""
    return send_from_directory('.', 'viz_config.json')

@app.route('/favicon.ico')
def favicon():
    """Handles the browser's request for a favicon."""
    # Return a 204 No Content response to prevent 404 errors in the log
    return '', 204

def extract_params(request):
    """Extract and validate query parameters."""
    params = {}
    if request.is_json:
        params = request.get_json()
    elif request.args:
        params = request.args.to_dict()
    return params

@app.route('/api/stream-ndjson')
def stream_ndjson():
    """Stream query results as NDJSON (newline-delimited JSON)."""
    start_time = time.time()
    row_count = 0
    request_id = str(uuid.uuid4())
    db_name = get_current_database_name()
    
    try:
        sql = request.args.get('query')
        if not sql:
            return jsonify({"error": "No query provided"}), 400
            
        params = extract_params(request)
        
        def generate():
            nonlocal row_count
            
            try:
                for row in db.stream_query(sql, db_name=db_name, params=params):
                    row_count += 1
                    yield json.dumps(row) + "\n"
                    
            except Exception as e:
                error_msg = {"error": str(e)}
                yield json.dumps(error_msg) + "\n"
                logging.error("Stream error", extra={
                    "request_id": request_id,
                    "error": str(e),
                    "sql": sql,
                    "user_agent": request.headers.get('User-Agent')
                })
                
        response = Response(
            stream_with_context(generate()),
            mimetype="application/x-ndjson"
        )
        
        @response.call_on_close
        def on_close():
            duration = time.time() - start_time
            logging.info("Stream completed", extra={
                "request_id": request_id,
                "duration_seconds": duration,
                "total_rows": row_count,
                "rows_per_second": row_count / duration if duration > 0 else 0
            })
            
        response.headers['Response-Row-Count'] = str(row_count)
        return response
        
    except Exception as e:
        logging.error("Stream initialization error", extra={
            "request_id": request_id,
            "error": str(e),
            "sql": sql if 'sql' in locals() else None
        })
        return jsonify({"error": str(e)}), 500
            
        response.headers['Response-Row-Count'] = str(row_count)
        return response
        
    except Exception as e:
        logging.error("Arrow stream initialization error", extra={
            "request_id": request_id,
            "error": str(e),
            "sql": sql if 'sql' in locals() else None
        })
        return jsonify({"error": str(e)}), 500

# --- API Endpoints (for AJAX calls from the frontend) ---

def should_use_streaming(result_size: int) -> bool:
    """Determine if we should use streaming based on result size."""
    STREAM_THRESHOLD = 10000  # Switch to streaming for datasets larger than 10k rows
    return result_size >= STREAM_THRESHOLD

@app.route('/api/initial_data', methods=['GET'])
def initial_data():
    """Provides initial data needed for the dashboard like tables and DB status."""
    db_name = get_current_database_name()  # MULTI-USER FIX: Get from session
    is_connected = db.check_db_connection(db_name=db_name)  # MULTI-USER FIX: Pass db_name
    tables = db.get_tables(db_name=db_name) if is_connected else []
    db_info = {'name': db_name, 'connection_status': '✅ Connected' if is_connected else '❌ Connection Failed'}
    # Include any server-side selected tables so the frontend can sync state
    sel = []
    try:
        # Prefer session value so front-end state matches user's session cookie
        sel = session.get('selected_tables', None)
        if sel is None:
            # If empty, try persisted file
            try:
                persisted = db_utils.load_persisted_selected_tables(db_name=db_name)
                if persisted:
                    sel = persisted
                    # also set session so subsequent requests see it
                    session['selected_tables'] = sel
                    session.modified = True
            except Exception:
                pass
        if not sel:
            sel = []
    except Exception:
        sel = []
    return jsonify({'tables': tables, 'db_info': db_info, 'selected_tables': sel})

@app.route('/api/generate_kpis', methods=['POST'])
def generate_kpis():
    """Generates AI-powered KPIs, executes them, and returns the results.
    
    Includes error recovery: if a KPI query fails, attempts to correct it via LLM.
    Uses filtered schema/metadata if tables are selected, otherwise uses full schema.
    """
    db_name = get_current_database_name()
    
    # CRITICAL MULTI-USER FIX: Always get selected_tables from current database context
    # Never use global selected_tables variable - it causes cross-database contamination
    selected_tables = []
    
    # Try session first
    try:
        if 'selected_tables' in session:
            selected_tables = session.get('selected_tables', [])
            print(f"🔄 DEBUG: Got selected_tables from session: {selected_tables}")
    except Exception:
        pass

    # If still empty, try persisted file for current database
    if not selected_tables:
        try:
            persisted = db_utils.load_persisted_selected_tables(db_name=db_name)
            if persisted:
                selected_tables = persisted
                print(f"🔄 DEBUG: Got selected_tables from persisted file for db '{db_name}': {selected_tables}")
        except Exception:
            pass
    
    logging.info(f"🔍 API /api/generate_kpis called for db='{db_name}'. selected_tables={selected_tables} (len: {len(selected_tables) if selected_tables else 0})")
    print(f"DEBUG: generate_kpis - db_name={db_name}, selected_tables={selected_tables}")
    # Get schema - filtered if tables are selected, otherwise full
    schema_text = get_schema_text(selected_tables if selected_tables else None)
    logging.info(f"Schema text length: {len(schema_text) if schema_text else 0}")
    if not schema_text:
        return jsonify({'error': 'Could not read schema file.'}), 500

    # Get user-provided business context if available
    user_context = get_user_business_context()
    
    kpi_suggestions = db.gpt_generate_kpi_queries(schema_text, db_name=db_name, user_business_context=user_context, selected_tables=selected_tables)
    if not kpi_suggestions:
        return jsonify([])

    kpi_results = []
    for kpi_index, kpi in enumerate(kpi_suggestions):
        query_to_execute = kpi['sql_query']
        df, error = db.execute_query(query_to_execute, db_name=db_name)
        
        # Self-healing loop: If the query fails, try to correct it up to 2 times.
        max_attempts = 2
        attempt = 0
        while error and attempt < max_attempts:
            attempt += 1
            print(f"KPI '{kpi['title']}': Query failed (attempt {attempt}/{max_attempts}). Error: {error}")
            corrected_query = db.gpt_correct_sql_query(query_to_execute, str(error), schema_text, db_name=db_name, selected_tables=selected_tables)
            if corrected_query == query_to_execute:  # If no changes were made
                print(f"  → LLM returned same query, stopping correction attempts.")
                break
            print(f"  → AI suggested correction: {corrected_query}")
            df, error = db.execute_query(corrected_query, db_name=db_name)
            if not error:
                # If correction is successful, update the query in the KPI
                kpi['sql_query'] = corrected_query
                query_to_execute = corrected_query
                print(f"  → Correction successful!")
                break
            query_to_execute = corrected_query  # Try to fix the corrected query
        
        if error:
            print(f"KPI '{kpi['title']}': Query failed after {max_attempts} correction attempts. Skipping this KPI. Final error: {error}")
            continue
        
        # If query succeeded but returned no results, try to get alternatives
        if df.empty:
            print(f"KPI '{kpi['title']}': Query returned 0 rows. Attempting alternative approaches...")
            max_alt_attempts = 2
            alt_attempts = 0
            last_attempted = query_to_execute
            
            while alt_attempts < max_alt_attempts and df.empty:
                alt_attempts += 1
                print(f"  → Alternative attempt {alt_attempts}/{max_alt_attempts}")
                # Ask LLM to suggest an alternative query approach
                alternative_query = db.suggest_alternative_query(last_attempted, schema_text, reason="no_results", selected_tables=selected_tables, db_name=db_name)
                if alternative_query == last_attempted:
                    print(f"  → LLM returned same query, stopping alternative attempts.")
                    break
                print(f"  → Alternative query: {alternative_query}")
                df, error = db.execute_query(alternative_query, db_name=db_name)
                if error:
                    print(f"  → Alternative failed with error: {error}")
                    last_attempted = alternative_query
                    break
                elif not df.empty:
                    print(f"  → Alternative successful! Got {len(df)} rows.")
                    kpi['sql_query'] = alternative_query
                    query_to_execute = alternative_query
                    break
                last_attempted = alternative_query
        
        if not df.empty:
            label = None
            value = None

            if len(df.columns) == 1:
                # Single-value KPI (e.g., Total Revenue)
                value = df.iloc[0, 0]
            elif len(df.columns) >= 2:
                # Two-value KPI (e.g., Top Customer, 1234.56)
                label = str(df.iloc[0, 0])
                value = df.iloc[0, 1]

            # Convert numpy numeric types to native Python types for JSON serialization
            if hasattr(value, 'item'):
                # This handles numpy.int64, numpy.float64, etc.
                value = value.item()

            if value is not None:
                # Check if the KPI title suggests it's a currency value.
                currency_keywords = ['revenue', 'sales', 'spending', 'value', 'price', 'amount', 'cost', 'discount']
                is_currency = any(keyword in kpi['title'].lower() for keyword in currency_keywords)

                # Format the numeric value for better display
                if isinstance(value, (int, float)):
                    if abs(value) >= 1000:
                        formatted_value = f"{value:,.0f}" # Comma separator for thousands
                    else:
                        formatted_value = f"{value:,.2f}" # Two decimal places for smaller numbers/currency
                else:
                    formatted_value = str(value)

                # Send both the raw numeric value for calculations and the formatted string for display
                kpi_results.append({
                    'title': kpi['title'], 
                    'label': label, 
                    'value': formatted_value, 
                    'raw_value': value, 
                    'query': kpi['sql_query'], 
                    'is_currency': is_currency,
                    'is_ai': True # Add a flag to identify AI-generated KPIs
                })
        else:
            print(f"KPI '{kpi['title']}': Query returned no results after {max_alt_attempts} alternative attempts. Skipping.")

    return jsonify(kpi_results)

@app.route('/api/generate_insights', methods=['POST'])
def generate_insights():
    """Generates AI-powered visualization queries and chart data.
    
    Uses filtered schema/metadata if tables are selected, otherwise uses full schema.
    """
    db_name = get_current_database_name()
    
    # CRITICAL MULTI-USER FIX: Always get selected_tables from current database context
    # Never use global selected_tables variable - it causes cross-database contamination
    selected_tables = []
    
    # Try session first
    try:
        if 'selected_tables' in session:
            selected_tables = session.get('selected_tables', [])
            print(f"🔄 DEBUG: Got selected_tables from session: {selected_tables}")
    except Exception:
        pass
    
    # If still empty, try persisted file for current database
    if not selected_tables:
        try:
            persisted = db_utils.load_persisted_selected_tables(db_name=db_name)
            if persisted:
                selected_tables = persisted
                print(f"🔄 DEBUG: Got selected_tables from persisted file for db '{db_name}': {selected_tables}")
        except Exception:
            pass
    
    logging.info(f"🎨 API /api/generate_insights called for db='{db_name}'. selected_tables={selected_tables}")
    print(f"DEBUG: generate_insights - db_name={db_name}, selected_tables={selected_tables}")
    # Get schema - filtered if tables are selected, otherwise full
    schema_text = get_schema_text(selected_tables if selected_tables else None)
    logging.info(f"Schema text length: {len(schema_text) if schema_text else 0}")
    if not schema_text:
        return jsonify({'error': 'Could not read schema file.'}), 500

    # Get user-provided business context if available
    user_context = get_user_business_context()

    # Step 1: Generate SQL queries
    sql_queries = db.gpt_generate_insight_queries(schema_text, db_name=db_name, user_business_context=user_context, selected_tables=selected_tables)
    if not sql_queries:
        return jsonify([]) # Return empty if no queries were generated

    # Step 2: Get visualization suggestions for the generated queries
    viz_suggestions = db.gpt_suggest_visualizations(sql_queries, user_business_context=user_context, db_name=db_name)
    
    visualizations = []
    if viz_suggestions:
        for i, suggestion in enumerate(viz_suggestions):
            query_to_execute = suggestion['sql_query']
            df, error = db.execute_query(query_to_execute, db_name=db_name)

            # Self-healing loop: If the query fails, try to correct it up to 2 times.
            max_attempts = 2
            attempt = 0
            while error and attempt < max_attempts:
                attempt += 1
                print(f"Query failed (attempt {attempt}/{max_attempts}). Error: {error}")
                corrected_query = db.gpt_correct_sql_query(query_to_execute, str(error), schema_text, db_name=db_name, selected_tables=selected_tables)
                if corrected_query == query_to_execute:  # If no changes were made
                    break
                print(f"AI suggested correction: {corrected_query}")
                df, error = db.execute_query(corrected_query, db_name=db_name)
                if not error:
                    # If correction is successful, update the query in the suggestion
                    viz_suggestions[i]['sql_query'] = corrected_query
                    suggestion['sql_query'] = corrected_query
                    break
                query_to_execute = corrected_query  # Try to fix the corrected query
            
            if error:
                print(f"Query failed after {max_attempts} correction attempts. Skipping this visualization. Final error: {error}")
                continue

            if df.empty:
                print("Query returned no results. Attempting to find alternative query...")
                # Try multiple alternative queries (LLM-based) to recover from empty results
                alt_attempts = 0
                max_alt_attempts = 2
                last_attempted = query_to_execute
                while alt_attempts < max_alt_attempts and (df.empty and not error):
                    alt_attempts += 1
                    alternative_query = db.gpt_correct_sql_query(last_attempted, None, schema_text, db_name=db_name, rows_returned=0, selected_tables=selected_tables)
                    if not alternative_query or alternative_query.strip() == last_attempted.strip():
                        print(f"Alternative attempt {alt_attempts} returned same or empty query, stopping attempts.")
                        break
                    print(f"Trying alternative query (attempt {alt_attempts}/{max_alt_attempts}): {alternative_query}")
                    df, error = db.execute_query(alternative_query, db_name=db_name)
                    last_attempted = alternative_query
                    if not error and not df.empty:
                        viz_suggestions[i]['sql_query'] = alternative_query
                        suggestion['sql_query'] = alternative_query
                        print("Alternative query successful!")
                        break
                    else:
                        print(f"Alternative attempt {alt_attempts} did not return results (error={error}).")

            if not df.empty:
                # Use the first suggestion as the default visualization
                current_viz_options = suggestion.get('viz_suggestions', [])
                default_viz_type = current_viz_options[0]['type'] if current_viz_options else 'table'
                fig = db.create_auto_visualization(df, suggestion['title'], default_viz_type)
                # Identify which columns in the result are likely currency
                currency_keywords = ['revenue', 'sales', 'spending', 'value', 'price', 'amount', 'cost', 'discount', 'total']
                currency_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in currency_keywords)]
                visualizations.append({
                    'graph_json': fig.to_json() if fig else None,
                    'query': suggestion['sql_query'],
                    'insight': suggestion['title'],
                    'viz_suggestions': current_viz_options,
                    'data_json': df.to_dict(orient='records'),
                    'columns': df.columns.tolist(),
                    'currency_columns': currency_cols
                })
    return jsonify(visualizations)

@app.route('/api/natural_language_query', methods=['POST'])
def natural_language_query():
    """Processes a natural language query to generate and execute SQL.
    
    Uses filtered schema/metadata if tables are selected, otherwise uses full schema.
    """
    db_name = get_current_database_name()
    
    # CRITICAL MULTI-USER FIX: Always get selected_tables from current database context
    selected_tables = []
    try:
        if 'selected_tables' in session:
            selected_tables = session.get('selected_tables', [])
            print(f"🔄 DEBUG: Got selected_tables from session: {selected_tables}")
    except Exception:
        pass
    
    # If still empty, try persisted file for current database
    if not selected_tables:
        try:
            persisted = db_utils.load_persisted_selected_tables(db_name=db_name)
            if persisted:
                selected_tables = persisted
                print(f"🔄 DEBUG: Got selected_tables from persisted file for db '{db_name}': {selected_tables}")
        except Exception:
            pass
    
    data = request.json
    user_query = data.get('query')
    
    logging.info(f"📝 API /api/natural_language_query called for db='{db_name}'. selected_tables={selected_tables}")
    print(f"DEBUG: natural_language_query - db_name={db_name}, selected_tables={selected_tables}")
    # Get schema - filtered if tables are selected, otherwise full
    schema_text = get_schema_text(selected_tables if selected_tables else None)
    logging.info(f"Schema text length: {len(schema_text) if schema_text else 0}")

    if not user_query:
        return jsonify({'error': 'Query is required.'}), 400

    # Get user-provided business context if available
    user_context = get_user_business_context()

    reasoning, sql_queries = db.gpt_reasoning_sql_multi(user_query, schema_text, user_business_context=user_context, selected_tables=selected_tables, db_name=db_name)

    # Step 2: Get visualization suggestions for the generated queries
    viz_suggestions = db.gpt_suggest_visualizations(sql_queries, user_business_context=user_context, db_name=db_name)

    results = []
    for i, query in enumerate(sql_queries):
        df, _ = db.execute_query(query, db_name=db_name)
        # The function returns two values, we only need the first one here.
        insights_text, _ = db.gpt_generate_analytical_insights([df], user_query, user_business_context=user_context, selected_tables=selected_tables, db_name=db_name) if not df.empty else (None, None)

        # Find the matching visualization suggestion for the current query
        suggestion = next((s for s in viz_suggestions if s['sql_query'] == query), None)
        viz_suggestions_list = suggestion.get('viz_suggestions', []) if suggestion else []

        results.append({
            'query': query,
            'data_json': json.loads(df.to_json(orient='records', date_format='iso')) if not df.empty else [],
            # Filter out columns ending in '_id' to improve UX
            'columns': [col for col in df.columns if not col.lower().endswith('_id')] if not df.empty else [],
            'insights': insights_text,
            'rows': len(df),
            'viz_suggestions': viz_suggestions_list # Add the visualization types to the response
        })

    return jsonify({'reasoning': reasoning, 'results': results})

@app.route('/api/direct_query', methods=['POST'])
def direct_query():
    """
    Handles the direct query from the new "Insights" tab.
    Generates a single SQL query, executes it, and returns insights.
    
    Uses filtered schema/metadata if tables are selected, otherwise uses full schema.
    """
    db_name = get_current_database_name()
    
    # CRITICAL MULTI-USER FIX: Always get selected_tables from current database context
    selected_tables = []
    try:
        if 'selected_tables' in session:
            selected_tables = session.get('selected_tables', [])
            print(f"🔄 DEBUG: Got selected_tables from session: {selected_tables}")
    except Exception:
        pass
    
    # If still empty, try persisted file for current database
    if not selected_tables:
        try:
            persisted = db_utils.load_persisted_selected_tables(db_name=db_name)
            if persisted:
                selected_tables = persisted
                print(f"🔄 DEBUG: Got selected_tables from persisted file for db '{db_name}': {selected_tables}")
        except Exception:
            pass
    
    data = request.json
    user_query = data.get('query')

    if not user_query:
        return jsonify({'error': 'Query is required.'}), 400

    logging.info(f"🔍 API /api/direct_query called. server selected_tables={selected_tables}")
    print(f"DEBUG: direct_query - selected_tables = {selected_tables}")
    # Get schema - filtered if tables are selected, otherwise full
    schema_text = get_schema_text(selected_tables if selected_tables else None)
    logging.info(f"Schema text length: {len(schema_text) if schema_text else 0}")

    # Get user-provided business context if available
    user_context = get_user_business_context()

    # Step 1: Generate multiple queries to comprehensively answer the user's question
    reasoning, sql_queries = db.gpt_reasoning_sql_multi(user_query, schema_text, user_business_context=user_context, selected_tables=selected_tables, db_name=db_name)

    # Step 2: Execute all queries and collect the results
    all_dfs = []
    all_df_html = ""
    for i, sql in enumerate(sql_queries):
        # Safety: ensure we only execute valid SELECT statements returned by the LLM
        if not re.search(r"\bSELECT\b", sql, flags=re.IGNORECASE):
            logging.warning(f"/api/direct_query: Skipping non-SQL LLM output for query {i+1}: {sql[:200]}")
            print(f"DEBUG: /api/direct_query skipping non-SQL LLM output: {sql[:200]}")
            continue

        df, _ = db.execute_query(sql, db_name=db_name)
        if not df.empty:
            all_dfs.append(df)
            all_df_html += f"<h5>Query {i+1} Results:</h5>"
            all_df_html += df.to_html(classes="table table-striped table-hover", index=False)
            all_df_html += "<hr>"

    if not all_dfs:
        all_df_html = "<div class='alert alert-warning'>No data returned from any of the generated queries.</div>"

    # Step 3: Generate a single, consolidated insight from all the collected data
    insights_text, suggested_kpi = db.gpt_generate_analytical_insights(all_dfs, user_query, user_business_context=user_context, selected_tables=selected_tables, db_name=db_name)

    # Add currency detection logic for the suggested KPI
    if suggested_kpi and 'value' in suggested_kpi and suggested_kpi['value'] is not None:
        value = suggested_kpi['value']
        try:
            numeric_value = float(str(value).replace(',', ''))
            suggested_kpi['raw_value'] = numeric_value
            currency_keywords = ['revenue', 'sales', 'spending', 'value', 'price', 'amount', 'cost', 'discount']
            is_currency = any(keyword in suggested_kpi['title'].lower() for keyword in currency_keywords)
            suggested_kpi['is_currency'] = is_currency
        except (ValueError, TypeError):
            suggested_kpi['raw_value'] = None
            suggested_kpi['is_currency'] = False

    # Prepare raw data for CSV download
    raw_data = {
        'data': [df.to_dict('records') for df in all_dfs] if all_dfs else [],
        'columns': [df.columns.tolist() for df in all_dfs] if all_dfs else []
    }

    return jsonify({
        'reasoning': reasoning,
        'sql_query': ";\n\n".join(sql_queries), # Join all queries for display
        'df_html': all_df_html,
        'insights': insights_text,
        'suggested_kpi': suggested_kpi,
        'raw_data': raw_data
    })


# === Start of Chatbot Integration (Independent) ===
# Copied directly from aarp_sql/app.py

class GraphState(TypedDict):
    """State object for the LangGraph workflow"""
    user_query: str
    db_name: str  # MULTI-USER FIX: Track database per workflow instance
    selected_tables: List[str]  # MULTI-USER FIX: Track selected tables per workflow instance
    metadata: str
    relevant_context: str
    is_data_query: bool
    is_irrelevant: bool
    requires_plot: bool
    sql_query: Optional[str]
    sql_output: Optional[List]
    sql_error: Optional[str]
    plot_code: Optional[str]
    plot_image: Optional[str]
    plot_error: Optional[str]
    summary: str
    thought_process: str
    logs: List[Dict]
    conversation_history: List[Dict]
    relevant_conversation_context: str
    retry_count: int


def get_metadata_dict(db_name: str = None, table_names: List[str] = None) -> dict:
    """
    Load and optionally filter metadata by selected tables.
    
    Args:
        db_name: Database name (required - no fallback to ACTIVE_DATABASE)
        table_names: Optional list of table names to filter by.
    
    Returns:
        Filtered metadata dict or full metadata if no filter provided.
    """
    if db_name is None:
        raise ValueError("CRITICAL: db_name is required in get_metadata_dict. Do not use ACTIVE_DATABASE.")
    
    try:
        metadata_path = os.path.join(db_utils.DATABASES_DIR, db_name, 'metadata.json')
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        # If specific tables requested, filter to those only
        if table_names:
            filtered = {k: v for k, v in metadata.items() if k in table_names}
            logging.info(f"Filtered metadata from {len(metadata)} tables to {len(filtered)} selected: {list(filtered.keys())}")
            return filtered
        
        return metadata
    except Exception as e:
        logging.error(f"Failed to load metadata for db '{db_name}': {e}")
        return {}


def check_table_scope_violation(user_query: str, selected_tables: List[str]) -> Optional[str]:
    """
    Check if user query mentions tables outside their selected scope.
    
    Returns:
        Warning/error message if violation found, None if OK.
    """
    if not selected_tables:
        # No selection = all tables available, no violation
        return None
    
    try:
        # Get all available table names from metadata
        metadata_path = os.path.join(db_utils.DATABASES_DIR, db_utils.ACTIVE_DATABASE, 'metadata.json')
        with open(metadata_path, "r") as f:
            all_metadata = json.load(f)
        
        all_table_names = set(all_metadata.keys())
        selected_set = set(selected_tables)
        unselected_tables = all_table_names - selected_set
        
        # Check if query mentions any unselected tables
        query_lower = user_query.lower()
        mentioned_unselected = []
        for table in unselected_tables:
            if table.lower() in query_lower:
                mentioned_unselected.append(table)
        
        if mentioned_unselected:
            return f"⚠️ You mentioned table(s) {mentioned_unselected} which are not in your selected scope. You can only query: {selected_tables}"
        
        return None
    except Exception as e:
        logging.error(f"Error checking table scope: {e}")
        return None


def load_metadata(db_name: str = None, selected_tables: List[str] = None):
    """Load metadata from JSON file, filtered by selected tables if any
    
    Args:
        db_name: Database name (required - no fallback to ACTIVE_DATABASE)
        selected_tables: List of tables to filter by (optional)
    """
    global metadata_cache
    
    if db_name is None:
        raise ValueError("CRITICAL: db_name is required in load_metadata. Do not use ACTIVE_DATABASE.")
    
    # Get selected tables from parameter or session if not provided
    if selected_tables is None:
        try:
            selected_tables = session.get('selected_tables', [])
        except RuntimeError:
            # Outside request context - use empty list
            selected_tables = []
    
    try:
        metadata_path = os.path.join(db_utils.DATABASES_DIR, db_name, 'metadata.json')
        with open(metadata_path, "r") as f:
            full_metadata = json.load(f)
        
        # If user has selected specific tables, filter to those only
        if selected_tables:
            filtered_metadata = {k: v for k, v in full_metadata.items() if k in selected_tables}
            metadata_json = json.dumps(filtered_metadata)
            print(f"📌 load_metadata: Filtered metadata from {len(full_metadata)} tables to {len(filtered_metadata)} selected")
            return metadata_json
        else:
            # No selection, return full metadata
            metadata_json = json.dumps(full_metadata)
            print(f"📌 load_metadata: No selection, returning all {len(full_metadata)} tables")
            return metadata_json
    except Exception as e:
        logging.error(f"Failed to load metadata for db '{db_name}': {e}")
        return "{}"


def update_cache_paths():
    """Update app-level cache paths after active database changes."""
    global CACHE_DIR, VECTOR_CACHE_PATH, FAISS_INDEX_PATH, CONVERSATION_CACHE_PATH, CONVERSATION_INDEX_PATH, metadata_cache
    # Get cache paths for current database session
    CACHE_DIR, VECTOR_CACHE_PATH, FAISS_INDEX_PATH, CONVERSATION_CACHE_PATH, CONVERSATION_INDEX_PATH = get_cache_paths()
    # Clear cached metadata so it will be reloaded from the selected DB
    metadata_cache = None


@app.route('/api/available_databases', methods=['GET'])
def available_databases():
    """Return a list of available databases (folders) under the `database/` dir."""
    try:
        dbs = db_utils.list_databases()
        return jsonify({'databases': dbs})
    except Exception as e:
        logging.error(f"Error listing databases: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/select_database', methods=['POST'])
def select_database():
    """Set the active database for this user session.
    
    MULTI-USER FIX: Stores database selection in Flask session instead of global state.
    Each user gets their own database selection.
    
    Expected JSON: {"database": "<name>"}
    """
    data = request.get_json() or {}
    db_name = data.get('database')
    if not db_name:
        return jsonify({'error': 'database field is required'}), 400

    try:
        # Validate that the database exists
        dbs = db_utils.list_databases()
        if db_name not in dbs:
            return jsonify({'error': f"Database '{db_name}' not found"}), 404
        
        # MULTI-USER FIX: Store in session instead of global
        session['current_database'] = db_name
        session.modified = True
        
        # CRITICAL: Load the new database's selected tables (or empty list if none persisted)
        # This ensures subsequent KPI/insight generation uses the correct tables
        try:
            persisted_tables = db_utils.load_persisted_selected_tables(db_name=db_name)
            session['selected_tables'] = persisted_tables if persisted_tables else []
        except Exception as e:
            print(f"Could not load persisted tables for db '{db_name}': {e}")
            session['selected_tables'] = []
        session.modified = True
        
        logging.info(f"Database switched to '{db_name}' for session")
        return jsonify({'active_database': db_name, 'status': 'ok'})
    except Exception as e:
        logging.error(f"Failed to set active database: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/db_tables/<db_name>', methods=['GET'])
def db_tables(db_name):
    """Return a list of all tables for a specific database.
    
    Always returns ALL available tables for the database, so user can select/deselect any table.
    Also returns which tables are currently selected so frontend can pre-check them.
    """
    try:
        # Fetch tables for the given database
        db_path = os.path.join(db_utils.DATABASES_DIR, db_name, f"{db_name}.db")
        
        if not os.path.exists(db_path):
            return jsonify({'error': f'Database {db_name} not found'}), 404
        
        # Use SQLite directly to fetch tables without switching the active DB
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;")
        all_tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        # Get currently selected tables (for pre-checking in frontend)
        selected_tables = session.get('selected_tables', None)
        if selected_tables is None:
            # try server global
            server_global = globals().get('selected_tables', [])
            selected_tables = server_global if isinstance(server_global, list) else []
            # try persisted file if still empty
            if not selected_tables:
                try:
                    persisted = db_utils.load_persisted_selected_tables(db_name=db_name)
                    if persisted:
                        selected_tables = persisted
                        print(f"📌 /api/db_tables: loaded selected_tables from persisted file: {selected_tables}")
                except Exception:
                    pass

        # Always return ALL tables, but indicate which are currently selected
        print(f"📌 /api/db_tables: returning all {len(all_tables)} tables; currently selected: {selected_tables}")

        return jsonify({
            'tables': all_tables, 
            'selected_tables': selected_tables,  # which ones are currently selected
            'total_available': len(all_tables)
        })
    except Exception as e:
        logging.error(f"Error fetching tables for database {db_name}: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/save_business_context', methods=['POST'])
def save_business_context():
    """Save user-provided business context to the session.
    
    This allows users to provide custom business context via the UI,
    which will override the default business_context.txt file.
    """
    try:
        data = request.get_json() if request.is_json else {}
        user_context = data.get('userBusinessContext', '').strip()
        
        if user_context:
            # Store in Flask session
            session['userBusinessContext'] = user_context
            session.modified = True
            return jsonify({'success': True, 'message': 'Business context saved'})
        else:
            # Clear context if empty
            session.pop('userBusinessContext', None)
            session.modified = True
            return jsonify({'success': True, 'message': 'Business context cleared'})
    except Exception as e:
        logging.error(f"Error saving business context: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate_pdf', methods=['POST'])
def generate_pdf():
    """Generate and download a PDF report of the current dashboard state.
    
    Expected JSON payload:
    {
        "title": "Dashboard Report",
        "query": "User's data query",
        "insights": "Key insights from analysis",
        "ai_reasoning": "AI-generated reasoning",
        "chart1": "data:image/png;base64,...",
        "chart2": "data:image/png;base64,...",
        "chart3": "data:image/png;base64,...",
        "chart4": "data:image/png;base64,..."
    }
    
    Returns: PDF file download
    """
    response_data = None
    try:
        # Extract JSON payload
        if not request.is_json:
            logging.error("Request is not JSON. Content-Type: " + str(request.content_type))
            response_data = {'error': 'Request must be JSON', 'status': 'error'}
            return jsonify(response_data), 400
        
        data = request.get_json(force=True, silent=True)
        
        if not data:
            logging.error("Empty JSON payload received")
            response_data = {'error': 'Empty JSON payload', 'status': 'error'}
            return jsonify(response_data), 400
        
        logging.info(f"PDF generation request received with keys: {list(data.keys())}")
        
        # Prepare context for template rendering
        context = {
            'title': data.get('title', 'Dashboard Report'),
            'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'query': data.get('query', 'N/A'),
            'insights': data.get('insights', ''),
            'ai_reasoning': data.get('ai_reasoning', ''),
            'chart1': data.get('chart1', ''),
            'chart2': data.get('chart2', ''),
            'chart3': data.get('chart3', ''),
            'chart4': data.get('chart4', ''),
        }
        
        logging.info("Rendering HTML template...")
        # Render HTML template with Jinja2
        html_content = render_html('pdf_template.html', context)
        
        if not html_content or len(html_content) < 100:
            logging.error("HTML content is too short or empty")
            response_data = {'error': 'Failed to render HTML template', 'status': 'error'}
            return jsonify(response_data), 500
        
        logging.info(f"HTML rendered successfully. Length: {len(html_content)}")
        logging.info("Converting HTML to PDF...")
        
        # Convert HTML to PDF bytes using Playwright
        pdf_bytes = html_to_pdf_bytes(html_content)
        
        if not pdf_bytes or len(pdf_bytes) < 1000:
            logging.error(f"PDF generation resulted in invalid data. Size: {len(pdf_bytes) if pdf_bytes else 0}")
            response_data = {'error': 'Failed to generate valid PDF', 'status': 'error'}
            return jsonify(response_data), 500
        
        logging.info(f"PDF generated successfully. Size: {len(pdf_bytes)} bytes")
        
        # Return PDF as file download
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name='dashboard_report.pdf'
        )
    
    except Exception as e:
        error_msg = str(e)
        logging.error(f"Error generating PDF: {error_msg}", exc_info=True)
        try:
            response_data = {
                'error': 'Failed to generate PDF',
                'details': error_msg[:500],  # Limit error message length
                'status': 'error'
            }
            return jsonify(response_data), 500
        except Exception as json_error:
            logging.error(f"Failed to create error JSON: {json_error}")
            # Last resort: return plain text error
            return f"Error: {error_msg[:200]}", 500

def get_current_date_info():
    """Get current date information for time-based queries"""
    now = datetime.now()
    return {
        "current_date": now.strftime("%Y-%m-%d"),
        "current_year": now.year,
        "current_month": now.month,
        "current_day": now.day
    }

def process_code(code):
    """Clean code from markdown and artifacts"""
    noise_list = ["```python", "python```", "```sql", "sql```", "```"]
    for noise in noise_list:
        code = code.replace(noise, "")
    return code.strip()

def extract_sql_code(response):
    """Extract SQL code from response"""
    response = response.strip()
    
    if '```' in response:
        pattern = r"```(?:sql|SQL)?\s*(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            response = matches[0].strip()

    # Fix for the "near 'sql': syntax error" issue.
    # The LLM sometimes prepends 'sql' to the query.
    if response.lower().startswith('sql '):
        response = response[4:]

    response = response.replace('`', '').strip()
    response = response.replace("SQLite", "").strip() # Remove SQLite keyword if present
    response = response.replace("sql", "").strip()
   
    
    return response

def extract_python_code(response):
    """Extract Python code from response"""
    if '```python' in response:
        pattern = r"```python\s*(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            return matches[0].strip()
    elif '```' in response:
        pattern = r"```\s*(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            return matches[0].strip()
    return response.strip()

def get_available_products() -> List[str]:
    """Get list of unique product names from Fulfillment table"""
    try:
        conn = sqlite3.connect(db_utils.SQLITE_DB_FILE)
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT Product_Name FROM Fulfillment WHERE Product_Name IS NOT NULL")
        products = [row[0] for row in cursor.fetchall()]
        conn.close()
        return products
    except Exception as e:
        logging.error(f"Error fetching products: {e}")
        return []


def find_closest_product_name(user_input: str, available_products: List[str]) -> Tuple[str, float]:
    """
    Find the closest matching product name using fuzzy matching.
    Returns (matched_product, similarity_score)
    """
    from difflib import SequenceMatcher
    
    user_input_clean = user_input.strip().lower()
    best_match = None
    best_score = 0.0
    
    for product in available_products:
        if product is None:
            continue
            
        product_clean = product.strip().lower()
        
        # Exact match (case-insensitive)
        if user_input_clean == product_clean:
            return product, 1.0
        
        # Calculate similarity
        similarity = SequenceMatcher(None, user_input_clean, product_clean).ratio()
        
        # Also check if one is contained in the other
        if user_input_clean in product_clean or product_clean in user_input_clean:
            similarity = max(similarity, 0.8)
        
        if similarity > best_score:
            best_score = similarity
            best_match = product
    
    return best_match, best_score


def extract_product_names_from_query(query: str) -> List[str]:
    """Extract potential product names from user query"""
    # Look for quoted strings
    quoted_pattern = r'["\']([^"\']+)["\']'
    quoted_matches = re.findall(quoted_pattern, query)
    
    if quoted_matches:
        return quoted_matches
    
    # Look for common patterns like "product X" or "sale of X"
    product_patterns = [
        r'product\s+"?([^"]+?)"?\s+',
        r'sale of\s+"?([^"]+?)"?\s+',
        r'sales of\s+"?([^"]+?)"?\s+',
    ]
    
    for pattern in product_patterns:
        matches = re.findall(pattern, query.lower())
        if matches:
            return matches
    
    return []

def handle_irrelevant_query(state: GraphState) -> GraphState:
    """Handle queries unrelated to the database"""
    state["logs"].append({
        "stage": "Irrelevant Query Handler",
        "message": "Responding to irrelevant query...",
        "timestamp": time.time()
    })
    
    try:
        meta_json = json.loads(state["metadata"])
        available_topics = list(meta_json.keys())[:5]
        topics_str = ", ".join(available_topics)
    except:
        topics_str = "sales, fulfillment, contacts, opportunities"
    
    state["summary"] = f"""I appreciate your question, but I'm specifically designed to help you analyze data from our business database.

I can assist you with queries about: **{topics_str}**, and related business metrics like sales trends, customer information, product performance, and revenue analysis.

Could you ask me something about your business data? For example:
- "What are our total sales this month?"
- "Show me top performing products"
- "How many customers do we have?"

How can I help you explore your data?"""
    
    state["thought_process"] = f"**User Query:** {state['user_query']}\n\n**Query Type:** Irrelevant to database\n\n**Action:** Politely redirected to available data topics"
    
    state["logs"].append({
        "stage": "Irrelevant Query Handler",
        "message": "Response generated",
        "timestamp": time.time()
    })
    
    return state

class RAGSystem:
    def __init__(self, similarity_threshold=0.3):
        self.faiss_index = None
        self.documents = []
        self.doc_map = []
        self.similarity_threshold = similarity_threshold
        self.embeddings = None
        self.model = None
        
    def initialize_model(self):
        """Lazy load sentence transformer"""
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def build_vectors(self, metadata_str: str):
        """Build vectors for tables and columns with caching"""
        try:
            self.initialize_model()
            import faiss
            
            meta_json = json.loads(metadata_str)
            docs = []
            doc_map = []
            
            for table_name, table_info in meta_json.items():
                if isinstance(table_info, dict) and "columns" in table_info:
                    table_desc = f"Table {table_name} contains {table_info.get('description', table_name)}"
                    docs.append(table_desc)
                    doc_map.append(("table", table_name))
                    
                    for col in table_info.get("columns", []):
                        if isinstance(col, dict):
                            col_name = col.get("name", "")
                            col_desc = col.get("description", "")
                            col_type = col.get("type", "")
                            full_desc = f"Column {col_name} of type {col_type} in {table_name}: {col_desc}"
                            docs.append(full_desc)
                            doc_map.append(("column", table_name, col_name))
            
            if not docs:
                return False
            
            self.documents = docs
            self.doc_map = doc_map
            
            embeddings = self.model.encode(docs, convert_to_numpy=True)
            self.embeddings = embeddings
            
            dimension = embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatL2(dimension)
            self.faiss_index.add(embeddings.astype('float32'))
            
            self.save_cached_vectors()
            logging.info(f"RAG vectors built: {len(docs)} documents indexed")
            return True
        except Exception as e:
            logging.error(f"RAG vectorization error: {str(e)}")
            return False
    
    def save_cached_vectors(self):
        """Save vectors to disk"""
        try:
            cache_data = {
                'documents': self.documents,
                'doc_map': self.doc_map,
                'embeddings': self.embeddings
            }
            with open(VECTOR_CACHE_PATH, 'wb') as f:
                pickle.dump(cache_data, f)
            
            import faiss
            faiss.write_index(self.faiss_index, FAISS_INDEX_PATH)
            logging.info("Cached vectors saved")
        except Exception as e:
            logging.error(f"Cache save error: {str(e)}")
    
    def load_cached_vectors(self):
        import faiss
        with open(VECTOR_CACHE_PATH, 'rb') as f:
            cache_data = pickle.load(f)
        
        self.documents = cache_data['documents']
        self.doc_map = cache_data['doc_map']
        self.embeddings = cache_data['embeddings']
        self.faiss_index = faiss.read_index(FAISS_INDEX_PATH)
    
    def get_relevant_context(self, user_query: str, metadata_str: str) -> str:
        if not self.documents or self.faiss_index is None:
            logging.warning("RAG not initialized, returning full metadata")
            return metadata_str
        
        try:
            self.initialize_model()
            from sklearn.metrics.pairwise import cosine_similarity
            
            query_embedding = self.model.encode([user_query], convert_to_numpy=True)
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            
            threshold = 0.20
            relevant_indices = np.where(similarities >= threshold)[0]
            
            if len(relevant_indices) == 0:
                logging.warning(f"No items met similarity threshold {threshold}, using top 5")
                top_k = min(5, len(similarities))
                relevant_indices = np.argsort(similarities)[-top_k:][::-1]
                logging.info(f"Fallback: Top similarities: {similarities[relevant_indices]}")
            else:
                relevant_indices = relevant_indices[np.argsort(similarities[relevant_indices])[::-1]]
                logging.info(f"Found {len(relevant_indices)} items above threshold {threshold}")
                logging.info(f"Similarity scores: {similarities[relevant_indices][:5]}")
            
            top_indices = relevant_indices
            
            relevant_tables = set()
            for idx in top_indices:
                doc_info = self.doc_map[idx]
                if doc_info[0] == "table":
                    relevant_tables.add(doc_info[1])
                elif doc_info[0] == "column":
                    relevant_tables.add(doc_info[1])
            
            meta_json = json.loads(metadata_str)
            related_tables = self._find_related_tables(relevant_tables, meta_json)
            
            all_tables = relevant_tables.union(related_tables)
            
            logging.info(f"Direct tables: {relevant_tables}")
            logging.info(f"Related tables: {related_tables}")
            logging.info(f"Total tables included: {all_tables}")
            
            context_parts = []
            
            for table_name in all_tables:
                if table_name in meta_json:
                    table_info = meta_json[table_name]
                    context_parts.append(f"\nTable: {table_name}")
                    context_parts.append(f"Description: {table_info.get('description', 'N/A')}")
                    context_parts.append("Columns:")
                    
                    for col in table_info.get("columns", []):
                        if isinstance(col, dict):
                            col_name = col.get("name", "")
                            col_type = col.get("type", "")
                            col_desc = col.get("description", "")
                            context_parts.append(f"  - {col_name} ({col_type}): {col_desc}")
            
            final_context = "\n".join(context_parts)
            
            if len(final_context) < 100:
                logging.warning("Generated context too small, returning full metadata")
                return metadata_str
                
            return final_context
            
        except Exception as e:
            logging.error(f"RAG context retrieval error: {str(e)}")
            return metadata_str
        
    def _find_related_tables(self, base_tables: set, meta_json: dict) -> set:
        related = set()
        for base_table in base_tables:
            if base_table not in meta_json:
                continue
            table_info = meta_json[base_table]
            description = table_info.get('description', '')
            fk_pattern = r'(\w+)\.(\w+)\s*=\s*(\w+)\.(\w+)'
            matches = re.findall(fk_pattern, description)
            for match in matches:
                table1, col1, table2, col2 = match
                if table1 != base_table:
                    related.add(table1)
                if table2 != base_table:
                    related.add(table2)
            for col in table_info.get('columns', []):
                if isinstance(col, dict):
                    col_desc = col.get('description', '').lower()
                    if 'foreign key' in col_desc or 'references' in col_desc:
                        for other_table in meta_json.keys():
                            if other_table.lower() in col_desc and other_table != base_table:
                                related.add(other_table)
        return related

class ConversationRAG:
    def __init__(self, similarity_threshold=0.15):
        self.faiss_index = None
        self.conversations = []
        self.embeddings = None
        self.model = None
        self.similarity_threshold = similarity_threshold
        
    def initialize_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def add_conversation(self, user_query: str, assistant_response: str, sql_query: str = None):
        try:
            self.initialize_model()
            import faiss
            conv_text = f"User asked: {user_query}"
            if sql_query:
                conv_text += f" | SQL used: {sql_query}"
            conversation_entry = {
                "user_query": user_query,
                "assistant_response": assistant_response,
                "sql_query": sql_query,
                "text": conv_text,
                "timestamp": datetime.now().isoformat()
            }
            self.conversations.append(conversation_entry)
            new_embedding = self.model.encode([conv_text], convert_to_numpy=True)
            if self.faiss_index is None:
                dimension = new_embedding.shape[1]
                self.faiss_index = faiss.IndexFlatL2(dimension)
                self.embeddings = new_embedding
            else:
                self.embeddings = np.vstack([self.embeddings, new_embedding])
            self.faiss_index.add(new_embedding.astype('float32'))
            self.save_cached_conversations()
            logging.info(f"Added conversation to RAG. Total conversations: {len(self.conversations)}")
        except Exception as e:
            logging.error(f"Error adding conversation to RAG: {str(e)}")
    
    def get_relevant_conversations(self, user_query: str, top_k: int = 3) -> str:
        if not self.conversations or self.faiss_index is None:
            logging.info("No conversation history available")
            return ""
        try:
            self.initialize_model()
            from sklearn.metrics.pairwise import cosine_similarity
            query_embedding = self.model.encode([user_query], convert_to_numpy=True)
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
            threshold = self.similarity_threshold
            relevant_indices = np.where(similarities >= threshold)[0]
            if len(relevant_indices) == 0:
                logging.info(f"No conversations met similarity threshold {threshold}")
                return ""
            relevant_indices = relevant_indices[np.argsort(similarities[relevant_indices])[::-1]]
            relevant_indices = relevant_indices[:top_k]
            logging.info(f"Found {len(relevant_indices)} relevant past conversations")
            logging.info(f"Similarity scores: {similarities[relevant_indices]}")
            context_parts = []
            for idx in relevant_indices:
                conv = self.conversations[idx]
                context_parts.append(f"Past Query: {conv['user_query']}")
                if conv['sql_query']:
                    context_parts.append(f"SQL Used: {conv['sql_query']}")
                context_parts.append(f"Response: {conv['assistant_response'][:200]}...")
                context_parts.append("---")
            return "\n".join(context_parts)
        except Exception as e:
            logging.error(f"Error retrieving conversation context: {str(e)}")
            return ""
    
    def save_cached_conversations(self):
        try:
            cache_data = {
                'conversations': self.conversations,
                'embeddings': self.embeddings
            }
            with open(CONVERSATION_CACHE_PATH, 'wb') as f:
                pickle.dump(cache_data, f)
            import faiss
            if self.faiss_index:
                faiss.write_index(self.faiss_index, CONVERSATION_INDEX_PATH)
            logging.info("Conversation cache saved")
        except Exception as e:
            logging.error(f"Error saving conversation cache: {str(e)}")
    
    def load_cached_conversations(self):
        try:
            import faiss
            if os.path.exists(CONVERSATION_CACHE_PATH) and os.path.exists(CONVERSATION_INDEX_PATH):
                with open(CONVERSATION_CACHE_PATH, 'rb') as f:
                    cache_data = pickle.load(f)
                self.conversations = cache_data['conversations']
                self.embeddings = cache_data['embeddings']
                self.faiss_index = faiss.read_index(CONVERSATION_INDEX_PATH)
                logging.info(f"Loaded {len(self.conversations)} conversations from cache")
                return True
            return False
        except Exception as e:
            logging.error(f"Error loading conversation cache: {str(e)}")
            return False

def initialize_rag():
    global rag_system
    if rag_system is not None:
        return
    try:
        rag_system = RAGSystem()
        _, vector_cache_path, faiss_index_path, _, _ = get_cache_paths()
        if os.path.exists(vector_cache_path) and os.path.exists(faiss_index_path):
            logging.info("Loading cached RAG vectors...")
            rag_system.load_cached_vectors()
            logging.info("RAG system loaded from cache")
        else:
            logging.info("RAG vectors will be built on first chat request")
            # Don't build vectors here - will be done on first request when we have request context
    except Exception as e:
        logging.error(f"RAG initialization error: {str(e)}")
        rag_system = None

def initialize_conversation_rag():
    global conversation_rag
    if conversation_rag is not None:
        return
    try:
        conversation_rag = ConversationRAG()
        if not conversation_rag.load_cached_conversations():
            logging.info("No conversation cache found, starting fresh")
        logging.info("Conversation RAG system initialized")
    except Exception as e:
        logging.error(f"Conversation RAG initialization error: {str(e)}")
        conversation_rag = ConversationRAG()

def classify_query(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "Query Classification",
        "message": "Analyzing query type...",
        "timestamp": time.time()
    })
    session_history = state.get("conversation_history", [])
    has_history = bool(session_history and len(session_history) > 0)
    query_word_count = len(state['user_query'].split())
    is_short_query = query_word_count <= 5
    last_was_data_query = False
    last_sql = None
    if has_history:
        last_conv = session_history[-1]
        last_sql = last_conv.get('sql_query')
        last_was_data_query = bool(last_sql)
    query_lower = state['user_query'].lower().strip()
    pure_greetings = ['hi', 'hello', 'hey', 'thanks', 'thank you', 'bye', 'goodbye', 'ok', 'okay']
    if query_lower in pure_greetings:
        state["is_data_query"] = False
        state["is_irrelevant"] = False
        logging.info(f"Classified as GENERAL: Pure greeting")
        return state
    follow_up_keywords = [
        'add', 'also', 'include', 'show', 'what about', 'how about',
        'and', 'plus', 'with', 'along with', 'as well',
        'for', 'by', 'in', 'from', 'their', 'its', 'that'
    ]
    if has_history and last_was_data_query:
        starts_with_followup = any(query_lower.startswith(kw) for kw in follow_up_keywords)
        contains_followup = any(kw in query_lower for kw in ['add', 'also', 'include', 'what about', 'how about'])
        if starts_with_followup or (is_short_query and contains_followup):
            state["is_data_query"] = True
            state["is_irrelevant"] = False
            logging.info(f"Classified as DATA: Follow-up keyword detected")
            return state
    pronoun_references = ['they', 'their', 'them', 'it', 'its', 'these', 'those', 'this', 'that']
    if has_history and last_was_data_query:
        if any(pronoun in query_lower.split() for pronoun in pronoun_references):
            state["is_data_query"] = True
            state["is_irrelevant"] = False
            logging.info(f"Classified as DATA: Pronoun reference detected")
            return state
    if has_history and last_was_data_query and query_word_count < 3:
        state["is_data_query"] = True
        state["is_irrelevant"] = False
        logging.info(f"Classified as DATA: Fragment after data query")
        return state
    data_keywords = [
        'total', 'count', 'sum', 'average', 'max', 'min', 'list', 'show',
        'sales', 'revenue', 'customers', 'products', 'orders', 'contacts',
        'accounts', 'campaigns', 'opportunities', 'table', 'database',
        'records', 'rows', 'data', 'report', 'analysis', 'trend', 'chart',
        'plot', 'graph', 'visualization'
    ]
    if any(keyword in query_lower for keyword in data_keywords):
        state["is_data_query"] = True
        state["is_irrelevant"] = False
        logging.info(f"Classified as DATA: Data keyword detected")
        return state
    irrelevant_topics = [
        'weather', 'sports', 'politics', 'news', 'movie', 'music',
        'recipe', 'health', 'travel', 'joke', 'story'
    ]
    if any(topic in query_lower for topic in irrelevant_topics):
        state["is_data_query"] = False
        state["is_irrelevant"] = True
        logging.info(f"Classified as IRRELEVANT: Off-topic keyword")
        return state
    history_context = ""
    if has_history:
        recent_convs = session_history[-2:]
        history_context = "\n📊 RECENT HISTORY:\n"
        for conv in recent_convs:
            history_context += f"User: {conv.get('user', '')}\n"
            if conv.get('sql_query'):
                history_context += f"SQL: {conv.get('sql_query', '')}\n"
    prompt = f"""Classify query type.
{history_context}
CURRENT: "{state['user_query']}"

RULES:
1. DATA = Queries about records, stats, trends, lists, or follow-ups referencing previous results
2. GENERAL = Pure greetings/thanks or bot capability questions
3. IRRELEVANT = Off-topic (weather, sports, etc.)

⚠️If query references previous results (add, also, their, for X, by Y) \u2192 DATA
⚠️Default to DATA if uncertain and history exists

ONE WORD: DATA, GENERAL, or IRRELEVANT"""
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=10
        )
        classification = response.choices[0].message.content.strip().upper()
        if "DATA" in classification:
            state["is_data_query"] = True
            state["is_irrelevant"] = False
        elif "IRRELEVANT" in classification:
            state["is_data_query"] = False
            state["is_irrelevant"] = True
        else:
            state["is_data_query"] = False
            state["is_irrelevant"] = False
        logging.info(f"LLM Classification: {classification}")
    except Exception as e:
        state["is_data_query"] = has_history and last_was_data_query
        state["is_irrelevant"] = False
        logging.error(f"Classification error: {e}, defaulting to DATA={state['is_data_query']}")
    return state

def handle_general_query(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "General Response",
        "message": "Generating conversational response...",
        "timestamp": time.time()
    })
    conversation_section = ""
    if state.get("relevant_conversation_context"):
        conversation_section = f"""

CONVERSATION HISTORY (for context):
{state['relevant_conversation_context']}
"""
    prompt = f"""You are a friendly and helpful SQL database assistant chatbot. Respond naturally to this user message.

User Message: "{state['user_query']}"
{conversation_section}

RESPONSE GUIDELINES:
1. Be warm, professional, and conversational
2. For greetings: Greet back warmly and offer help with database queries
3. For thanks: Acknowledge gratefully and offer further assistance
4. For general questions about you: Explain you're a SQL database assistant that can help analyze data, generate queries, and create visualizations
5. For unclear requests: Politely ask for clarification about what data they'd like to explore
6. Keep responses concise (2-4 sentences)
7. Use a friendly, human-like tone
8. If there's conversation history, acknowledge it naturally

Response:"""
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=200
        )
        state["summary"] = response.choices[0].message.content.strip()
        state["logs"].append({
            "stage": "General Response",
            "message": "Response generated successfully",
            "timestamp": time.time()
        })
        state["thought_process"] = f"**User Query:** {state['user_query']}\n\n**Query Type:** General Conversation\n\n**Response Type:** Conversational reply without database access"
    except Exception as e:
        state["summary"] = "Hello! I'm here to help you analyze data from the database. What would you like to know?"
        state["logs"].append({
            "stage": "General Response Error",
            "message": f"Using fallback response: {str(e)}",
            "timestamp": time.time()
        })
        logging.error(f"General response generation error: {e}")
    return state

def validate_metadata(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "Validation",
        "message": "Validating metadata...",
        "timestamp": time.time()
    })
    try:
        metadata_json = json.loads(state["metadata"])
        if metadata_json and isinstance(metadata_json, dict):
            state["logs"].append({
                "stage": "Validation",
                "message": "Metadata validated successfully",
                "timestamp": time.time()
            })
            return state
        else:
            raise ValueError("Invalid metadata structure")
    except Exception as e:
        state["logs"].append({
            "stage": "Validation Error",
            "message": f"Metadata validation failed: {str(e)}",
            "timestamp": time.time()
        })
        state["summary"] = "Failed to validate database metadata. Please check the configuration."
        return state

def retrieve_context(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "Context Retrieval",
        "message": "Retrieving relevant schema information...",
        "timestamp": time.time()
    })
    try:
        if rag_system and rag_system.faiss_index is not None:
            relevant_context = rag_system.get_relevant_context(state["user_query"], state["metadata"])
            if len(relevant_context) < 100:
                logging.warning("RAG context too short, using full metadata")
                state["relevant_context"] = state["metadata"]
            else:
                state["relevant_context"] = relevant_context
            state["logs"].append({
                "stage": "Context Retrieval",
                "message": "Relevant schema retrieved via RAG",
                "timestamp": time.time()
            })
        else:
            state["relevant_context"] = state["metadata"]
            state["logs"].append({
                "stage": "Context Retrieval",
                "message": "Using full metadata (RAG not available)",
                "timestamp": time.time()
            })
    except Exception as e:
        logging.error(f"Context retrieval error: {str(e)}")
        state["relevant_context"] = state["metadata"]
    state["logs"].append({
        "stage": "Conversation Context",
        "message": "Retrieving conversation context...",
        "timestamp": time.time()
    })
    try:
        conv_context = ""
        session_history = state.get("conversation_history", [])
        if session_history:
            recent_exchanges = session_history[-3:]
            conv_context = "\n" + "="*70 + "\n"
            conv_context += "📜  IMMEDIATE CONVERSATION HISTORY (Sequential)\n"
            conv_context += "="*70 + "\n"
            for idx, conv in enumerate(recent_exchanges, 1):
                conv_context += f"\nExchange {idx} (Recent):\n"
                conv_context += f"  User Query: {conv.get('user', '')}\n"
                conv_context += f"  Assistant Response: {conv.get('assistant', '')[:150]}...\n"
                if conv.get('sql_query'):
                    conv_context += f"  SQL Used: {conv.get('sql_query', '')}\n"
                if conv.get('sql_query'):
                    sql_lower = conv['sql_query'].lower()
                    tables_match = re.findall(r'from\s+(\w+)', sql_lower)
                    if tables_match:
                        conv_context += f"  Tables Queried: {', '.join(tables_match)}\n"
                    select_match = re.search(r'select\s+(.*?)\s+from', sql_lower, re.DOTALL)
                    if select_match:
                        columns = [col.strip().split()[-1] for col in select_match.group(1).split(',')[:5]]
                        conv_context += f"  Columns Selected: {', '.join(columns)}\n"
            conv_context += "\n" + "="*70 + "\n"
            state["logs"].append({
                "stage": "Conversation Context",
                "message": f"Sequential context built from last {len(recent_exchanges)} exchanges",
                "timestamp": time.time()
            })
        query_word_count = len(state['user_query'].split())
        if query_word_count > 10 and conversation_rag:
            rag_context = conversation_rag.get_relevant_conversations(state["user_query"], top_k=1)
            if rag_context:
                conv_context += "📚  SIMILAR PAST QUERY (For Reference):\n"
                conv_context += rag_context
                conv_context += "\n" + "="*70 + "\n"
                state["logs"].append({
                    "stage": "Conversation Context",
                    "message": "Added 1 similar past conversation via RAG",
                    "timestamp": time.time()
                })
        state["relevant_conversation_context"] = conv_context
    except Exception as e:
        logging.error(f"Conversation context retrieval error: {str(e)}")
        state["relevant_conversation_context"] = ""
    return state

def check_plot_requirement(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "Plot Check",
        "message": "Checking if visualization is needed...",
        "timestamp": time.time()
    })
    plot_keywords = [
        'plot', 'chart', 'graph', 'visualize', 'visualization', 'histogram',
        'bar chart', 'pie chart', 'pie', 'line chart', 'scatter',
        'distribution', 'trend', 'show me', 'display', 'draw','trend chart'
    ]
    query_lower = state["user_query"].lower()
    requires_plot = any(keyword in query_lower for keyword in plot_keywords)
    state["requires_plot"] = requires_plot
    state["logs"].append({
        "stage": "Plot Check",
        "message": f"Visualization {'required' if requires_plot else 'not required'}",
        "timestamp": time.time()
    })
    logging.info(f"Plot requirement check: {requires_plot} for query: {state['user_query']}")
    return state

def generate_sql(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "SQL Generation",
        "message": "Generating SQL query...",
        "timestamp": time.time()
    })
    date_info = get_current_date_info()
    session_history = state.get("conversation_history", [])
    last_query_summary = ""
    if session_history:
        last_conv = session_history[-1]
        last_user_query = last_conv.get('user', '')
        last_sql = last_conv.get('sql_query', '')
        if last_sql:
            last_query_summary = f"""
🔗 IMMEDIATE PREVIOUS QUERY:
User asked: "{last_user_query}"
SQL executed:
```sql
{last_sql}
```⚠️CRITICAL: If current query is a FOLLOW-UP:
- Extract the same tables/joins from above SQL
- MODIFY only the requested parts (add columns, change filters, etc.)
- PRESERVE the original query structure and intent
"""
    product_context = ""
    extracted_products = extract_product_names_from_query(state['user_query'])
    if extracted_products:
        available_products = get_available_products()
        if available_products:
            validated_products = []
            for prod in extracted_products:
                matched_product, score = find_closest_product_name(prod, available_products)
                if score > 0.6:
                    validated_products.append({
                        'user_input': prod,
                        'matched_product': matched_product,
                        'score': score
                    })
            if validated_products:
                product_context = "\n\n🏷️ PRODUCT NAME VALIDATION:"
                for vp in validated_products:
                    if vp['score'] < 1.0:
                        product_context += f"\nUser mentioned '{vp['user_input']}' \u2192 Use exact: '{vp['matched_product']}'"
    business_context = db_utils.read_business_context(db_name=state['db_name'])
    bc_section = f"Business Context:\n{business_context}\n\n" if business_context else ""

    prompt = f"""{bc_section}You are an expert SQL architect with conversation memory.

Current Date: {date_info['current_date']}

{last_query_summary}

🎯 CURRENT USER QUERY: "{state['user_query']}"

{product_context}

AVAILABLE DATABASE SCHEMA:
{state['relevant_context']}

📋 SQL GENERATION STRATEGY:

1. **FOLLOW-UP DETECTION:**
   - If query references previous results ("add", "also show", "include", "what about")
   - Take the LAST SQL query above and MODIFY it
   - Don't create a new query from scratch

2. **MODIFICATION PATTERNS:**
   - "Add column X" -> Add X to SELECT clause
   - "For product Y" -> Change WHERE Product_Name = 'Y'
   - "Group by Z" -> Change/add GROUP BY Z
   - "In 2024" -> Modify date filter
   
3. **NEW QUERY INDICATORS:**
   - Completely different topic
   - New table mentioned
   - No reference to previous results
   - if user ask all the table names then use SHOW TABLES to avoid any missout of tables name


4. **BEST PRACTICES:**
   - Use exact column names from schema
   - Include necessary JOINs
   - Add appropriate WHERE clauses
   - Use LIMIT for large results
5. **CONSTRAINTS:**
    - SQLite syntax only
    - DO NOT RUN `SELECT name FROM sqlite_master WHERE type='table';`

Return ONLY the SQL query.

SQL Query:"""
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=500
        )
        sql_query = response.choices[0].message.content.strip()
        sql_query = extract_sql_code(sql_query)
        state["sql_query"] = sql_query
        state["logs"].append({
            "stage": "SQL Generation",
            "message": "✓ SQL generated",
            "timestamp": time.time()
        })
        logging.info(f"Generated SQL: {sql_query}")
    except Exception as e:
        state["sql_error"] = f"SQL generation failed: {str(e)}"
        state["logs"].append({
            "stage": "SQL Generation Error",
            "message": state["sql_error"],
            "timestamp": time.time()
        })
        logging.error(f"SQL generation error: {e}")
    return state

def execute_sql(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "SQL Execution",
        "message": "Executing SQL query...",
        "timestamp": time.time()
    })
    if not state.get("sql_query"):
        state["sql_error"] = "No SQL query to execute"
        return state
    sql_query = state["sql_query"]
    dangerous_patterns = [
        r'\bDELETE\b', r'\bDROP\b', r'\bALTER\b', 
        r'\bTRUNCATE\b', r'\bPRAGMA\b', r'\bCREATE\b', 
        r'\bINSERT\b', r'\bUPDATE\b'
    ]
    sql_upper = sql_query.upper()
    for pattern in dangerous_patterns:
        if re.search(pattern, sql_upper):
            state["sql_error"] = f"Query contains forbidden operation: {pattern}"
            state["logs"].append({
                "stage": "Security Error",
                "message": state["sql_error"],
                "timestamp": time.time()
            })
            logging.error(f"Blocked dangerous query: {sql_query}")
            return state
    try:
        df, error = db.execute_query(sql_query, db_name=state.get("db_name"))  # MULTI-USER FIX: Pass db_name from state
        if error:
            raise Exception(error)
        
        results = df.to_dict(orient='records')
        state["sql_output"] = results[:100]  # Limit output for display
        state["sql_error"] = None
        state["logs"].append({
            "stage": "SQL Execution",
            "message": f"Query executed successfully ({len(results)} rows)",
            "timestamp": time.time()
        })
        logging.info(f"SQL executed: {len(results)} rows")

    except Exception as e:
        error_msg = str(e)
        state["sql_error"] = error_msg
        state["logs"].append({
            "stage": "SQL Execution Error",
            "message": error_msg,
            "timestamp": time.time()
        })
        logging.error(f"SQL execution error: {error_msg}")
    return state

def check_operation_validity(state: GraphState) -> GraphState:
    if state.get("sql_error") and state.get("retry_count", 0) < 2:
        state["logs"].append({
            "stage": "Retry",
            "message": "Attempting to correct SQL query...",
            "timestamp": time.time()
        })
        date_info = get_current_date_info()
        prompt = f"""Fix this SQL query.

Current Date: {date_info['current_date']}

User Question: {state['user_query']}
Faulty SQL: {state['sql_query']}
Error: {state['sql_error']}

Metadata:
{state['relevant_context']}

REQUIREMENTS:
1. Return ONLY corrected SQL
2. Valid SQLite syntax
3. Solve the error
4. Use SQL date functions for time-based queries

Corrected SQL:"""
        try:
            response = client.chat.completions.create(
                model=DEPLOYMENT_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )
            corrected = response.choices[0].message.content.strip()
            corrected = extract_sql_code(corrected)
            state["sql_query"] = corrected
            state["retry_count"] = state.get("retry_count", 0) + 1
            state["logs"].append({
                "stage": "Retry",
                "message": "Corrected SQL generated, re-executing...",
                "timestamp": time.time()
            })
            return execute_sql(state)
        except Exception as e:
            state["logs"].append({
                "stage": "Retry Error",
                "message": f"Correction failed: {str(e)}",
                "timestamp": time.time()
            })
            logging.error(f"SQL correction error: {e}")
    return state

def generate_plot(state: GraphState) -> GraphState:
    global plot_buffer
    if not state.get("requires_plot"):
        logging.info("Plot not required, skipping plot generation")
        return state
    if not state.get("sql_query"):
        logging.warning("No SQL query available for plotting")
        return state
    state["logs"].append({
        "stage": "Plot Generation",
        "message": "Generating visualization code...",
        "timestamp": time.time()
    })
    actual_columns = list(state["sql_output"][0].keys()) if state.get("sql_output") and state["sql_output"] else []
    row_count = len(state["sql_output"]) if state["sql_output"] else 0
    logging.info(f"Available columns: {actual_columns}")
    logging.info(f"Row count from sample: {row_count}")
    prompt = f"""Generate Python code for visualization that executes the SQL query to get complete data.

User Question: {state['user_query']}

SQL Query to Execute:
{state['sql_query']}

Expected Columns: {actual_columns}
Approximate Row Count: {row_count}

CRITICAL REQUIREMENTS:
1. Return ONLY executable Python code - NO functions, NO def statements
2. First, execute the SQL query using sqlite3 to get ALL data:
   ```python
   import sqlite3
   import pandas as pd
   import matplotlib.pyplot as plt
   
   conn = sqlite3.connect("{db_utils.SQLITE_DB_FILE}")
   df = pd.read_sql_query('''YOUR_SQL_QUERY''', conn)
   conn.close()
   ```
3. USE THE EXACT COLUMN NAMES from Expected Columns above
4. Create figure with plt.figure(figsize=(10, 8))
5. CHART TYPE SPECIFIC INSTRUCTIONS:
   
   For PIE CHARTS:
   - Use plt.pie() with autopct='%1.1f%%', startangle=90
   - Use plt.axis('equal') to ensure circular shape
   - Add plt.legend() with loc='best' if appropriate
   
   For HISTOGRAMS:
   - Use plt.hist() or df['column'].hist() with bins parameter
   - Add plt.xlabel() and plt.ylabel() for axis labels
   - Use plt.grid(alpha=0.3) for better readability
   
   For LINE GRAPHS:
   - Use plt.plot() or df.plot() with marker='o' for data points
   - Add plt.xlabel() and plt.ylabel() for axis labels
   - Use plt.grid(alpha=0.3) for better readability
   - Add plt.legend() if multiple lines
   
   For BAR CHARTS:
   - Use plt.bar() or df.plot.bar()
   - Add plt.xlabel() and plt.ylabel() for axis labels
   - Rotate x-axis labels if needed: plt.xticks(rotation=45, ha='right')
   
6. Include descriptive title with plt.title()
7. Call plt.show() at the end
8. DO NOT use plt.savefig()
9. Handle potential data issues (empty results, missing columns)

Code:"""
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=800
        )
        code = response.choices[0].message.content.strip()
        code = extract_python_code(code)
        state["plot_code"] = code
        state["logs"].append({
            "stage": "Plot Generation",
            "message": "Visualization code generated",
            "timestamp": time.time()
        })
        logging.info(f"Generated plot code:\n{code}")
        state["logs"].append({
            "stage": "Plot Execution",
            "message": "Creating visualization...",
            "timestamp": time.time()
        })
        try:
            plt.close('all')
            namespace = {
                'pd': pd,
                'plt': plt,
                'sns': sns,
                'np': np,
                'sqlite3': sqlite3
            }
            logging.info("="*80)
            logging.info("EXECUTING PLOT CODE")
            logging.info("="*80)
            logging.info(f"Code:\n{code}")
            logging.info("="*80)
            try:
                exec(code, namespace)
            except Exception as exec_error:
                logging.error(f"Exec failed: {exec_error}")
                logging.error(f"Available variables: {list(namespace.keys())}")
                logging.error(f"Code that failed:\n{code}")
                raise
            logging.info("Code executed successfully!")
            logging.info(f"Variables created: {[k for k in namespace.keys() if k not in ['pd', 'plt', 'sns', 'np', 'sqlite3']]}")
            if 'df' in namespace:
                logging.info(f"✓ DataFrame created with shape: {namespace['df'].shape}")
                logging.info(f"✓ DataFrame columns: {list(namespace['df'].columns)}")
            else:
                logging.error("✗ DataFrame was NOT created!")
            fig = plt.gcf()
            if not fig.get_axes():
                raise Exception("No plot was created - figure has no axes")
            logging.info(f"Figure created with {len(fig.get_axes())} axes")
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
            buf.seek(0)
            img_bytes = buf.getvalue()
            logging.info(f"Image saved to buffer, size: {len(img_bytes)} bytes")
            img_base64 = base64.b64encode(img_bytes).decode('utf-8')
            plot_buffer.append(img_base64)
            logging.info(f"Base64 encoded, length: {len(img_base64)} characters")
            logging.info(f"Plot added to global buffer. Buffer size: {len(plot_buffer)}")
            plt.close(fig)
            state["plot_image"] = img_base64
            state["plot_error"] = None
            state["logs"].append({
                "stage": "Plot Execution",
                "message": f"✅  Visualization created successfully ({len(img_bytes)} bytes)",
                "timestamp": time.time()
            })
            logging.info(f"Plot generated successfully - base64 length: {len(img_base64)}")
        except Exception as e:
            error_msg = f"Plot execution error: {str(e)}"
            state["plot_error"] = error_msg
            state["logs"].append({
                "stage": "Plot Execution Error",
                "message": f"❌ {error_msg}",
                "timestamp": time.time()
            })
            logging.error(f"{error_msg}\n{traceback.format_exc()}")
            logging.error(f"Failed code:\n{code}")
            plt.close('all')
    except Exception as e:
        state["plot_error"] = f"Plot code generation failed: {str(e)}"
        state["logs"].append({
            "stage": "Plot Generation Error",
            "message": f"❌ {state['plot_error']}",
            "timestamp": time.time()
        })
        logging.error(f"Plot code generation error: {e}")
    return state

def generate_summary_node(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "Summary Generation",
        "message": "Generating response...",
        "timestamp": time.time()
    })
    if state.get("sql_error"):
        state["summary"] = f"I encountered an error while processing your query: {state['sql_error']}"
        return state
    output_text = json.dumps(state["sql_output"], indent=2) if state["sql_output"] else "No results"
    row_count = len(state["sql_output"]) if state["sql_output"] else 0
    additional_context = ""
    if row_count == 0:
        extracted_products = extract_product_names_from_query(state['user_query'])
        if extracted_products:
            available_products = get_available_products()
            if available_products:
                additional_context = f"\n\nAvailable products in the database:\n{', '.join(available_products)}"
    conversation_section = ""
    if state.get("relevant_conversation_context"):
        conversation_section = f"""

CONVERSATION CONTEXT:
{state['relevant_conversation_context']}
"""
    prompt = f"""Generate a clear, helpful response explaining the results.

Question: {state['user_query']}
{conversation_section}
Results ({row_count} rows):
{output_text}
{additional_context}

FORMATTING:
1. Use **bold** for important values
2. Present data clearly with bullet points for multiple items
3. Include actual data values
4. If NO RESULTS: Suggest checking:
   - Product name spelling (show available products if provided)
   - Date range
   - Alternative queries
5. Be helpful and constructive
6. Do NOT explain the technical query process

Response:"""
    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=3000
        )
        state["summary"] = response.choices[0].message.content.strip()
        state["logs"].append({
            "stage": "Summary Generation",
            "message": "Response generated successfully",
            "timestamp": time.time()
        })
    except Exception as e:
        state["summary"] = "Summary generation failed."
        state["logs"].append({
            "stage": "Summary Generation Error",
            "message": f"Failed: {str(e)}",
            "timestamp": time.time()
        })
        logging.error(f"Summary generation error: {e}")
    return state

def generate_thought_process_node(state: GraphState) -> GraphState:
    state["logs"].append({
        "stage": "Thought Process",
        "message": "Generating thought process...",
        "timestamp": time.time()
    })
    thought_parts = []
    thought_parts.append(f"**User Query:** {state['user_query']}")
    if state.get("relevant_conversation_context"):
        thought_parts.append(f"\n**Relevant Past Conversations Found:** Yes")
    if state.get("sql_query"):
        thought_parts.append(f"\n**SQL Query Generated:**\n```sql\n{state['sql_query']}\n```")
    if state.get("relevant_context"):
        thought_parts.append(f"\n**Schema Information Used:**\n{state['relevant_context'][:600]}...")
    if state.get("sql_output"):
        thought_parts.append(f"\n**Data Retrieved:** {len(state['sql_output'])} rows")
    if state.get("plot_code"):
        thought_parts.append(f"\n**Visualization Code:**\n```python\n{state['plot_code']}\n```")
    if state.get("sql_error"):
        thought_parts.append(f"\n**Errors Encountered:** {state['sql_error']}")
    state["thought_process"] = "\n".join(thought_parts)
    return state

def build_workflow() -> StateGraph:
    """Build the LangGraph workflow"""
    workflow = StateGraph(GraphState)
    workflow.add_node("classify", classify_query)
    workflow.add_node("handle_general", handle_general_query)
    workflow.add_node("handle_irrelevant", handle_irrelevant_query)
    workflow.add_node("validate", validate_metadata)
    workflow.add_node("retrieve", retrieve_context)
    workflow.add_node("check_plot", check_plot_requirement)
    workflow.add_node("generate_sql", generate_sql)
    workflow.add_node("execute_sql", execute_sql)
    workflow.add_node("check_validity", check_operation_validity)
    workflow.add_node("generate_plot", generate_plot)
    workflow.add_node("generate_summary", generate_summary_node)
    workflow.add_node("thought_process", generate_thought_process_node)
    workflow.set_entry_point("classify")
    def route_after_classification(state: GraphState) -> str:
        if state.get("is_irrelevant", False):
            return "handle_irrelevant"
        elif state.get("is_data_query", True):
            return "validate"
        else:
            return "handle_general"
    workflow.add_conditional_edges(
        "classify",
        route_after_classification,
        {
            "validate": "validate",
            "handle_general": "handle_general",
            "handle_irrelevant": "handle_irrelevant"
        }
    )
    workflow.add_edge("handle_general", END)
    workflow.add_edge("handle_irrelevant", END)
    workflow.add_edge("validate", "retrieve")
    workflow.add_edge("retrieve", "check_plot")
    workflow.add_edge("check_plot", "generate_sql")
    workflow.add_edge("generate_sql", "execute_sql")
    def should_retry(state: GraphState) -> str:
        if state.get("sql_error") and state.get("retry_count", 0) < 2:
            return "check_validity"
        return "generate_plot"
    workflow.add_conditional_edges(
        "execute_sql",
        should_retry,
        {
            "check_validity": "check_validity",
            "generate_plot": "generate_plot"
        }
    )
    workflow.add_edge("check_validity", "generate_plot")
    workflow.add_edge("generate_plot", "generate_summary")
    workflow.add_edge("generate_summary", "thought_process")
    workflow.add_edge("thought_process", END)
    return workflow.compile()

@app.route('/transcribe', methods=['POST'])
def transcribe():
    """Voice transcription endpoint using Azure Whisper"""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    audio_file = request.files['audio']
    response_data = {'transcript': '', 'error': None}
    try:
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_audio.webm')
        audio_file.save(temp_path)
        url = f"{AZURE_OPENAI_ENDPOINT}/openai/deployments/{WHISPER_DEPLOYMENT_NAME}/audio/transcriptions?api-version={WHISPER_API_VERSION}"
        headers = {"api-key": AZURE_WHISPER_API_KEY}
        with open(temp_path, "rb") as f:
            files = {"file": ("audio.webm", f, "audio/webm")}
            data = {"language": "en"}
            response = requests.post(url, headers=headers, files=files, data=data)
        if response.status_code == 200:
            result = response.json()
            transcript = result.get("text", "").strip()
            response_data['transcript'] = transcript
            logging.info(f'Transcription: {transcript}')
        else:
            error_msg = f"Transcription failed: {response.text}"
            response_data['error'] = error_msg
            logging.error(error_msg)
        try:
            os.remove(temp_path)
        except:
            pass
    except Exception as e:
        error_msg = f"Error during transcription: {str(e)}"
        response_data['error'] = error_msg
        logging.error(error_msg)
    return jsonify(response_data)

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_query = data.get('message', '')
    if not user_query:
        return jsonify({'error': 'No message provided'}), 400
    
    # 🛡️ CHECK: Guardrail - Warn if user asks about out-of-scope tables
    selected_tables = session.get('selected_tables', [])
    scope_warning = check_table_scope_violation(user_query, selected_tables)
    if scope_warning:
        print(f"🛡️ SCOPE VIOLATION DETECTED: {scope_warning}")
        logging.warning(f"🛡️ Scope violation: {user_query[:100]}... Selected tables: {selected_tables}")
        # Return warning to user but continue processing
        return jsonify({'warning': scope_warning, 'scope_limited': True}), 400
    
    if rag_system is None:
        initialize_rag()
    if conversation_rag is None:
        initialize_conversation_rag()
    session_id = session.get('session_id')
    if not session_id:
        session_id = str(uuid.uuid4())
        session['session_id'] = session_id
    if 'chat_history' not in session:
        session['chat_history'] = []

    chat_history = list(session.get('chat_history', []))
    # DEBUGGING: Log session state
    logging.info(f"="*80)
    logging.info(f"NEW CHAT REQUEST")
    logging.info(f"User query: {user_query}")
    logging.info(f"Session ID: {session_id}")
    logging.info(f"Chat history size: {len(chat_history)}")
    if chat_history:
        logging.info(f"Last query was: {chat_history[-1].get('user', 'N/A')}")
        logging.info(f"Last SQL was: {chat_history[-1].get('sql_query', 'N/A')}")
    logging.info(f"="*80)
    
    # CRITICAL: Capture db_name OUTSIDE the generator while request context is active
    # This prevents "Working outside of request context" errors when generator runs
    db_name = get_current_database_name()  # MULTI-USER FIX: Get database from session
    selected_tables_for_chat = session.get('selected_tables', [])
    
    # ✅ Container to store final state outside generator
    result_container = {
        'summary': None,
        'sql_query': None,
        'completed': False
    }
    def generate():
        global plot_buffer
        plot_buffer = []
        try:
            total_time = time.time()
            initial_state = GraphState(
                user_query=user_query,
                db_name=db_name,  # MULTI-USER FIX: Add database name to state
                selected_tables=selected_tables_for_chat,  # MULTI-USER FIX: Add selected tables to state
                metadata=load_metadata(db_name=db_name, selected_tables=selected_tables_for_chat),
                relevant_context="",
                is_data_query=True,
                is_irrelevant=False,
                requires_plot=False,
                sql_query=None,
                sql_output=None,
                sql_error=None,
                plot_code=None,
                plot_image=None,
                plot_error=None,
                summary="",
                thought_process="",
                logs=[],
                conversation_history=chat_history,
                relevant_conversation_context="",
                retry_count=0
            )
            workflow = build_workflow()
            sent_logs = set()
            accumulated_state = dict(initial_state)
            logging.info("STARTING WORKFLOW STREAM")
            for output in workflow.stream(initial_state):
                for node_name, node_state in output.items():
                    logging.info(f"\n{'='*60}")
                    logging.info(f"NODE: {node_name}")
                    logging.info(f"{'='*60}")
                    
                    # DEBUGGING: Log classification result
                    if node_name == "classify":
                        logging.info(f"Classification result:")
                        logging.info(f"  is_data_query: {node_state.get('is_data_query')}")
                        logging.info(f"  is_irrelevant: {node_state.get('is_irrelevant')}")
                    
                    for key, value in node_state.items():
                        if key == "logs":
                            if "logs" not in accumulated_state:
                                accumulated_state["logs"] = []
                            accumulated_state["logs"].extend(value)
                        else:
                            accumulated_state[key] = value
                    for log in node_state.get("logs", []):
                        log_key = f"{log['stage']}:{log['message']}:{log['timestamp']}"
                        if log_key not in sent_logs:
                            yield f"data: {json.dumps({'type': 'log', 'data': log})}\n\n"
                            sent_logs.add(log_key)
            final_state = accumulated_state
            # ✅ Store results in container for session update
            result_container['summary'] = final_state.get("summary", "")
            result_container['sql_query'] = final_state.get("sql_query")
            result_container['completed'] = True
                       
            logging.info("\nWORKFLOW COMPLETED")
            logging.info(f"Final classification: DATA={final_state.get('is_data_query')}, IRRELEVANT={final_state.get('is_irrelevant')}")
            if final_state.get("thought_process"):
                yield f"data: {json.dumps({'type': 'thought_process', 'data': final_state['thought_process']})}\n\n"
            if final_state.get("summary"):
                for char in final_state["summary"]:
                    yield f"data: {json.dumps({'type': 'answer_chunk', 'data': char})}\n\n"
                    time.sleep(0.01)
            if plot_buffer:
                for idx, plot_data in enumerate(plot_buffer):
                    plot_json = _json.dumps({'type': 'plot', 'data': plot_data}, separators=(',', ':'))
                    yield f"data: {plot_json}\n\n"
                    logging.info(f"✅ Sent plot {idx + 1}")
            if conversation_rag and final_state.get("summary"):
                try:
                    conversation_rag.add_conversation(
                        user_query=user_query,
                        assistant_response=final_state["summary"],
                        sql_query=final_state.get("sql_query")
                    )
                except Exception as e:
                    logging.error(f"Failed to add conversation to RAG: {str(e)}")
            
            # # === SAVE SESSION HISTORY HERE ===
            # # This is the correct place, as the request context is still active.
            try:
                new_entry = {
                    'user': user_query,
                    'assistant': final_state.get("summary", ""),
                    'sql_query': final_state.get("sql_query"),
                    'timestamp': datetime.now().isoformat()
                }
                session['chat_history'].append(new_entry)
                session['chat_history'] = session['chat_history'][-10:] # Keep last 10
                session.modified = True
                logging.info(f"\u2705 Session updated successfully within the request context.")
            except Exception as e:
                logging.error(f"\u274c Failed to update session: {str(e)}")

            total_execution_time = time.time() - total_time
            yield f"data: {json.dumps({'type': 'log', 'data': {'stage': 'Complete', 'message': f'Total time: {total_execution_time:.2f}s', 'timestamp': time.time()}})}\n\n"
            yield f"data: {json.dumps({'type': 'conversation_update', 'data': {'user': user_query, 'assistant': final_state.get('summary', ''), 'sql_query': final_state.get('sql_query')}})}\n\n"
            yield f"data: {json.dumps({'type': 'complete'})}\n\n"
        except Exception as e:
            error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
            logging.error(error_msg)
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'complete'})}\n\n"
    response = Response(generate(), mimetype='text/event-stream')
    return response

@app.route('/update_session', methods=['POST'])
def update_session():
    """Backup endpoint to update session if on_close fails"""
    try:
        data = request.json
        user_query = data.get('user', '')
        assistant_response = data.get('assistant', '')
        sql_query = data.get('sql_query')
        if not user_query or not assistant_response:
            return jsonify({'success': False, 'error': 'Missing data'}), 400
        if 'chat_history' not in session:
            session['chat_history'] = []
        last_entry = session['chat_history'][-1] if session['chat_history'] else None
        if last_entry and last_entry.get('user') == user_query:
            logging.info("Conversation already in session, skipping duplicate")
            return jsonify({'success': True, 'message': 'Already exists'})
        new_entry = {
            'user': user_query,
            'assistant': assistant_response,
            'sql_query': sql_query,
            'timestamp': datetime.now().isoformat()
        }
        session['chat_history'].append(new_entry)
        if len(session['chat_history']) > 10:
            session['chat_history'] = session['chat_history'][-10:]
        session.modified = True
        logging.info(f"\u2705 Session updated via /update_session endpoint")
        return jsonify({'success': True, 'history_size': len(session['chat_history'])})
    except Exception as e:
        logging.error(f"\u274c Session update endpoint error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

# === End of Chatbot Integration ===

if __name__ == '__main__':
    # Initialize chatbot systems
    logging.info("Initializing chatbot RAG systems...")
    initialize_rag()
    initialize_conversation_rag()
    app.run(debug=True, port=5001, use_reloader=False, threaded=True)