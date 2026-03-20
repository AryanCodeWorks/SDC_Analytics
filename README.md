# SQL Chatbot Dashboard

An intelligent SQL query generation and visualization platform powered by Azure OpenAI GPT-4, designed for multi-database analytics, CRM management, and business intelligence reporting.

---

## 🎯 Overview

This project provides a **conversational interface** to generate SQL queries, execute them against databases, and visualize results—all without writing code. Perfect for analysts, business users, and developers who want to explore data naturally.

**Key Capabilities:**
- 💬 Natural language to SQL conversion using AI
- 📊 Interactive data visualization (Plotly)
- 📄 PDF report generation
- 🔐 Multi-user session management
- 🗄️ Multi-database support
- 🎨 Responsive web dashboard

---

## 📋 Quick Start

### Prerequisites
- Python 3.9+
- MySQL or compatible database
- Azure OpenAI API credentials
- Playwright for PDF rendering (`chromium`)

### Installation

1. **Clone/Extract the project**
   ```bash
   cd DashBoard5
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   python -m playwright install chromium
   ```

4. **Configure credentials**
   - Edit `db_utils.py` and set your Azure OpenAI credentials:
     ```python
     GPT_KEY = "your-api-key"
     GPT_ENDPOINT = "your-endpoint"
     ```
   - Update database connection details in `db_utils.py`

5. **Run the application**
   ```bash
   python app.py
   ```
   - Open browser: `http://localhost:5000`

---

## 🚀 Usage

### For Business Users / Analysts

1. **Login** with your session
2. **Select a database** from the dropdown
3. **Ask a question** in natural language:
   - *"Show me all campaigns with their total opportunities"*
   - *"Top 5 contacts by engagement actions"*
   - *"Revenue by business unit for Q4"*
4. **View results** as interactive tables or charts
5. **Export** as CSV, Excel, or PDF

### For Developers / Code Review

#### API Endpoints
- `GET /` - Main dashboard
- `POST /generate_chart` - Generate visualization
- `POST /execute_query` - Run SQL query
- `GET /download_pdf` - Generate PDF report
- `POST /chat` - Chatbot query processing

#### Key Modules

| File | Purpose |
|------|---------|
| `app.py` | Flask app & main logic (2,800+ lines) |
| `db_utils.py` | Database connections, query execution, AI integration |
| `pdf_renderer.py` | HTML → PDF conversion using Playwright |
| `schema_filter.py` | Database schema extraction & processing |
| `datetime_helper.py` | Date/time utilities |

#### Configuration Files
- `viz_config.json` - Visualization settings
- `database_schema.puml` - ER diagrams in PlantUML format

---

## 📁 Project Structure

```
DashBoard5/
├── app.py                          # Main Flask application
├── db_utils.py                     # Database & AI integration
├── pdf_renderer.py                 # PDF generation
├── schema_filter.py                # Schema processing
├── datetime_helper.py              # Date utilities
│
├── templates/                      # Jinja2 HTML templates
│   ├── index.html                  # Main dashboard
│   └── pdf_template.html           # PDF layout
│
├── static/                         # CSS, JS, vendor libraries
│   ├── css/
│   └── vendor/
│
├── database/                       # Database schemas & context
│   ├── analytics/
│   │   ├── database_schema.puml
│   │   ├── metadata.json
│   │   └── business_context.txt
│   └── gerdau_mock_data/
│
├── logs/                           # LLM interaction logs
│   ├── query_corrections.json
│   ├── text_insights.json
│   └── ...
│
├── query_outputs/                  # Cached query results
├── rag_cache/                      # RAG system cache
├── sessions/                       # User sessions (JSON)
├── uploads/                        # File uploads
│
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## 🔧 Configuration

### Database Setup

Edit `db_utils.py` to configure your databases:

```python
DATABASES_DIR = "database"  # Directory containing database configs
ACTIVE_DATABASE = None      # Set to specific db name or None for multi-db mode
```

Each database needs a `metadata.json` file with:
```json
{
  "database_name": "analytics",
  "tables": ["accounts", "contacts", "campaigns"],
  "connection_type": "mysql"
}
```

### Azure OpenAI Configuration

```python
GPT_KEY = "your-key"
GPT_ENDPOINT = "https://your-domain.openai.azure.com/"
DEPLOYMENT_NAME = "gpt-4o"      # Model name
```

### Environment Variables
Consider using `.env` file for sensitive data:
```
AZURE_OPENAI_KEY=your-key
AZURE_OPENAI_ENDPOINT=https://...
MYSQL_HOST=localhost
MYSQL_USER=root
MYSQL_PASSWORD=password
```

---

## 🎨 Features in Detail

### 1. SQL Query Generation
- Converts natural language to SQL using GPT-4
- Validates queries against schema
- Logs all interactions for debugging
- Supports query corrections & refinements

### 2. Data Visualization
- **Plotly** for interactive charts (line, bar, pie, scatter, etc.)
- **Seaborn** for statistical plots
- Auto-detects chart type based on data
- Configurable via `viz_config.json`

### 3. PDF Reports
- HTML to PDF conversion using Playwright
- Publication-ready formatting
- Embedded charts & tables
- Works on Azure Linux VMs (headless mode)

### 4. Multi-User Support
- Session-based user tracking
- Isolated database selections per user
- Session storage in `sessions/` directory

### 5. Caching & Performance
- LLM response caching
- Query result caching
- RAG (Retrieval-Augmented Generation) system
- Prevents duplicate API calls

---

## 📊 Database Schema

This project includes two demo databases:

### 1. **Analytics Database**
CRM & campaign management system with tables:
- `accounts` - Customer/organization profiles
- `contacts` - Individual people & their details
- `campaigns` - Marketing campaigns & initiatives
- `opportunities` - Revenue opportunities & deals
- `actions_taken` - Engagement activities
- `contact_interest` - Interest tracking
- `fulfillment` - Delivery & cost tracking

### 2. **Gerdau Mock Data**
Industry-specific operational data for testing

See detailed schema: [database_schema.puml](database_schema.puml)

---

## 🧪 Testing

Run the included test files:

```bash
# Test database initialization
python test_db_init.py

# Test KPI generation
python test_kpi.py

# Test PDF rendering
python test_pdf_setup.py

# Test modals & UI
python test_first_load_modal.py
```

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **"Module not found"** | Run `pip install -r requirements.txt` |
| **Playwright error** | Run `python -m playwright install chromium` |
| **Azure OpenAI connection failed** | Verify API key, endpoint, and network access |
| **PDF generation fails** | Check Playwright installation; on Linux, may need system libs |
| **Slow queries** | Check query logs in `logs/` directory; add database indexes |
| **Database connection error** | Verify credentials in `db_utils.py`; ensure MySQL is running |
| **Charts not rendering** | Check data types; ensure numeric columns for most chart types |

---

## 📝 Key Files Reference

### Backend Logic
- **[app.py](app.py)** - Flask routes, session management, business logic
- **[db_utils.py](db_utils.py)** - Database connections, query execution, LLM prompts
- **[schema_filter.py](schema_filter.py)** - Schema parsing & metadata extraction

### Frontend
- **[templates/index.html](templates/index.html)** - Main UI dashboard
- **[static/css/style.css](static/css/style.css)** - Styling

### Rendering & Utilities
- **[pdf_renderer.py](pdf_renderer.py)** - PDF generation using Playwright
- **[datetime_helper.py](datetime_helper.py)** - Date/time utilities

---

## 🔒 Security Notes

⚠️ **Important for Production:**
1. **Change Flask secret key** in `app.py`:
   ```python
   app.secret_key = 'generate-a-strong-random-key-here'
   ```

2. **Move credentials to environment variables** (never hardcode in code)

3. **Use HTTPS** in production

4. **Implement authentication** - currently session-based only

5. **Validate SQL queries** - GPT-generated SQL can be unpredictable

6. **Limit database user permissions** - use read-only credentials where possible

---

## 📦 Dependencies Overview

**Key Libraries:**
- `Flask` - Web framework
- `pandas` - Data manipulation
- `plotly` - Interactive visualizations
- `openai` - Azure OpenAI client
- `mysql-connector-python` - Database driver
- `jinja2` - Template rendering
- `playwright` - PDF rendering

See [requirements.txt](requirements.txt) for complete list with versions.

---

## 🚦 Development Workflow

### Adding a New Database
1. Create directory: `database/your_db_name/`
2. Add `metadata.json` with table definitions
3. Create `business_context.txt` with domain info
4. Generate `database_schema.puml` with ER diagram
5. Restart app - auto-discovers new database

### Adding a New Feature
1. Code feature in `app.py` or new module
2. Add route/endpoint with proper error handling
3. Update `templates/index.html` if UI change
4. Test with `test_*.py` files
5. Log interactions for debugging

### Debugging LLM Queries
Check logs in:
- `logs/query_corrections.json` - Query fixes
- `logs/kpi_generation.json` - KPI generation logs
- `logs/query_alternatives.json` - Alternative queries

---

## 📞 Support & Maintenance

### Logs Location
- `logs/` - All LLM interaction logs
- Check here first for debugging issues
- Auto-rotated (monitor disk space)

### Performance Optimization
- Database indexing: Check slow query logs
- Caching strategy: Review `rag_cache/` and `query_outputs/`
- Session cleanup: Periodically clear old sessions in `sessions/` dir

### Common Maintenance Tasks
```bash
# Clear cache
rm -rf rag_cache/* query_outputs/*

# View current sessions
ls -la sessions/

# Check application logs
tail -f logs/kpi_generation.json
```

---

## 🎓 Learning Resources

- **Flask Documentation**: https://flask.palletsprojects.com/
- **Plotly Guide**: https://plotly.com/python/
- **Azure OpenAI**: https://platform.openai.com/docs/
- **PlantUML ER Diagrams**: https://plantuml.com/entity-relationship-diagram

---

## 📄 License & Credits

Built as a modern data analytics platform combining conversational AI with business intelligence.

---

## ✅ Checklist for First-Time Setup

- [ ] Python 3.9+ installed
- [ ] Virtual environment created & activated
- [ ] Dependencies installed: `pip install -r requirements.txt`
- [ ] Playwright installed: `python -m playwright install chromium`
- [ ] Azure OpenAI credentials configured
- [ ] Database credentials set in `db_utils.py`
- [ ] App started: `python app.py`
- [ ] Dashboard accessible at `http://localhost:5000`
- [ ] Test query executed successfully
- [ ] PDF generation tested
- [ ] Multi-database switching verified

---

**Ready to explore your data? Start asking questions!** 🚀
