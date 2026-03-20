# Environment Configuration Setup

## Overview
All sensitive credentials (API keys, database passwords, etc.) are now stored in a `.env` file instead of being hardcoded in Python files. This follows security best practices and prevents accidental commit of secrets to version control.

## Setup Instructions

### 1. Install Dependencies
First, install the required packages including `python-dotenv`:

```bash
pip install -r requirements.txt
```

### 2. Create `.env` File
Copy the `.env.example` file to create your own `.env` file with actual values:

```bash
cp .env.example .env
```

### 3. Fill in Your Credentials
Edit the `.env` file and replace the placeholder values with your actual credentials:

```env
# Azure OpenAI Configuration (GPT)
AZURE_GPT_API_KEY=your_actual_gpt_api_key
AZURE_GPT_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_GPT_DEPLOYMENT_NAME=gpt-4o
AZURE_GPT_API_VERSION=2024-08-01-preview

# Azure OpenAI Configuration (Whisper)
AZURE_WHISPER_ENDPOINT=https://your-whisper-resource.openai.azure.com
AZURE_WHISPER_API_KEY=your_actual_whisper_api_key
AZURE_WHISPER_DEPLOYMENT_NAME=gpt-4o-transcribe
AZURE_WHISPER_API_VERSION=2025-03-01-preview

# Flask Configuration
FLASK_SECRET_KEY=your-secure-random-key-here

# Database Configuration (Optional - for MySQL/Railway)
DB_HOST=your_mysql_host
DB_USER=your_mysql_user
DB_PASSWORD=your_mysql_password
DB_NAME=your_database_name

# Application Settings
ENVIRONMENT=development
DEBUG=False
```

## Environment Variables Reference

### Azure OpenAI (GPT-4o)
- **AZURE_GPT_API_KEY**: Your Azure OpenAI API key for GPT
- **AZURE_GPT_ENDPOINT**: Your Azure OpenAI endpoint URL
- **AZURE_GPT_DEPLOYMENT_NAME**: Deployment name (usually "gpt-4o")
- **AZURE_GPT_API_VERSION**: API version for GPT calls

### Azure OpenAI (Whisper - Speech-to-Text)
- **AZURE_WHISPER_ENDPOINT**: Your Azure OpenAI endpoint for Whisper
- **AZURE_WHISPER_API_KEY**: Your Azure OpenAI API key for Whisper
- **AZURE_WHISPER_DEPLOYMENT_NAME**: Deployment name for Whisper
- **AZURE_WHISPER_API_VERSION**: API version for Whisper calls

### Flask
- **FLASK_SECRET_KEY**: Secret key for Flask session management. Use a strong, random value in production

### Database Configuration (Optional)
Only needed if using MySQL/Railway instead of local SQLite:
- **DB_HOST**: MySQL server hostname
- **DB_USER**: MySQL username
- **DB_PASSWORD**: MySQL password
- **DB_NAME**: Database name

### Application Settings
- **ENVIRONMENT**: Set to "development" or "production"
- **DEBUG**: Set to "False" in production

## Security Notes

### Important: .gitignore
The `.gitignore` file is configured to prevent the `.env` file from being committed to version control. **Never** commit the `.env` file with real credentials.

### Safe Pattern
- `.env` (actual credentials) → **NOT committed**
- `.env.example` (template only) → **IS committed**

### Getting Credentials
To get your Azure OpenAI credentials:
1. Go to [Azure Portal](https://portal.azure.com)
2. Navigate to your Azure OpenAI resource
3. Under "Keys and Endpoints", find your API key and endpoint URL
4. Use these values in your `.env` file

## How It Works

The Python code now uses `python-dotenv` to automatically load variables from the `.env` file:

### In app.py
```python
from dotenv import load_dotenv

# Load environment variables at startup
load_dotenv()

# Use variables with os.getenv()
api_key = os.getenv('AZURE_GPT_API_KEY')
secret_key = os.getenv('FLASK_SECRET_KEY', 'default-value')
```

### In db_utils.py
Same pattern - `load_dotenv()` is called at module import, then `os.getenv()` retrieves values as needed.

## Troubleshooting

### Variables Not Loading
1. Ensure `.env` is in the project root directory
2. Verify you've called `load_dotenv()` before accessing variables
3. Check that environment variable names match exactly (case-sensitive)

### Connection Failures
If you're getting connection errors:
- Verify all required credentials are present in `.env`
- Check that API endpoints are correct
- Ensure API keys haven't expired

## Production Deployment

For production:
1. Set environment variables directly on your hosting platform (Heroku, Railway, Cloud Run, etc.)
2. Do **NOT** use a `.env` file in production
3. Set `DEBUG=False`
4. Use a strong `FLASK_SECRET_KEY`
5. Monitor for any accidentally exposed credentials

## References
- [python-dotenv Documentation](https://python-dotenv.readthedocs.io/)
- [Azure OpenAI Documentation](https://learn.microsoft.com/en-us/azure/ai-services/openai/)
- [Flask Configuration](https://flask.palletsprojects.com/en/2.3.x/config/)
