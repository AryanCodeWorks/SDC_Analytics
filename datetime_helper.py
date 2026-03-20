"""Helper to get current datetime formatted for LLM prompts."""
from datetime import datetime

def get_current_datetime_info() -> str:
    """Return formatted current date/time info for LLM prompts.
    
    Example output:
    Current Date & Time: 2025-11-11 14:30:45 (Tuesday)
    Year: 2025, Month: 11 (November), Day: 11
    """
    now = datetime.now()
    day_name = now.strftime("%A")
    month_name = now.strftime("%B")
    return (
        f"Current Date & Time: {now.strftime('%Y-%m-%d %H:%M:%S')} ({day_name})\n"
        f"Year: {now.year}, Month: {now.month} ({month_name}), Day: {now.day}"
    )

if __name__ == "__main__":
    print(get_current_datetime_info())
