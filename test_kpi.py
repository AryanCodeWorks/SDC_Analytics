#!/usr/bin/env python
"""Test script to verify KPI generation returns 4 KPIs"""
import requests
import time
import sys

# Wait a bit for Flask to fully start
time.sleep(3)

try:
    response = requests.post('http://127.0.0.1:5001/api/generate_kpis', timeout=60)
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        kpis = response.json()
        print(f"\n✓ KPIs returned: {len(kpis)}/4")
        print("\nKPI Titles:")
        for i, kpi in enumerate(kpis, 1):
            title = kpi.get('title', 'Unknown')
            value = kpi.get('value', 'N/A')
            print(f"  {i}. {title} = {value}")
        
        if len(kpis) == 4:
            print("\n✅ SUCCESS: All 4 KPIs were generated!")
            sys.exit(0)
        else:
            print(f"\n⚠️  WARNING: Expected 4 KPIs but got {len(kpis)}")
            sys.exit(1)
    else:
        print(f"❌ Error: HTTP {response.status_code}")
        print(response.text)
        sys.exit(1)
        
except Exception as e:
    print(f"❌ Error: {str(e)}")
    sys.exit(1)
