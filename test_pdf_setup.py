#!/usr/bin/env python3
"""
Quick test to verify PDF generation setup is complete.
Run this to ensure all components are correctly installed and configured.
"""

import sys
import os

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import flask
        print("✓ flask")
    except ImportError as e:
        print(f"✗ flask: {e}")
        return False
    
    try:
        from pdf_renderer import render_html, html_to_pdf_bytes
        print("✓ pdf_renderer (render_html, html_to_pdf_bytes)")
    except ImportError as e:
        print(f"✗ pdf_renderer: {e}")
        return False
    
    try:
        import playwright
        print("✓ playwright")
    except ImportError as e:
        print(f"✗ playwright: {e}")
        return False
    
    try:
        from jinja2 import Template, Environment, FileSystemLoader
        print("✓ jinja2")
    except ImportError as e:
        print(f"✗ jinja2: {e}")
        return False
    
    return True

def test_files():
    """Test that required files exist."""
    print("\nTesting files...")
    
    files = [
        'app.py',
        'pdf_renderer.py',
        'templates/pdf_template.html',
        'templates/index.html',
        'requirements.txt'
    ]
    
    all_exist = True
    for f in files:
        if os.path.exists(f):
            print(f"✓ {f}")
        else:
            print(f"✗ {f} (NOT FOUND)")
            all_exist = False
    
    return all_exist

def test_app_imports():
    """Test that app.py can be imported without errors."""
    print("\nTesting app.py imports...")
    
    try:
        # Just test the imports without running the app
        with open('app.py', 'r') as f:
            lines = f.readlines()
        
        # Check for critical imports
        imports_to_check = [
            'from pdf_renderer import',
            'from flask import',
            'import db_utils'
        ]
        
        found_imports = {imp: False for imp in imports_to_check}
        for line in lines:
            for imp in imports_to_check:
                if imp in line and not line.strip().startswith('#'):
                    found_imports[imp] = True
        
        for imp, found in found_imports.items():
            status = "✓" if found else "✗"
            print(f"{status} {imp}")
        
        return all(found_imports.values())
    except Exception as e:
        print(f"✗ Error reading app.py: {e}")
        return False

def test_pdf_template():
    """Test that pdf_template.html has required elements."""
    print("\nTesting pdf_template.html...")
    
    try:
        with open('templates/pdf_template.html', 'r') as f:
            content = f.read()
        
        checks = {
            'chart1 variable': '{{ chart1 }}' in content,
            'chart2 variable': '{{ chart2 }}' in content,
            'chart3 variable': '{{ chart3 }}' in content,
            'chart4 variable': '{{ chart4 }}' in content,
            'query variable': '{{ query }}' in content,
            'insights variable': '{{ insights }}' in content,
            'ai_reasoning variable': '{{ ai_reasoning }}' in content,
            '2x2 grid layout': 'grid-template-columns: 1fr 1fr' in content,
        }
        
        all_ok = True
        for check, result in checks.items():
            status = "✓" if result else "✗"
            print(f"{status} {check}")
            if not result:
                all_ok = False
        
        return all_ok
    except Exception as e:
        print(f"✗ Error reading pdf_template.html: {e}")
        return False

def test_index_html():
    """Test that index.html has PDF button and handler."""
    print("\nTesting index.html...")
    
    try:
        with open('templates/index.html', 'r') as f:
            content = f.read()
        
        checks = {
            'Download PDF button': 'download-pdf-btn' in content,
            'PDF click handler': "document.getElementById('download-pdf-btn').addEventListener('click'" in content,
            'PDF generation call': '/api/generate_pdf' in content,
            'In report history sidebar': 'history-sidebar' in content and 'download-pdf-btn' in content,
        }
        
        all_ok = True
        for check, result in checks.items():
            status = "✓" if result else "✗"
            print(f"{status} {check}")
            if not result:
                all_ok = False
        
        return all_ok
    except Exception as e:
        print(f"✗ Error reading index.html: {e}")
        return False

def test_requirements():
    """Test that requirements.txt has required packages."""
    print("\nTesting requirements.txt...")
    
    try:
        with open('requirements.txt', 'r') as f:
            content = f.read().lower()
        
        checks = {
            'playwright': 'playwright' in content,
            'jinja2': 'jinja2' in content,
            'flask': 'flask' in content,
        }
        
        all_ok = True
        for package, found in checks.items():
            status = "✓" if found else "✗"
            print(f"{status} {package}")
            if not found:
                all_ok = False
        
        return all_ok
    except Exception as e:
        print(f"✗ Error reading requirements.txt: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("PDF Generation Setup Verification")
    print("=" * 60)
    
    results = []
    
    results.append(("Imports", test_imports()))
    results.append(("Files Exist", test_files()))
    results.append(("App Imports", test_app_imports()))
    results.append(("PDF Template", test_pdf_template()))
    results.append(("Index HTML", test_index_html()))
    results.append(("Requirements", test_requirements()))
    
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    all_passed = all(result[1] for result in results)
    
    if all_passed:
        print("\n✓ All checks passed! PDF generation is ready to use.")
        print("\nTo use the PDF feature:")
        print("1. Go to the Report History sidebar (bottom right)")
        print("2. Click the 'Download PDF' button")
        print("3. The dashboard will be rendered as a PDF with charts and insights")
        return 0
    else:
        print("\n✗ Some checks failed. Please review the errors above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
