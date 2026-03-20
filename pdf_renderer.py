"""
PDF Renderer Module

Converts HTML to PDF using Playwright (Chromium).
Optimized for Azure Linux VM (Ubuntu 22.04) with headless rendering.
No sandbox, no display server required.
"""

import asyncio
import logging
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def render_html(template_name: str, context: dict) -> str:
    """
    Render HTML from a Jinja2 template.
    
    Args:
        template_name: Name of the template file (e.g., 'pdf_template.html')
        context: Dictionary of variables to pass to the template
        
    Returns:
        Rendered HTML string
        
    Raises:
        FileNotFoundError: If template file not found
        Exception: If template rendering fails
    """
    try:
        # Get the templates directory
        templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
        
        # Create Jinja2 environment
        env = Environment(
            loader=FileSystemLoader(templates_dir),
            autoescape=True
        )
        
        # Load and render template
        template = env.get_template(template_name)
        html = template.render(context)
        
        logger.info(f"Successfully rendered template: {template_name}")
        return html
        
    except FileNotFoundError as e:
        logger.error(f"Template file not found: {template_name}")
        raise FileNotFoundError(f"Template '{template_name}' not found in templates directory") from e
    except Exception as e:
        logger.error(f"Error rendering template '{template_name}': {str(e)}")
        raise


async def _html_to_pdf_bytes_async(html: str) -> bytes:
    """
    Convert HTML to PDF bytes using Playwright Chromium.
    Async implementation optimized for Azure Linux VM.
    
    Args:
        html: HTML content as string
        
    Returns:
        PDF file content as bytes
        
    Raises:
        RuntimeError: If browser launch or PDF generation fails
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError(
            "Playwright not installed. Please run:\n"
            "  pip install playwright\n"
            "  python -m playwright install chromium"
        )
    
    browser = None
    try:
        async with async_playwright() as p:
            # Launch Chromium with Azure VM-specific flags
            # --no-sandbox: Required for unprivileged containers
            # --disable-dev-shm-usage: Prevents shared memory issues on Azure VMs
            browser = await p.chromium.launch(
                headless=True,
                args=[
                    '--no-sandbox',
                    '--disable-dev-shm-usage',
                    '--disable-gpu',
                    '--single-process=false',
                ],
            )
            
            logger.info("Chromium browser launched successfully")
            
            # Create a new page
            page = await browser.new_page()
            
            # Set viewport for A4 size (210mm x 297mm at 96 DPI)
            await page.set_viewport_size({"width": 1188, "height": 1680})
            
            # Load HTML content
            await page.set_content(html, wait_until='networkidle')
            logger.info("HTML content loaded into page")
            
            # Generate PDF with A4 settings
            pdf_bytes = await page.pdf(
                format='A4',
                margin={
                    'top': '10mm',
                    'bottom': '10mm',
                    'left': '10mm',
                    'right': '10mm',
                },
                print_background=True,
            )
            
            logger.info(f"PDF generated successfully ({len(pdf_bytes)} bytes)")
            
            await page.close()
            return pdf_bytes
            
    except Exception as e:
        logger.error(f"Error during PDF generation: {str(e)}")
        raise RuntimeError(
            f"PDF generation failed: {str(e)}\n\n"
            "TROUBLESHOOTING STEPS FOR AZURE VM:\n"
            "1. Ensure Playwright Chromium is installed:\n"
            "   python -m playwright install chromium\n"
            "2. Check disk space:\n"
            "   df -h\n"
            "3. Verify /dev/shm is accessible:\n"
            "   ls -la /dev/shm\n"
            "4. If /dev/shm is full, increase size:\n"
            "   mount -o remount,size=2G /dev/shm\n"
            "5. Check Chromium binary exists:\n"
            "   find ~/.cache -name 'chromium*' -type f\n"
        ) from e
    finally:
        if browser:
            await browser.close()


def html_to_pdf_bytes(html: str) -> bytes:
    """
    Synchronous wrapper around async HTML to PDF conversion.
    
    This function converts HTML content to PDF bytes using Playwright's
    bundled Chromium browser. It's optimized for serverless and containerized
    environments like Azure Linux VMs.
    
    Args:
        html: HTML content as string
        
    Returns:
        PDF file content as bytes
        
    Raises:
        RuntimeError: If PDF generation fails
    """
    try:
        # Run the async function using asyncio
        pdf_bytes = asyncio.run(_html_to_pdf_bytes_async(html))
        return pdf_bytes
    except RuntimeError:
        # Re-raise RuntimeError with helpful messages
        raise
    except Exception as e:
        logger.error(f"Unexpected error in html_to_pdf_bytes: {str(e)}")
        raise RuntimeError(f"Failed to convert HTML to PDF: {str(e)}") from e


def generate_pdf_from_html(html: str, output_path: str = None) -> bytes:
    """
    Generate PDF from HTML string and optionally save to file.
    
    Args:
        html: HTML content as string
        output_path: Optional file path to save PDF
        
    Returns:
        PDF bytes
    """
    pdf_bytes = html_to_pdf_bytes(html)
    
    if output_path:
        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'wb') as f:
                f.write(pdf_bytes)
            logger.info(f"PDF saved to: {output_path}")
        except Exception as e:
            logger.error(f"Error saving PDF to file: {str(e)}")
            raise
    
    return pdf_bytes
