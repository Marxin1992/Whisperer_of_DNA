#!/usr/bin/env python3
"""
Generate HTML report from Jupyter notebooks
Shows all outputs (plots, tables, etc.) in a single interactive HTML file
Automatically opens in browser for viewing

Usage:
    python generate_report.py <notebook.ipynb>
    python generate_report.py  # converts specific notebooks in ./notebooks/

Requires: nbconvert, jupyter
"""

import os
import sys
import webbrowser
import subprocess
from pathlib import Path


def convert_notebook(notebook_path, output_dir="notebooks/reports"):
    """Convert a single notebook to HTML with embedded images"""
    notebook_path = Path(notebook_path)
    
    if not notebook_path.exists():
        print(f"Error: {notebook_path} not found")
        return None
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Output filename
    output_file = output_dir / f"{notebook_path.stem}.html"
    
    print(f"Converting: {notebook_path.name}")
    
    try:
        # Use nbconvert to convert notebook to HTML (no input code, only output)
        cmd = [
            "jupyter", "nbconvert",
            "--to", "html",
            "--output", str(output_file.absolute()),
            "--embed-images",
            "--no-input",
            str(notebook_path.absolute())
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"  ✓ Created: {output_file}")
            return str(output_file)
        else:
            print(f"  ✗ Error: {result.stderr}")
            return None
            
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return None


def main():
    notebooks_dir = Path("notebooks")
    html_files = []
    
    # Specific notebooks to convert
    notebook_names = [
        "drawpreandtrue.ipynb",
        "drawattentionweights_enrichment_new.ipynb",
        "drawattentionweights_enrichment_clean_new.ipynb"
    ]
    
    # If notebook path provided as argument
    if len(sys.argv) > 1:
        notebook_path = sys.argv[1]
        output_file = convert_notebook(notebook_path)
        if output_file:
            html_files.append(output_file)
    else:
        # Convert specified notebooks
        if not notebooks_dir.exists():
            print(f"Error: {notebooks_dir} directory not found")
            sys.exit(1)
        
        print(f"Converting {len(notebook_names)} specific notebook(s)...")
        print()
        
        for notebook_name in notebook_names:
            notebook_path = notebooks_dir / notebook_name
            if notebook_path.exists():
                output_file = convert_notebook(notebook_path)
                if output_file:
                    html_files.append(output_file)
            else:
                print(f"Warning: {notebook_path} not found")
        
        print()
    
    # Open generated HTML files in browser
    if html_files:
        print(f"Opening {len(html_files)} report(s) in browser...\n")
        for html_file in html_files:
            # Convert to absolute path for browser
            html_path = Path(html_file).resolve()
            webbrowser.open(f"file://{html_path}")
            print(f"  → {html_file}")
        print("\nDone!")
    else:
        print("No reports generated.")


if __name__ == "__main__":
    main()
