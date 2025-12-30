#!/usr/bin/env python3
"""
Launch script for Stock Price Prediction AI Streamlit App
"""

import subprocess
import sys
import os

def main():
    """Launch the Streamlit app"""
    
    print("🚀 Launching Stock Price Prediction AI...")
    print("📊 This will open a web browser with the interactive app")
    print("💡 Make sure you have all dependencies installed:")
    print("   pip install -r requirements_streamlit.txt")
    print()
    
    # Check if streamlit is installed
    try:
        import streamlit
        print(f"✅ Streamlit {streamlit.__version__} is installed")
    except ImportError:
        print("❌ Streamlit is not installed. Please run:")
        print("   pip install streamlit")
        return
    
    # Launch the app
    try:
        print("🌐 Starting Streamlit server...")
        print("📱 The app will open in your default web browser")
        print("🔄 To stop the app, press Ctrl+C in this terminal")
        print()
        
        # Run streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ])
        
    except KeyboardInterrupt:
        print("\n🛑 App stopped by user")
    except Exception as e:
        print(f"❌ Error launching app: {e}")

if __name__ == "__main__":
    main()
