Help underprivileged or less know population to make better or right choice of healthcare benefits based on available government schemes etc
Multi-Source Clinical Discovery Engine

An automated web discovery and AI extraction tool built with Flask, Playwright, BeautifulSoup, and Llama 3. It searches regional healthcare directories, extracts unstructured facility data, and ranks hospitals and clinics based on medical infrastructure, specialist qualifications, and treatment Value-for-Money (VFM).

Key Features

• Dual-Mode Search Interface: Search either by structured demographics (State, District, Taluk, Pincode, Speciality, and Target Treatment) or via a freeform text query override.
• 3-Tier Discovery & Fallback Pipeline:
	1. Search Engine Discovery: Uses Playwright with stealth browser settings to query and extract top healthcare directory links.
	2. Direct Registry Fallback: Queries recognized medical registers (such as NABH, IndHeal, and Justdial) if primary search results are empty.
	3. AI Baseline Synthesis: Generates structured fallback directory data when live web scraping yields no matches.
• LLM-Powered Structured Extraction: Parses raw HTML text into clean JSON records capturing facility names, contact details, star ratings, review counts, medical infrastructure (ICU, MRI, CT, Cath Lab), and doctor qualifications.
• Quantitative & VFM Ranking Engine: Scores facilities out of 10.0 points and computes a specialized Value-for-Money (VFM) metric when a target treatment is specified.

Tech Stack

• Backend: Python, Flask, Gunicorn
• Web Scraping & Parsing: Playwright (Chromium), BeautifulSoup4, Requests
• AI Orchestration: Llama 3 (via Groq OpenAI-compatible API or local Ollama)

Quick Start

1. Install dependencies:bash
pip install -r requirements.txt
playwright install chromium
Use code with caution.
2. Set your API key (if using Groq):bash
export GROQ_API_KEY="your_api_key_here"
Use code with caution.
3. Run the application:bash
python3 output.py
Use code with caution.
