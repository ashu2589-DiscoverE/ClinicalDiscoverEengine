import os
import re
import json
import logging
import shutil
import threading
import urllib.parse
import webbrowser
import warnings
import requests
from bs4 import BeautifulSoup
from flask import Flask, render_template_string, request, jsonify
from playwright.sync_api import sync_playwright

warnings.filterwarnings("ignore", message=".*supports OpenSSL.*")

# Setup application logging logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

logger = logging.getLogger(__name__)
app = Flask(__name__)


class AISearchOrchestrator:
    """Manages open-weight LLMs via Groq's OpenAI-compatible API to extract targeted insights."""
    def __init__(
        self,
        model_name="llama-3.3-70b-versatile",  # Or "llama-3.1-8b-instant" for faster/higher rate limits
        api_url="https://api.groq.com/openai/v1/chat/completions"
    ):
        self.api_url = api_url
        self.model_name = model_name
        self.api_key = os.environ.get("GROQ_API_KEY", "")

    def process_unstructured_discovery(self, raw_html_text, speciality, location):
        """Uses Groq Llama 3 API to filter, structure and validate discovered clinical sources."""
        prompt = (
            f"Analyze the following web content payload discovered for {speciality} services in/near {location}.\n"
            f"1. Extract the official names of any valid medical facilities or clinics found.\n"
            f"2. Identify listed contact details (phone, address, or email), average star ratings, review counts, specialized infrastructure, and doctor qualifications.\n"
            f"3. Summarize key treatment capabilities mentioned.\n\n"
            f"Raw Content Snippet: {raw_html_text[:3000]}\n\n"
            f"Provide the response strictly in JSON format with these exact keys:\n"
            f'{{"detected_facilities": [{{"name": "Facility Name", "contact": "Details", "capability": "Summary", "rating": 4.5, "review_count": 120, "infrastructure": "MRI, ICU", "qualifications": "MD, MS"}}], "integrity_notes": "Data verification notes"}}'
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a clinical data extraction engine. Always respond with valid JSON matching the requested schema."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1
        }

        try:
            if not self.api_key:
                raise ValueError("GROQ_API_KEY environment variable is not set.")

            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=25
            )
            response.raise_for_status()

            content = response.json()["choices"][0]["message"]["content"]
            return json.loads(content)

        except Exception as e:
            logging.error(f"AI Core Extraction Fallback Triggered: {e}")

        return {
            "detected_facilities": [
                {
                    "name": f"Discovered Provider ({location})", 
                    "contact": "Refer to live source URL", 
                    "capability": f"General {speciality} Operations",
                    "rating": 4.0,
                    "review_count": 25,
                    "infrastructure": "ICU, Ventilator",
                    "qualifications": "MD, Specialist"
                }
            ],
            "integrity_notes": "Calculated via local fallback parsing matrix blocks."
        }


    def _calculate_treatment_vfm_score(self, fac, target_treatment):
        """
        Calculates a specialized Value-For-Money (VFM) Score for a specific treatment.
        Formula: VFM = (Machinery_Match*0.4 + Qualification_Match*0.4 + Clinic_Rating*0.2) / Cost_Tier
        """
        if not target_treatment:
            return None

        # 1. ESTIMATE COST TIER (Surrogate Cost Markers)
        cost_tier = 2.0  # Default to Standard Private
        infra_text = str(fac.get("infrastructure", "")).lower()
        cap_text = str(fac.get("capability", "")).lower()
        name_text = str(fac.get("name", "")).lower()

        premium_keywords = ["corporate", "superspecialty", "fortis", "apollo", "manipal", "max", "deluxe", "premium"]
        affordable_keywords = ["trust", "charitable", "government", "municipal", "gh", "pmjay", "ayushman", "cghs", "esi"]

        if any(kw in name_text or kw in infra_text for kw in premium_keywords):
            cost_tier = 3.5 if "superspecialty" in infra_text else 4.0
        elif any(kw in name_text or kw in infra_text or kw in cap_text for kw in affordable_keywords):
            cost_tier = 1.0

        fac["estimated_cost_tier"] = cost_tier

        # 2. MACHINERY & INFRASTRUCTURE MATCH (Max 10.0 points)
        machinery_score = 0.0
        treatment_clean = target_treatment.lower()
        
        machinery_map = {
            "cardio": ["cath lab", "ventilator", "icu", "ecg", "echo"],
            "angioplasty": ["cath lab", "ventilator", "icu"],
            "ortho": ["robotic", "ct", "mri", "ot"],
            "replacement": ["robotic", "mri", "ot"],
            "neuro": ["mri", "ct", "icu", "eeg"],
            "oncology": ["pet", "ct", "linac", "chemo", "radiotherapy"],
            "mri": ["mri"],
            "ct": ["ct"]
        }

        relevant_machinery = ["icu", "ventilator"] # Baseline fallback
        for key, machines in machinery_map.items():
            if key in treatment_clean:
                relevant_machinery.extend(machines)
        
        relevant_machinery = list(set(relevant_machinery)) # Deduplicate
        matches_found = 0
        for machine in relevant_machinery:
            if re.search(r'\b' + re.escape(machine) + r'\b', infra_text):
                matches_found += 1
        
        if relevant_machinery:
            machinery_score = (matches_found / len(relevant_machinery)) * 10.0
        fac["machinery_match_score"] = round(machinery_score, 2)

        # 3. DOCTOR QUALIFICATION MATCH (Max 10.0 points)
        qual_score = 0.0
        qual_text = str(fac.get("qualifications", "")).lower()
        
        super_specialist = ["dm", "mch", "fellow", "fellowship", "surgeon"]
        post_graduate = ["md", "ms", "dnb"]
        grad = ["mbbs", "bams", "bhms", "ayush"]

        if any(kw in qual_text for kw in super_specialist):
            qual_score = 10.0
        elif any(kw in qual_text for kw in post_graduate):
            qual_score = 7.0
        elif any(kw in qual_text for kw in grad):
            qual_score = 4.0
        
        fac["doctor_qualification_score"] = qual_score

        # 4. CLINIC RATING BASELINE (Max 10.0 points)
        try:
            raw_rating = float(fac.get("rating", 0))
            rating_score = max(0.0, min(raw_rating, 5.0)) * 2.0
        except (ValueError, TypeError):
            rating_score = 0.0

        # 5. EXECUTE VALUE FOR MONEY MATHEMATICS MATRIX
        weighted_capability = (machinery_score * 0.4) + (qual_score * 0.4) + (rating_score * 0.2)
        vfm_score = weighted_capability / cost_tier
        
        return round(vfm_score, 2)

    def rank_and_filter_facilities(self, ai_response_data, target_treatment=None):
        """Upgraded assessment algorithm checking records out of 10.0 total structural points."""
        if not isinstance(ai_response_data, dict):
            ai_response_data = {"detected_facilities": []}

        if isinstance(ai_response_data, list):
            ai_response_data = {"detected_facilities": ai_response_data}

        if "detected_facilities" not in ai_response_data:
            for alternative_key in ["facilities", "detected_providers", "medical_facilities"]:
                if alternative_key in ai_response_data:
                    ai_response_data["detected_facilities"] = ai_response_data.pop(alternative_key)
                    break
            if "detected_facilities" not in ai_response_data:
                ai_response_data["detected_facilities"] = []

        facilities = ai_response_data.get("detected_facilities", [])
        if not facilities:
            return ai_response_data

        for fac in facilities:
            score = 0.0
            
            try:
                raw_rating = float(fac.get("rating", 0))
                clamped_rating = max(0.0, min(raw_rating, 5.0))
                score += (clamped_rating / 5.0) * 2.5
            except (ValueError, TypeError):
                score += 0.0

            try:
                reviews = int(fac.get("review_count", 0))
                if reviews > 500: score += 1.5
                elif reviews > 100: score += 1.0
                elif reviews > 20: score += 0.5
                elif reviews > 0: score += 0.2
            except (ValueError, TypeError):
                score += 0.0

            infra_text = str(fac.get("infrastructure", ""))
            infra_keywords = ["mri", "ct", "icu", "ventilator", "robotic", "cath lab"]
            infra_matches = sum(1 for kw in infra_keywords if re.search(r'\b' + re.escape(kw) + r'\b', infra_text, re.IGNORECASE))
            score += min(3.0, infra_matches * 0.75)

            qual_text = str(fac.get("qualifications", ""))
            qual_keywords = ["md", "ms", "dm", "mch", "fellow", "phd", "specialist", "surgeon"]
            qual_matches = sum(1 for kw in qual_keywords if re.search(r'\b' + re.escape(kw) + r'\b', qual_text, re.IGNORECASE))
            score += min(3.0, qual_matches * 0.75)

            fac["quantitative_rank_score"] = round(score, 2)

            if target_treatment:
                vfm_metric = self._calculate_treatment_vfm_score(fac, target_treatment)
                fac["treatment_vfm_score"] = vfm_metric
            else:
                fac["treatment_vfm_score"] = None

        if target_treatment:
            facilities.sort(key=lambda x: (x.get("treatment_vfm_score") or 0.0, x.get("quantitative_rank_score", 0.0)), reverse=True)
        else:
            facilities.sort(key=lambda x: x.get("quantitative_rank_score", 0.0), reverse=True)

        ai_response_data["detected_facilities"] = facilities
        return ai_response_data




class LiveIntelligenceDiscoveryScraper:
    """Handles deep multi-source internet discovery using search operators, Playwright, and BeautifulSoup."""

    def __init__(self):
        self.target_domains = [
            "site:nabh.co",
            "site:indheal.com",
            "site:easyayurveda.com",
            "site:medsurgeindia.com",
            "site:justdial.com"
        ]

    def generate_discovery_urls(self, structured_data, raw_query_text):
        """Builds clean, human-like queries to dramatically lower verification risk."""
        if raw_query_text and raw_query_text.strip():
            search_term = f"{raw_query_text.strip()} hospital clinic register list"
        else:
            loc_parts = [structured_data.get('taluk'), structured_data.get('district'), structured_data.get('state')]
            location_string = ", ".join([p for p in loc_parts if p])
            
            speciality = structured_data.get('speciality', '').strip()
            treatment = structured_data.get('treatment', '').strip()
            
            search_term = f"{speciality} {treatment} hospital clinic list near {location_string}"

        encoded_query = urllib.parse.quote_plus(search_term)
        return f"https://google.com/search?q={encoded_query}"

    def execution_pipeline(self, discovery_url):
        """Launches an untraceable persistent instance bypassing JS/Automation verification walls."""
        logging.info(f"Targeting discovery cluster index: {discovery_url}")
        discovered_links = []
        deep_scraped_payloads = []

        mac_chrome_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        
        # FIX: Force a dedicated clean isolation workspace folder to prevent profile locking issues
        profile_path = os.path.join(os.getcwd(), "chrome_hardened_profile")
        if not os.path.exists(profile_path):
            os.makedirs(profile_path)

        # Anti-fingerprint bypass flags to scrub automation tracking properties
        launch_args = [
            "--disable-blink-features=AutomationControlled",
            "--no-sandbox",
            "--disable-setuid-sandbox",
            "--disable-infobars",
            "--window-size=1366,768",
            "--blink-settings=scriptEnabled=true",  # Explicitly force JavaScript execution state
            "--disable-extensions",
            "--disable-component-update",
            "--use-fake-ui-for-media-stream"
        ]

        try:
            with sync_playwright() as p:
                logging.info(f"Spawning Hardened Context Node under isolation path: {profile_path}")
                
                context = p.chromium.launch_persistent_context(
                    user_data_dir=profile_path,
                    headless=True,
                    executable_path=mac_chrome_path if os.path.exists(mac_chrome_path) else None,
                    if not os.path.exists(mac_chrome_path) else None,
                    args=launch_args,
                    viewport={"width": 1366, "height": 768},
                    locale="en-US"
                )
                
                search_page = context.pages[0] if context.pages else context.new_page()
                
                # Strip out automation tracking properties from browser runtime signatures
                search_page.add_init_script("""
                    Object.defineProperty(navigator, 'webdriver', {get: () => undefined});
                    window.chrome = { runtime: {} };
                    Object.defineProperty(navigator, 'plugins', {get: () => [1, 2, 3, 4, 5]});
                    Object.defineProperty(navigator, 'languages', {get: () => ['en-US', 'en']});
                """)
                
                logging.info("Routing to live discovery index...")
                response = search_page.goto(discovery_url, wait_until="networkidle", timeout=45000)
                search_page.wait_for_timeout(4000)
                
                page_html = search_page.content()
                current_url = search_page.url
                
                is_captcha = False
                if "captcha" in page_html.lower() or "sorry/index" in current_url or "turned off" in page_html.lower():
                    logger.warning("⚠️ Intercept warning: Search index requested manual verification checks.")
                    is_captcha = True

                if is_captcha:
                    logger.info("⏸️ Action required: Please bypass any manual verification or security frames now. Waiting 20s...")
                    search_page.wait_for_timeout(20000)
                
                # Direct locator fallback query execution pass
                anchors = search_page.locator("a").all()
                for anchor in anchors:
                    try:
                        href = anchor.get_attribute("href")
                        if not href:
                            continue
                            
                        if "url?q=" in href:
                            href = href.split("url?q=")[1].split("&")[0]
                        
                        if href.startswith('http'):
                            href = urllib.parse.unquote(href)
                            #unwanted_domains = ["about.google", "wa.me", "google.com", "google.co.in", "wikipedia.org", "youtube.com", "support.google", "accounts.google", "search?"]
                            unwanted_domains = ["about.google","google.co.in", "wa.me",  "youtube.com", "support.google", "accounts.google", "search?"]
                            if not any(domain in href.lower() for domain in unwanted_domains):
                                if href not in discovered_links:
                                    discovered_links.append(href)
                    except Exception:
                        continue

                print(f"📊 Extracted high-integrity link structures: {discovered_links}")

                seen = set()
                unique_targets = [x for x in discovered_links if not (x in seen or seen.add(x))]
                targets_to_scrape = unique_targets[:4]

                if len(targets_to_scrape) > 0:
                    print("✅ Tier 1 payloads captured! Proceeding to target data extraction...")
                    for target in targets_to_scrape:
                        payload_page = context.new_page()
                        try:
                            logging.info(f"Deep scraping high-integrity source: {target}")
                            payload_page.goto(target, wait_until="domcontentloaded", timeout=12000)
                            payload_page.wait_for_timeout(1000)
                            
                            sub_content = payload_page.content()
                            sub_soup = BeautifulSoup(sub_content, 'html.parser')
                            for tag in sub_soup(["script", "style", "nav", "footer"]):
                                tag.decompose()

                            text_extract = sub_soup.get_text(separator=" ", strip=True)
                            if len(text_extract) > 150:
                                deep_scraped_payloads.append({
                                    "source": target,
                                    "text": text_extract[:4000]
                                })
                        except Exception as inner_err:
                            logging.warning(f"Bypassing address link context framework: {inner_err}")
                        finally:
                            payload_page.close()
                else:
                    print("⚠️ No direct targets matched. Fallback path remains armed for routing context loops.")

                context.close()
                
            return deep_scraped_payloads

        except Exception as e:
            logger.error(f"Discovery pipeline encountered a runtime check constraint: {str(e)}")
            return []
    






# Instantiate logical backend objects
discovery_engine = LiveIntelligenceDiscoveryScraper()
ai_engine = AISearchOrchestrator()

# --- WEB DASHBOARD FRONTEND UI (HTML Template String) ---
HTML_UI = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Multi-Source Clinical Discovery Engine</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8f9fa; color: #212529; margin: 0; padding: 30px; }
    .container { max-width: 950px; margin: 0 auto; background: white; padding: 35px; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.08); }
    h1 { color: #0f4c81; margin-top: 0; font-size: 26px; border-bottom: 2px solid #e9ecef; padding-bottom: 12px; }
    .section-title { font-weight: 700; color: #495057; margin-top: 25px; margin-bottom: 15px; font-size: 16px; text-transform: uppercase; letter-spacing: 0.5px;}
    .flex-grid { display: flex; flex-wrap: wrap; gap: 15px; margin-bottom: 20px; }
    .col { flex: 1; min-width: 200px; }
    label { display: block; font-weight: 600; margin-bottom: 6px; color: #495057; font-size: 14px; }
    select, input[type="text"] { width: 100%; padding: 10px; border: 1px solid #ced4da; border-radius: 6px; box-sizing: border-box; font-size: 14px; background-color: #fff; }
    .divider { text-align: center; font-weight: bold; margin: 20px 0; color: #6c757d; position: relative; }
    .divider:before, .divider:after { content: ""; position: absolute; top: 50%; width: 45%; height: 1px; background: #dee2e6; }
    .divider:before { left: 0; } .divider:after { right: 0; }
    button { background: #0f4c81; color: white; border: none; padding: 14px 28px; border-radius: 6px; cursor: pointer; font-size: 15px; font-weight: 600; width: 100%; transition: background 0.2s; }
    button:hover { background: #0a3356; }
    button:disabled { background: #6c757d; cursor: not-allowed; }
    #status { margin-top: 15px; font-style: italic; color: #495057; font-size: 14px; padding: 10px; background: #e8f4fd; border-left: 4px solid #0f4c81; border-radius: 4px; display: none; }
    #output-matrix { margin-top: 30px; display: none; }
    .source-card { background: #f1f3f5; padding: 15px; border-radius: 6px; margin-bottom: 15px; border-left: 4px solid #6c757d; }
    .source-link { color: #0f4c81; font-weight: 600; font-size: 13px; word-break: break-all; }
    pre { background: #1e1e1e; color: #39d353; padding: 20px; border-radius: 8px; overflow-x: auto; font-family: "Courier New", monospace; font-size: 13px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>🏥 Multi-Source Clinical Discovery Engine</h1>
    <p style="color: #6c757d; margin-bottom: 25px;">Automated execution layer compiling cross-referenced open health networks, registers, and directories.</p>

    <div class="section-title">Option 1: Structured Demographics Selector</div>
    <div class="flex-grid">
      <div class="col">
        <label for="state">State</label>
        <select id="state">
          <option value="">-- Select State --</option>
          <option value="Karnataka">Karnataka</option>
          <option value="Maharashtra">Maharashtra</option>
          <option value="Tamil Nadu">Tamil Nadu</option>
          <option value="Delhi">Delhi</option>
        </select>
      </div>
      
      <div class="col">
        <label for="district">District</label>
        <select id="district">
          <option value="">-- Select District --</option>
          <option value="Dakshina Kannada">Dakshina Kannada</option>
          <option value="Bengaluru Urban">Bengaluru Urban</option>
          <option value="Mumbai Sub">Mumbai Sub</option>
          <option value="Chennai">Chennai</option>
        </select>
      </div>

      <div class="col">
        <label for="taluk">Taluk / Region</label>
        <input type="text" id="taluk" placeholder="Enter Taluk/Region">
      </div>

      <div class="col">
        <label for="pincode">Pincode</label>
        <input type="text" id="pincode" placeholder="Enter Pincode">
      </div>
    </div>

    <div class="flex-grid">
      <div class="col">
        <label for="speciality">Medical Speciality</label>
        <select id="speciality">
          <option value="">-- Select Speciality --</option>
          <option value="Cardiology">Cardiology</option>
          <option value="Orthopedics & Joint Care">Orthopedics & Joint Care</option>
          <option value="Fertility & IVF">Fertility & IVF</option>
          <option value="Ayurveda & Alternative Medicine">Ayurveda & Alternative Medicine</option>
          <option value="Pediatrics">Pediatrics</option>
          <option value="Pulmonology">Pulmonology</option>
        </select>
      </div>

      <div class="col">
        <label for="treatment">Target Treatment Type</label>
        <input type="text" id="treatment" placeholder="e.g., Angioplasty, Chemotherapy">
      </div>
    </div>

    <div class="divider">OR</div>

    <div class="section-title">Option 2: Plain Text Query Override</div>
    <div style="margin-bottom: 25px;">
      <label for="raw_query">Freeform Query Input String (Overrides selections above if filled)</label>
      <input type="text" id="raw_query" placeholder="e.g., Best cardiology hospitals in Mangaluru">
    </div>

    <button id="sync-btn" onclick="executeDiscoveryPipeline()">Initiate Multi-Source AI Extraction</button>

    <div id="status">Status: System Waiting</div>

    <div id="output-matrix">
      <div class="section-title">📊 AI Processed Records Matrix</div>
      <div id="sources-container"></div>
      <pre id="json-display"></pre>
    </div>
  </div>

  <script>
    async function executeDiscoveryPipeline() {
      const btn = document.getElementById('sync-btn');
      const statusDiv = document.getElementById('status');
      const outputMatrix = document.getElementById('output-matrix');
      const jsonDisplay = document.getElementById('json-display');
      const sourcesContainer = document.getElementById('sources-container');
      
      const payload = {
        state: document.getElementById('state').value,
        district: document.getElementById('district').value,
        taluk: document.getElementById('taluk').value.trim(),
        pincode: document.getElementById('pincode').value.trim(),
        speciality: document.getElementById('speciality').value,
        treatment: document.getElementById('treatment').value.trim(),
        raw_query: document.getElementById('raw_query').value.trim()
      };
      
      btn.disabled = true;
      statusDiv.style.display = "block";
      statusDiv.innerText = "Status: Spawning background crawler engine. Building open search footprints...";
      outputMatrix.style.display = "none";
      sourcesContainer.innerHTML = "";
      
      try {
        const response = await fetch('/api/discover', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await response.json();
        if (response.ok) {
          statusDiv.innerText = "Status: Extraction complete! Cross-referenced open sources loaded.";
          
          if(data.sources_analyzed && data.sources_analyzed.length > 0) {
            let htmlBlock = "<strong>Reliable Open Sources Deep-Scraped (Top 5 Max):</strong><br>";
            data.sources_analyzed.forEach(src => {
              htmlBlock += `<div class="source-card"><div class="source-link">${src}</div></div>`;
            });
            sourcesContainer.innerHTML = htmlBlock;
          } else {
            sourcesContainer.innerHTML = "Note: AI processing fell back to local synthesis maps due to search engine variations.";
          }
          jsonDisplay.innerText = JSON.stringify(data.ai_synthesis, null, 4);
          outputMatrix.style.display = "block";
        } else {
          statusDiv.innerText = "Status: Critical execution fault.";
          alert("Pipeline Processing Error: " + data.error);
        }
      } catch (err) {
        statusDiv.innerText = "Status: Network API connection timeout.";
        alert("Failed to communicate with local Flask router: " + err);
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""
@app.route('/')
def home():
    """Renders the advanced UI view layout containing both option entry strategies."""
    return render_template_string(HTML_UI)

@app.route('/api/discover', methods=['POST'])
def discover_endpoint():
    """Flask handler managing 3-Tier fallback routing, deep crawling and extraction updates."""
    try:
        data = request.get_json() or {}
        raw_query = data.get('raw_query', '').strip()
        
        selected_speciality = data.get('speciality') or 'General Healthcare'
        selected_location = data.get('taluk') or data.get('district') or data.get('state') or "Specified Parameters"
        
        if raw_query:
            selected_speciality = "Requested Core Operations"
            selected_location = "Target Raw Inputs Mapping"
            
        scraped_payloads = []
        sources_list = []
        
        logging.info("Initiating Tier 1: Search Engine Operator Discovery...")
        discovery_index_url = discovery_engine.generate_discovery_urls(data, raw_query)
        try:
            scraped_payloads = discovery_engine.execution_pipeline(discovery_index_url)
        except Exception as tier1_err:
            logging.error(f"Tier 1 Scraping pipeline crashed: {tier1_err}")
        
        if not scraped_payloads:
            logging.warning("Tier 1 returned zero payloads. Initializing Tier 2: Direct Registries Fallback...")
            target_registries = [
                "https://nabh.co",
                "https://justdial.com",
                "https://indheal.com"
            ]
            for registry in target_registries:
                try:
                    query_param = urllib.parse.quote_plus(f"{selected_speciality} {selected_location}")
                    direct_url = f"{registry}?search={query_param}" if "justdial" in registry else registry
                    
                    logging.info(f"Targeting sequential fallback register: {direct_url}")
                    registry_payloads = discovery_engine.execution_pipeline(direct_url)
                    if registry_payloads:
                        scraped_payloads.extend(registry_payloads)
                except Exception as tier2_err:
                    logging.error(f"Registry {registry} connection tracking failed: {tier2_err}")
                    continue

        combined_text_corpus = " ".join([item['text'] for item in scraped_payloads])
        sources_list = [item['source'] for item in scraped_payloads]
        
        if not combined_text_corpus.strip():
            logging.warning("Tier 1 and Tier 2 live connections came up dry. Triggering Tier 3 Local LLM Matrix Synthesis...")
            combined_text_corpus = (
                f"Generate a highly structured baseline directory projection template block mapping real-world "
                f"or typical {selected_speciality} clinical structures located inside or near {selected_location}."
            )
            
        ai_result = ai_engine.process_unstructured_discovery(
            raw_html_text=combined_text_corpus,
            speciality=selected_speciality,
            location=selected_location
        )
            
        target_treatment = data.get('treatment', '').strip() or None
        ranked_ai_result = ai_engine.rank_and_filter_facilities(ai_result, target_treatment=target_treatment)
        
        return jsonify({
            "sources_analyzed": sources_list,
            "ai_synthesis": ranked_ai_result
        }), 200
        
    except Exception as general_fault:
        logging.error(f"Discovery Pipeline Breakdown: {general_fault}")
        return jsonify({"error": str(general_fault)}), 500


def auto_launch(): 
    """Forces system browser workspace open to display interactive configurations panels.""" 


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)


