"""CrystalMind AI - Black & White / Neutral Minimal Theme CSS Stylesheet.

Strict adherence to design specifications:
- Only black, white and neutral grey shades.
- Dark black sidebar (#0D0D0D / #141414).
- Clean white main content area (#FFFFFF / #FAFAFA).
- Black buttons with crisp white text.
- Subtle grey borders (#E5E5E5, #262626) and dividers.
- High-contrast premium typography (Inter, -apple-system, Segoe UI, Roboto).
- Generous spacing, clean cards with subtle elevation shadows.
- Professional scientific dashboard aesthetics.
- No gradients, no rainbow colors, no emojis.
"""

BW_THEME_CSS = """
<style>
/* Import Inter & Material Symbols fonts */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200');

:root {
    --bg-main: #FFFFFF;
    --bg-card: #FFFFFF;
    --bg-secondary: #F8F9FA;
    --bg-dark: #0D0D0D;
    --sidebar-bg: #121212;
    --border-subtle: #E2E8F0;
    --border-dark: #262626;
    --text-primary: #111111;
    --text-secondary: #666666;
    --text-muted: #8E8E93;
    --accent-black: #000000;
    --accent-white: #FFFFFF;
}

/* Global Typography - exclude material symbols so ligatures render as icons */
html, body, p, h1, h2, h3, h4, h5, h6, input, textarea, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    color: var(--text-primary);
    -webkit-font-smoothing: antialiased;
}

/* Guarantee Material Symbols font on all icon elements */
[data-testid="stIconMaterial"],
span[data-testid="stIconMaterial"], 
.material-symbols-rounded, 
.material-symbols-outlined, 
.material-icons,
button[data-testid="stSidebarCollapseButton"] span,
button[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="stExpanderToggleIcon"] span,
[data-testid="stExpanderToggleIcon"] [data-testid="stIconMaterial"],
header [data-testid="stIconMaterial"],
header span {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
    font-style: normal !important;
    font-weight: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    display: inline-block !important;
    white-space: nowrap !important;
    word-wrap: normal !important;
    direction: ltr !important;
    -webkit-font-smoothing: antialiased !important;
}

/* Hide raw ligature text overflow if font is still fetching */
button[data-testid="stSidebarCollapseButton"] {
    overflow: hidden !important;
    position: relative !important;
}

/* Main App Container */
.stApp {
    background-color: var(--bg-main) !important;
}

/* Header & Status bar removal of default decorative bars */
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Sidebar Styling: Premium Dark Black Aesthetic */
section[data-testid="stSidebar"] {
    background-color: #0F0F11 !important;
    border-right: 1px solid #1F1F23 !important;
}

section[data-testid="stSidebar"] div.stRadio > label {
    display: none !important;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label {
    color: #CCCCCC !important;
}

/* Sidebar Radio Buttons transformed into sleek nav items */
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: transparent !important;
    padding: 9px 14px !important;
    margin-bottom: 4px !important;
    border-radius: 6px !important;
    border: 1px solid transparent !important;
    transition: all 0.15s ease-in-out !important;
    cursor: pointer !important;
    pointer-events: auto !important;
}

/* Ensure radio input remains clickable and propagates clicks immediately */
section[data-testid="stSidebar"] div[role="radiogroup"] > label input[type="radio"] {
    cursor: pointer !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label * {
    pointer-events: none !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background-color: #1A1A1E !important;
    border-color: #2D2D35 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background-color: #242429 !important;
    border-color: #383842 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label div p {
    font-weight: 500 !important;
    font-size: 0.91rem !important;
    color: #E2E8F0 !important;
    letter-spacing: -0.01em !important;
}

/* Black Buttons with Crisp White Text */
.stButton > button, 
button[kind="primary"], 
button[kind="secondary"],
.stButton button p,
.stButton button div,
.stButton button span {
    background-color: #0F0F11 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stButton > button {
    border: 1px solid #27272A !important;
    border-radius: 6px !important;
    padding: 0.55rem 1.15rem !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    letter-spacing: -0.01em !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05) !important;
}

.stButton > button:hover {
    background-color: #27272A !important;
    border-color: #3F3F46 !important;
}

.stButton > button:hover p,
.stButton > button:hover span {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stButton > button:active {
    background-color: #000000 !important;
    border-color: #000000 !important;
}

/* Secondary Button variant */
.stButton > button[data-testid="baseButton-secondary"] {
    background-color: #FFFFFF !important;
    color: #111111 !important;
    border: 1px solid #D1D5DB !important;
}

.stButton > button[data-testid="baseButton-secondary"]:hover {
    background-color: #F3F4F6 !important;
    border-color: #9CA3AF !important;
}

/* Scientific Cards */
.cm-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 8px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.cm-card:hover {
    border-color: #D1D5DB;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.06);
}

.cm-metric-value {
    font-size: 1.85rem;
    font-weight: 700;
    color: #111111;
    letter-spacing: -0.03em;
    line-height: 1.1;
    margin-top: 0.35rem;
}

.cm-metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #6B7280;
}

.cm-metric-sub {
    font-size: 0.8rem;
    color: #9CA3AF;
    margin-top: 0.35rem;
}

/* Empty State Card */
.cm-empty-state {
    background: #FAFAFA;
    border: 1px dashed #D1D5DB;
    border-radius: 8px;
    padding: 2.5rem 1.5rem;
    text-align: center;
    margin: 1.5rem 0;
}

.cm-empty-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #111111;
    margin-bottom: 0.35rem;
}

.cm-empty-desc {
    font-size: 0.86rem;
    color: #6B7280;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.5;
}

/* Headers */
h1 {
    font-weight: 700 !important;
    letter-spacing: -0.035em !important;
    color: #111111 !important;
    font-size: 2.1rem !important;
    margin-bottom: 0.4rem !important;
}

h2 {
    font-weight: 600 !important;
    letter-spacing: -0.025em !important;
    color: #18181B !important;
    font-size: 1.4rem !important;
    margin-top: 1.5rem !important;
    margin-bottom: 0.8rem !important;
}

h3 {
    font-weight: 600 !important;
    letter-spacing: -0.015em !important;
    color: #27272A !important;
    font-size: 1.1rem !important;
}

/* Subtle Divider */
hr {
    border: 0 !important;
    height: 1px !important;
    background-color: #E5E7EB !important;
    margin: 1.5rem 0 !important;
}

/* Dataframe & Tables */
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
    border: 1px solid #E5E7EB !important;
    border-radius: 6px !important;
    overflow: hidden !important;
}

/* Inputs & Form Elements */
input, textarea, select {
    border: 1px solid #D1D5DB !important;
    border-radius: 6px !important;
    background-color: #FFFFFF !important;
    color: #111111 !important;
}

input:focus, textarea:focus {
    border-color: #111111 !important;
    box-shadow: none !important;
}

/* Monospace font for formulas and parameters */
.cm-mono {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.88rem;
    background-color: #F3F4F6;
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid #E5E7EB;
}

/* Badge styling */
.cm-badge {
    display: inline-block;
    padding: 3px 8px;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    border-radius: 4px;
    background-color: #F3F4F6;
    color: #374151;
    border: 1px solid #E5E7EB;
}

.cm-badge-dark {
    background-color: #18181B;
    color: #FAFAFA;
    border: 1px solid #27272A;
}
</style>
"""
