"""Configuration settings for Rainfall Intelligence – Lahore."""

from pathlib import Path

APP_TITLE = "Rainfall Intelligence – Lahore"
APP_SUBTITLE = "AI-Powered Rainfall Analysis, GIS Mapping and Prediction System"

# Base project directory (Rainfall_Intelligence_Lahore/)
BASE_DIR = Path(__file__).resolve().parent

# Default rainfall data folder: parent workspace folder containing the 2015–2025 files.
# Change DATA_FOLDER to point to any local folder containing your rainfall datasets.
DATA_FOLDER = str(BASE_DIR.parent)

SUPPORTED_EXTENSIONS = (".xlsx", ".xls", ".csv")

# Output directories
OUTPUTS_DIR = BASE_DIR / "outputs"
MAPS_OUTPUT_DIR = OUTPUTS_DIR / "maps"
REPORTS_OUTPUT_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_OUTPUT_DIR = OUTPUTS_DIR / "predictions"

# Map center for Lahore (initial view only; not a station observation)
LAHORE_CENTER_LAT = 31.5204
LAHORE_CENTER_LON = 74.3587

# Projected CRS for metric distance calculations (WGS 84 / UTM Zone 43N)
TARGET_CRS = "EPSG:32643"

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

# Common column spelling variants mapped to canonical month names
MONTH_COLUMN_ALIASES = {
    "january": "January",
    "jan": "January",
    "february": "February",
    "febuary": "February",
    "feb": "February",
    "march": "March",
    "mar": "March",
    "april": "April",
    "apr": "April",
    "may": "May",
    "june": "June",
    "jun": "June",
    "july": "July",
    "jul": "July",
    "august": "August",
    "aug": "August",
    "september": "September",
    "sept": "September",
    "sep": "September",
    "october": "October",
    "oct": "October",
    "november": "November",
    "nov": "November",
    "december": "December",
    "dec": "December",
}

SEASON_MAP = {
    "December": "Winter",
    "January": "Winter",
    "February": "Winter",
    "March": "Pre-Monsoon",
    "April": "Pre-Monsoon",
    "May": "Pre-Monsoon",
    "June": "Monsoon",
    "July": "Monsoon",
    "August": "Monsoon",
    "September": "Monsoon",
    "October": "Post-Monsoon",
    "November": "Post-Monsoon",
}

SEASON_ORDER = ["Winter", "Pre-Monsoon", "Monsoon", "Post-Monsoon"]

# Canonical station names mapped from lowercase/trimmed raw variants
STATION_ALIAS_MAP = {
    "airport": "Airport",
    "air port": "Airport",
    "pani wala talab": "Pani Wala Talab",
    "jail road": "Jail Road",
    "jail road (weather radar)": "Jail Road",
    "farrukhabad": "Farrukhabad",
    "farkhabad": "Farrukhabad",
    "chowk nakhuda": "Chowk Nakhuda",
    "chowk nakhada": "Chowk Nakhuda",
    "chowk akhuda": "Chowk Nakhuda",
    "uppar mall": "Upper Mall",
    "upper mall": "Upper Mall",
    "johar town sdo office": "Johar Town",
    "johar town": "Johar Town",
    "nishter town director office": "Nishter Town",
    "nishter town d irector office": "Nishter Town",
    "nishter town": "Nishter Town",
    "head office": "Head Office",
    "a.i.t": "Iqbal Town (A.I.T)",
    "iqbal town": "Iqbal Town (A.I.T)",
    "lakshami": "Lakshami Chowk",
    "lakshami chowk": "Lakshami Chowk",
    "gulshan e ravi": "Gulshan-e-Ravi",
    "gulshan-e-ravi": "Gulshan-e-Ravi",
    "samanabad": "Samanabad",
    "samnabad": "Samanabad",
    "tajpura sdo office": "Tajpura",
    "tajpura": "Tajpura",
    "mughal": "Mughalpura",
    "mughalpura": "Mughalpura",
    "mughalpura sdo": "Mughalpura",
    "mughal pura": "Mughalpura",
    "mughal pura sdo": "Mughalpura",
    "punjab university": "Punjab University",
    "punjaab university": "Punjab University",
    "qurtaba chowk": "Qurtaba Chowk",
}

# Stations explicitly excluded from display and analysis (original source files remain untouched)
EXCLUDED_STATIONS = {"shadipura"}

# Actual station coordinates provided for the Lahore rainfall network.
# Stations not listed here remain unmapped unless coordinates appear in the source file.
VERIFIED_STATION_COORDS = {
    "Airport": (31.5216, 74.4046),
    "Pani Wala Talab": (31.58417, 74.31612),
    "Jail Road": (31.54261, 74.3245),
    "Farrukhabad": (31.7443, 73.83342),
    "Chowk Nakhuda": (31.5869, 74.336944),
    "Upper Mall": (31.5412, 74.3567),
    "Johar Town": (31.460767, 74.280113),
    "Nishter Town": (31.460767, 74.342909),
    "Head Office": (31.522759, 74.342909),
    "Iqbal Town (A.I.T)": (31.5094, 74.2819),
    "Lakshami Chowk": (31.5675, 74.32457),
    "Gulshan-e-Ravi": (31.549385, 74.272653),
    "Samanabad": (31.534645, 74.294067),
    "Tajpura": (31.55574, 74.4021),
    "Mughalpura": (31.5714, 74.3808),
    "Punjab University": (31.496819, 74.294974),
    "Qurtaba Chowk": (31.54764, 74.31585),
}
