
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Project paths
DATA_FILE = PROJECT_ROOT / "tourism.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_FILE = MODELS_DIR / "random_forest_pipeline.joblib"

# Experiment configuration
EXPERIMENT_NAME = "VisitWithUs_Wellness_Tourism"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Target variable
TARGET = "ProdTaken"

# Non-predictive columns
DROP_COLUMNS = [
    "Unnamed: 0",
    "CustomerID"
]

# Numerical features
NUMERICAL_FEATURES = [
    "Age",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "NumberOfTrips",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]

# Ordinal features
ORDINAL_FEATURES = [
    "CityTier",
    "PreferredPropertyStar",
    "PitchSatisfactionScore"
]

# Binary features
BINARY_FEATURES = [
    "Passport",
    "OwnCar"
]

# Nominal categorical features
CATEGORICAL_FEATURES = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation"
]

# All candidate model features
FEATURES = (
    NUMERICAL_FEATURES
    + ORDINAL_FEATURES
    + BINARY_FEATURES
    + CATEGORICAL_FEATURES
)

# Categorical standardization
CATEGORY_MAPPINGS = {
    "Gender": {
        "Fe Male": "Female"
    },
    "MaritalStatus": {
        "Unmarried": "Single"
    }
}

# Redundant features to investigate
REDUNDANT_FEATURE_PAIRS = [
    ("Designation", "ProductPitched")
]
