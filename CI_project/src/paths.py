"""All paths are anchored to this project, not the terminal's current directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
MODELS = ROOT/'models'
OUTPUTS = ROOT/'outputs'
TRAINING = OUTPUTS/'Training'
CALIBRATION = OUTPUTS/'Calibration'
TEST_RESULTS = OUTPUTS/'Test_Results'
Q1 = OUTPUTS/'Q1_Architecture'
Q2 = OUTPUTS/'Q2_Learning'
Q3 = OUTPUTS/'Q3_Reconstruction'
Q4 = OUTPUTS/'Q4_Evaluation'
LOGS = ROOT/'logs'
TESTS = ROOT/'tests'

def ensure_dirs():
    for path in (DATA, MODELS, TRAINING, CALIBRATION, TEST_RESULTS, Q1, Q2, Q3, Q4, LOGS, TESTS):
        path.mkdir(parents=True, exist_ok=True)
