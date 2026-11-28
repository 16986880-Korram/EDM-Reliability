import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"04_src"))
from edm_reliability.metrics import regression_metrics
from edm_reliability.uncertainty import interval_metrics

def test_regression_metrics_perfect():
    m=regression_metrics([1,2,3],[1,2,3]); assert m["mae"]==0 and m["rmse"]==0 and m["r2"]==1

def test_interval_coverage():
    m=interval_metrics([1,2,3],[0,1,2],[2,3,4],.1); assert m["coverage"]==1.0 and m["mean_width"]==2.0
