import pytest


def test_required_environment_imports():
    import deap
    import matplotlib
    import numpy
    import pandas
    import polars
    import psutil
    import pyarrow
    import pyspark
    import scipy
    import sklearn
    import torch
    import xgboost
    import yaml

    assert torch.__version__
    assert torch.cuda.is_available() in (True, False)
    assert xgboost.__version__
    assert sklearn.__version__
    assert pyspark.__version__
    assert polars.__version__
    assert pyarrow.__version__
    assert deap.__version__
    assert scipy.__version__
    assert psutil.__version__
    assert matplotlib.__version__
    assert pandas.__version__
    assert numpy.__version__
    assert yaml.__version__


def test_shap_import_or_explicit_application_control_skip():
    try:
        import shap
    except ImportError as error:
        if "Application Control policy has blocked this file" not in str(error):
            raise
        pytest.skip(
            "Windows Application Control blocks a scikit-learn native DLL required by SHAP"
        )
    assert shap.__version__
