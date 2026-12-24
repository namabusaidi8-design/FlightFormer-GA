import numpy as np
import polars as pl
import pytest
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score

from src.explain import group
from src.sensitivity import CONFIG, grid, load_config, load
from src.significance import weighted_ap, paired, mcnemar_log10, OUT, TABLE
from src.report_sensitivity import collect, summary


def test_tied_day_weighted_ap():
    y = np.array([1,0,1,0,1,0,0,1])
    scores = np.array([.9,.9,.6,.5,.5,.5,.3,.2])
    days = np.repeat(np.arange(4),2)
    calc = weighted_ap(y,scores,days)
    for counts in [np.ones(4,int),np.array([0,1,2,1]),np.array([3,0,0,1])]:
        idx = np.repeat(np.arange(len(y)),counts[days])
        assert calc(counts)==pytest.approx(average_precision_score(y[idx],scores[idx]))


def test_paired_days_and_alignment():
    dates = [(m,d) for m in [11,12] for d in range(1,31+(m==12))]
    frame = pl.DataFrame(dict(FLIGHT_ID=np.arange(122),MONTH=np.repeat([m for m,d in dates],2),
                              DAY=np.repeat([d for m,d in dates],2),IS_DELAYED=[0,1]*61,
                              probability=[.3,.7]*61,prediction=[0,1]*61))
    result, values = paired(frame,frame,draws=20)
    assert not values.any() and result["centered_p"]==1
    assert result["mcnemar_log10_p"]==0
    with pytest.raises(ValueError,match="Unpaired"):
        paired(frame,frame.reverse(),draws=20)


def test_exact_mcnemar():
    for a,b in [(0,5),(4,6),(9,2),(3,3),(5,6)]:
        assert 10**mcnemar_log10(a,b)==pytest.approx(binomtest(a,a+b).pvalue)
    assert mcnemar_log10(43739,56517)<-300


def test_group_signed_contributions():
    values = np.array([[3.,-2.,1.,4.],[1.,2.,1.,3.]])
    labels, out = group(values,[0,15,16,144])
    assert labels==["AIRLINE token","ORIGIN_AIRPORT token","DAY"]
    np.testing.assert_array_equal(out[:,0],[1,3])
    np.testing.assert_array_equal(out.sum(axis=1),values.sum(axis=1))


def test_sensitivity_design():
    cfg = load_config(CONFIG)
    jobs = list(grid(cfg))
    assert len(jobs)==len(set(jobs))==24
    for seed in cfg["seeds"]:
        assert {m for i,m,p in jobs if i==seed and p==.02}=={.01,.02,.05,.1}
        assert {p for i,m,p in jobs if i==seed and m==.02}=={0.,.01,.02,.05,.1}


@pytest.mark.skipif(not (TABLE/"sensitivity.csv").exists(), reason="Run pilots first")
def test_pilot_summary():
    from polars.testing import assert_frame_equal
    expected = summary(collect())
    actual = pl.read_csv(TABLE/"sensitivity.csv",schema_overrides=expected.schema)
    assert_frame_equal(actual,expected)


@pytest.mark.skipif(not (OUT/"significance.json").exists(), reason="Run significance first")
def test_saved_inference():
    info = load(OUT/"significance.json")
    diffs = pl.read_csv(TABLE/"bootstrap.csv")["delta_ap"].to_numpy()
    assert len(diffs)==info["draws"]>=1000
    np.testing.assert_allclose(np.quantile(diffs,[.025,.975]),info["percentile_ci"])
    rows = pl.read_csv(TABLE/"ablation_runs.csv")
    assert len(rows)==15
    ap = dict(rows.select("model","AP").rows())
    assert info["delta_ap"]==pytest.approx(ap["M8"]-ap["Matched XGBoost"])


@pytest.mark.skipif(not (OUT/"explanations.json").exists(), reason="Run explanations first")
def test_saved_permutations():
    runs = pl.read_csv(TABLE/"permutation_runs.csv")
    assert len(runs)==117
    assert runs.group_by("feature").len()["len"].to_list()==[3]*39
    assert np.isfinite(runs["drop"].to_numpy()).all()
