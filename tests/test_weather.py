import gzip

import numpy as np

from src.weather_features import OBS, TAF, at_cutoff, forecast_for, forecasts, observations

HEAD = "station,valid,tmpf,dwpf,drct,sknt,gust,vsby,p01i,skyc1,skyc2,skyc3,skyl1,skyl2,skyl3,wxcodes\n"
TOP = "station,valid,fx_valid,raw,is_tempo,fx_valid_end,sknt,drct,gust,visibility,presentwx,skyc,skyl,ws_level,ws_drct,ws_sknt,product_id,ftype,is_amendment\n"


def save(path, text):
    with gzip.open(path, "wt") as f:
        f.write(text)
    return path


def test_observation_is_the_newest_published_before_the_cutoff(tmp_path):
    rows = "X,2015-01-01 00:00,40,30,0,5,,10,0,FEW,,,2000,,,\nX,2015-01-01 01:00,40,30,0,25,35,0.5,0,SCT,OVC,,900,400,,TSRA\n"
    report = observations(save(tmp_path / "x.gz", HEAD + rows))
    day = 1440
    got = at_cutoff(report, np.array([day + 65, day + 70, day + 60 + 181, day - 5]))
    wind, thunder, level = OBS.index("WIND"), OBS.index("THUNDER"), OBS.index("CATEGORY")
    assert got[0, wind] == 5 and got[1, wind] == 25  # the 01:00 report counts as known from 01:10
    assert got[1, thunder] == 1 and got[1, level] == 3 and np.isnan(got[2]).all() and np.isnan(got[3]).all()


def test_forecast_uses_the_issue_time_and_the_right_period(tmp_path):
    row = "K,{},{},r,{},{},{},0,,{},{},{},{},,,,p,Forecast,False\n"
    text = (row.format("2015-01-01 00:00", "2015-01-01 00:00", False, "", 5, 6.01, "[]", "['SCT']", "[3000]")
            + row.format("2015-01-01 00:00", "2015-01-01 06:00", False, "", 20, 2, "['RA']", "\"['SCT', 'OVC']\"", "\"[500, 900]\"")
            + row.format("2015-01-01 00:00", "2015-01-01 01:00", True, "2015-01-01 03:00", "", 0.5, "['+TSRA']", "['OVC']", "[300]")
            + row.format("2015-01-01 02:00", "2015-01-01 02:00", False, "", 40, 6.01, "[]", "[]", "[]"))
    taf, day = forecasts(save(tmp_path / "k.gz", TOP + text)), 1440
    got = forecast_for(taf, np.array([day + 60, day + 60, day + 124, day + 125]), np.array([day + 180, day + 400, day + 240, day + 240]))
    wind = TAF.index("WIND")
    assert list(got[:, wind]) == [5, 20, 5, 40]  # the 02:00 forecast is not used before 02:05
    assert got[0, TAF.index("CATEGORY")] == 0 and got[0, TAF.index("WORST_CATEGORY")] == 3 and got[0, TAF.index("WORST_THUNDER")] == 1
    assert got[1, TAF.index("CATEGORY")] == 2 and got[1, TAF.index("WORST_THUNDER")] == 0
